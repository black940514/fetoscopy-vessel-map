# FM 추론. python run.py {sam2l|medsam2|medsam}. 결과: fm_out/res_<모델>.json, fm_out/ex_<모델>.pkl(예시 사진 마스크).
# 설정: 출처(mean, gt) × 방식(B 상자+점, P 점만). sam2l은 1차 규칙(v0)도 다시 돌린다.
import sys, json, pickle, time, numpy as np, torch, torch.nn.functional as F
from common import ROOT, OUT, VAL_VIDEOS, items, limit_gpu

MODEL = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None   # 동작 확인용(숫자는 보지 않음)
TAG = MODEL + ("_smoke" if LIMIT else "")
limit_gpu()
its = items(); prep = pickle.load(open(OUT + "/prep.pkl", "rb")); prompts, ex = prep["prompts"], prep["ex"]
CONFIGS = [("mean", "B"), ("mean", "P"), ("gt", "B"), ("gt", "P")] + ([("v0_mean", "B"), ("v0_gt", "B")] if MODEL == "sam2l" else [])

if MODEL in ("sam2l", "medsam2"):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    if MODEL == "sam2l":
        cfg, ckpt = "configs/sam2.1/sam2.1_hiera_l.yaml", ROOT + "/cache/sam2_ckpt/sam2.1_hiera_large.pt"
    else:
        cfg, ckpt = "configs/sam2.1_hiera_t512.yaml", ROOT + "/cache/fm_ckpt/MedSAM2_latest.pt"
    import sam2; print("sam2 package:", sam2.__file__, flush=True)
    pred = SAM2ImagePredictor(build_sam2(cfg, ckpt, device="cuda"))
    print("image_size", pred.model.image_size, flush=True)

    def encode(img):
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
            pred.set_image(img)

    def decode(box, pts, labs, shape):
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
            mk, _, _ = pred.predict(point_coords=pts, point_labels=labs, box=box, multimask_output=False)
        return mk[0] > 0
else:
    from skimage import transform
    from transformers import SamModel
    sam = SamModel.from_pretrained(ROOT + "/cache/fm_ckpt/medsam-vit-base", use_kernels=False, dtype=torch.float32).cuda().eval()
    state = {}

    def encode(img):
        # 원래 MedSAM_Inference.py와 같은 전처리: 1024로 3차 보간, [0,1] 최소-최대 정규화(평균·표준편차 정규화 없음)
        x = transform.resize(img, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True).astype(np.uint8)
        x = (x - x.min()) / np.clip(x.max() - x.min(), 1e-8, None)
        with torch.inference_mode():
            state["emb"] = sam.get_image_embeddings(torch.tensor(x).float().permute(2, 0, 1)[None].cuda())
        state["scale"] = 1024 / np.array(img.shape[1::-1], np.float32)   # (x, y)

    def decode(box, pts, labs, shape):
        s = state["scale"]
        kw = dict(input_points=torch.tensor(pts * s)[None, None].cuda(), input_labels=torch.tensor(labs, dtype=torch.long)[None, None].cuda())
        if box is not None:
            kw["input_boxes"] = torch.tensor(box * np.r_[s, s])[None, None].cuda()
        with torch.inference_mode():
            lg = sam(image_embeddings=state["emb"], multimask_output=False, **kw).pred_masks[0, 0]   # (1, 256, 256)
            pr = F.interpolate(torch.sigmoid(lg)[None].float(), size=shape, mode="bilinear", align_corners=False)[0, 0]
        return (pr > 0.5).cpu().numpy()

acc = {c: np.zeros((4, 3)) for c in CONFIGS}       # inter, union, pred, gt
per_image = {c: [] for c in CONFIGS}
t_enc = np.zeros(len(its)); t_dec = {c: np.zeros(len(its)) for c in CONFIGS}
exout = {}
for i, (v, n, img, lab) in enumerate(its[:LIMIT]):
    gt = np.array(lab) == 1; vi = VAL_VIDEOS.index(v); im = np.array(img)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    encode(im)
    torch.cuda.synchronize(); t_enc[i] = time.perf_counter() - t0
    for c in CONFIGS:
        src, meth = c
        torch.cuda.synchronize(); t0 = time.perf_counter()
        u = np.zeros(gt.shape, bool)
        for box, pos, neg in prompts[i][src]:
            pts = np.vstack([pos, neg]).astype(np.float32); labs = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(np.int32)
            u |= decode(box if meth == "B" else None, pts, labs, gt.shape)
        torch.cuda.synchronize(); t_dec[c][i] = time.perf_counter() - t0
        st = [(u & gt).sum(), (u | gt).sum(), u.sum(), gt.sum()]
        acc[c][:, vi] += st; per_image[c].append([int(x) for x in st])
        if i in ex:
            exout.setdefault(i, {})["/".join(c)] = u
    if i % 50 == 0:
        print(i, f"peak {torch.cuda.max_memory_allocated() / 2**20:.0f}MB", flush=True)

res = {}
for c in CONFIGS:
    a = acc[c]; iou = a[0] / np.maximum(a[1], 1); ar = a[2] / np.maximum(a[3], 1)
    res["/".join(c)] = dict(iou_per_video=dict(zip(VAL_VIDEOS, iou.round(4).tolist())), iou=float(iou.mean()),
                           area_ratio_per_video=dict(zip(VAL_VIDEOS, ar.round(3).tolist())), area_ratio=float(ar.mean()),
                           time_ms_per_image=float((t_enc + t_dec[c])[:LIMIT].mean() * 1e3), decode_ms_per_image=float(t_dec[c][:LIMIT].mean() * 1e3))
res["encode_ms_per_image"] = float(t_enc[:LIMIT].mean() * 1e3)
res["gpu_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
res["per_image"] = {"/".join(c): per_image[c] for c in CONFIGS}
json.dump(res, open(f"{OUT}/res_{TAG}.json", "w"), indent=1)
pickle.dump(exout, open(f"{OUT}/ex_{TAG}.pkl", "wb"))
print("saved", MODEL, flush=True)
