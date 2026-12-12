# SAM2 가벼운 비교(학습 없음). 검증 라벨 사진 310장의 혈관 IoU(영상별로 교집합·합집합을 모아 낸 뒤 영상 평균, train.py의 validate와 같은 방식).
#  (가) 두 모델(last.pt) 확률 평균의 argmax, (나) (가)의 혈관 마스크에서 뽑은 프롬프트를 준 SAM2, (다) 정답 라벨에서 뽑은 프롬프트를 준 SAM2(정답을 본 상한).
# 프롬프트 규칙(한 가지, 조정 없음): 혈관 마스크의 연결 덩어리 중 넓이가 사진의 0.1% 이상인 것을 큰 순서로 최대 8개.
#   덩어리마다 상자(외접 사각형) + 양성 점 5개(가장 굵은 곳 1 + 서로 가장 먼 4) + 음성 점 3개(상자 안에서 혈관 마스크와 5픽셀 넘게 떨어진 배경 중 서로 가장 먼 3). 덩어리별 SAM2 마스크의 합집합.
import sys, json, numpy as np, cv2, torch, torch.nn.functional as F
sys.path.insert(0, "/path/to/fetreg/src")
from PIL import Image
from data import load_pairs, to_tensor_norm, SIZE, VAL_VIDEOS
from models import build_model
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

ROOT = "/path/to/fetreg"
torch.cuda.set_per_process_memory_fraction(8.0 / (torch.cuda.get_device_properties(0).total_memory / 2**30))
items = load_pairs(VAL_VIDEOS)

probs = []
for run in ["unet_r34_s0", "dinov2_b_s0"]:
    model = build_model(json.load(open(f"{ROOT}/runs/{run}/args.json"))["model"])
    model.load_state_dict(torch.load(f"{ROOT}/runs/{run}/last.pt", map_location="cpu")["model"]); model.cuda().eval()
    out = []
    for v, n, img, lab in items:
        x = to_tensor_norm(img.resize((SIZE, SIZE), Image.BILINEAR))[None].cuda()
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            lg = model(x).float()
        out.append(F.interpolate(lg, size=img.size[::-1], mode="bilinear", align_corners=False).softmax(1)[0].cpu().numpy().astype(np.float16))
    probs.append(out); del model; torch.cuda.empty_cache()
    print(run, "done", f"peak {torch.cuda.max_memory_allocated() / 2**20:.0f}MB", flush=True)


def fps(pts, first, k):
    """서로 가장 먼 점 고르기. pts (N,2), first: 시작 점 번호."""
    sel = [first]; d = np.linalg.norm(pts - pts[first], axis=1)
    while len(sel) < min(k, len(pts)):
        i = int(d.argmax()); sel.append(i); d = np.minimum(d, np.linalg.norm(pts - pts[i], axis=1))
    return pts[sel]


def prompts(mask):
    h, w = mask.shape; m = mask.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    ks = [k for k in np.argsort(-st[1:, cv2.CC_STAT_AREA]) + 1 if st[k, cv2.CC_STAT_AREA] >= 0.001 * h * w][:8]
    far = cv2.distanceTransform(1 - m, cv2.DIST_L2, 3) > 5
    out = []
    for k in ks:
        x, y, bw, bh = st[k, :4]; c = (lab == k)
        dt = cv2.distanceTransform(c.astype(np.uint8), cv2.DIST_L2, 3)
        pos = np.argwhere(c)[:, ::-1].astype(np.float32)
        pos = fps(pos, int(dt[c].argmax()), 5)   # np.argwhere(c)와 dt[c]의 순서는 같다(행 우선)
        bg = np.argwhere(far[y:y + bh, x:x + bw])[:, ::-1].astype(np.float32) + [x, y]
        neg = fps(bg, len(bg) // 2, 3) if len(bg) else np.zeros((0, 2), np.float32)
        out.append((np.array([x, y, x + bw, y + bh], np.float32), np.vstack([pos, neg]).astype(np.float32), np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(np.int32)))
    return out


sam = SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", ROOT + "/cache/sam2_ckpt/sam2.1_hiera_large.pt", device="cuda"))
names = ["unet_r34_s0", "dinov2_b_s0", "mean", "sam2_from_mean", "sam2_from_gt"]
inter = {k: np.zeros(3) for k in names}; union = {k: np.zeros(3) for k in names}; nprompt = {"sam2_from_mean": 0, "sam2_from_gt": 0}
for i, (v, n, img, lab) in enumerate(items):
    gt = np.array(lab) == 1; vi = VAL_VIDEOS.index(v)
    pm = [p[i].astype(np.float32) for p in probs]
    pred = {"unet_r34_s0": pm[0].argmax(0) == 1, "dinov2_b_s0": pm[1].argmax(0) == 1, "mean": (pm[0] + pm[1]).argmax(0) == 1}
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        sam.set_image(np.array(img))
        for name, src in [("sam2_from_mean", pred["mean"]), ("sam2_from_gt", gt)]:
            u = np.zeros(gt.shape, bool)
            for box, pts, labs in prompts(src):
                mk, _, _ = sam.predict(point_coords=pts, point_labels=labs, box=box, multimask_output=False)
                u |= mk[0] > 0; nprompt[name] += 1
            pred[name] = u
    for k in names:
        inter[k][vi] += (pred[k] & gt).sum(); union[k][vi] += (pred[k] | gt).sum()
    if i < 6 or i % 60 == 0:   # 눈으로 볼 그림 몇 장
        row = [np.array(img)[..., ::-1]] + [np.where(m[..., None], np.array([0, 255, 0]), np.array(img)[..., ::-1] // 2).astype(np.uint8) for m in (gt, pred["mean"], pred["sam2_from_mean"], pred["sam2_from_gt"])]
        cv2.imwrite(f"{ROOT}/reg_out/sam2/ex_{v}_{i:03d}.jpg", cv2.resize(np.hstack(row), None, fx=0.5, fy=0.5))
res = {k: dict(per_video={v: float(inter[k][j] / max(union[k][j], 1)) for j, v in enumerate(VAL_VIDEOS)}, mean=float(np.mean(inter[k] / np.maximum(union[k], 1)))) for k in names}
res["n_prompts"] = nprompt; res["gpu_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
json.dump(res, open(ROOT + "/reg_out/sam2/result.json", "w"), indent=1)
print(json.dumps(res, indent=1))
