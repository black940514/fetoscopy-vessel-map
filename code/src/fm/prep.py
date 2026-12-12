# (가) 우리 mean 예측과 프롬프트 만들기. 결과: fm_out/prep.pkl(프롬프트, 예시 마스크), fm_out/mean.json((가) 점수, 시간).
import json, pickle, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from common import ROOT, OUT, VAL_VIDEOS, items, example_ids, pieces, pieces_v0, limit_gpu
from data import to_tensor_norm, SIZE
from models import build_model

limit_gpu()
its = items(); ex = example_ids(its)
RUNS = ["unet_r34_s0", "dinov2_b_s0"]
probs = []; t_model = np.zeros(len(its))
for run in RUNS:
    model = build_model(json.load(open(f"{ROOT}/runs/{run}/args.json"))["model"])
    model.load_state_dict(torch.load(f"{ROOT}/runs/{run}/last.pt", map_location="cpu")["model"]); model.cuda().eval()
    out = []
    for i, (v, n, img, lab) in enumerate(its):
        x = to_tensor_norm(img.resize((SIZE, SIZE), Image.BILINEAR))[None]
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            lg = model(x.cuda()).float()
        p = F.interpolate(lg, size=img.size[::-1], mode="bilinear", align_corners=False).softmax(1)[0]
        torch.cuda.synchronize(); t_model[i] += time.perf_counter() - t0
        out.append(p.cpu().numpy().astype(np.float16))
    probs.append(out); del model; torch.cuda.empty_cache()
    print(run, "done", flush=True)

names = ["unet_r34_s0", "dinov2_b_s0", "mean_argmax", "mean_p05"]
acc = {k: np.zeros((4, 3)) for k in names}   # inter, union, pred, gt
prompts, exmask, t_prompt, npieces = [], {}, np.zeros(len(its)), {"mean": [], "gt": []}
for i, (v, n, img, lab) in enumerate(its):
    gt = np.array(lab) == 1; vi = VAL_VIDEOS.index(v)
    p0, p1 = probs[0][i].astype(np.float32), probs[1][i].astype(np.float32)
    pm = (p0 + p1) / 2
    pred = {"unet_r34_s0": p0.argmax(0) == 1, "dinov2_b_s0": p1.argmax(0) == 1, "mean_argmax": pm.argmax(0) == 1, "mean_p05": pm[1] >= 0.5}
    for k in names:
        acc[k][:, vi] += [(pred[k] & gt).sum(), (pred[k] | gt).sum(), pred[k].sum(), gt.sum()]
    t0 = time.perf_counter()
    pr = {"mean": pieces(pred["mean_p05"])}
    t_prompt[i] = time.perf_counter() - t0
    pr["gt"] = pieces(gt); pr["v0_mean"] = pieces_v0(pred["mean_argmax"]); pr["v0_gt"] = pieces_v0(gt)
    prompts.append(pr); npieces["mean"].append(len(pr["mean"])); npieces["gt"].append(len(pr["gt"]))
    if i in ex:
        exmask[i] = {"gt": gt, "mean": pred["mean_argmax"], "mean_p05": pred["mean_p05"]}
    if i % 50 == 0:
        print(i, flush=True)


def summ(a):
    iou = a[0] / np.maximum(a[1], 1); ar = a[2] / np.maximum(a[3], 1)
    return dict(iou_per_video=dict(zip(VAL_VIDEOS, iou.round(4).tolist())), iou=float(iou.mean()), area_ratio_per_video=dict(zip(VAL_VIDEOS, ar.round(3).tolist())), area_ratio=float(ar.mean()))


res = {k: summ(acc[k]) for k in names}
res["time_ms_per_image_mean_model"] = float(t_model.mean() * 1e3)
res["time_ms_per_image_prompt_mean"] = float(t_prompt.mean() * 1e3)
res["n_pieces"] = {k: dict(mean=float(np.mean(x)), min=int(np.min(x)), max=int(np.max(x))) for k, x in npieces.items()}
res["examples"] = [f"{its[i][0]}/{its[i][1]}" for i in ex]
res["gpu_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
pickle.dump(dict(prompts=prompts, exmask=exmask, ex=ex), open(OUT + "/prep.pkl", "wb"))
json.dump(res, open(OUT + "/mean.json", "w"), indent=1)
print("saved")
