# 표와 그림. 결과: fm_out/table.md, fm_out/fig_<영상>_<번호>.jpg
import json, pickle, numpy as np, cv2
from common import OUT, VAL_VIDEOS, items

its = items()
prep = pickle.load(open(OUT + "/prep.pkl", "rb"))
mean = json.load(open(OUT + "/mean.json"))
MODELS = [("medsam", "MedSAM"), ("medsam2", "MedSAM2"), ("sam2l", "SAM2.1-L")]
res = {m: json.load(open(f"{OUT}/res_{m}.json")) for m, _ in MODELS}
ex = {m: pickle.load(open(f"{OUT}/ex_{m}.pkl", "rb")) for m, _ in MODELS}

L = []
row = lambda name, r, t="": L.append(f"| {name} | " + " | ".join(f"{r['iou_per_video'][v]:.3f}" for v in VAL_VIDEOS) + f" | **{r['iou']:.3f}** | {r['area_ratio']:.2f} | {t} |")
L += ["| 설정 | 014 | 018 | 023 | 평균 IoU | 넓이 비율 | 장당 시간(ms) |", "|---|---|---|---|---|---|---|"]
row("unet_r34_s0", mean["unet_r34_s0"]); row("dinov2_b_s0", mean["dinov2_b_s0"])
row("(가) mean (argmax)", mean["mean_argmax"], f"{mean['time_ms_per_image_mean_model']:.0f}")
row("mean (혈관 확률 ≥ 0.5, 프롬프트 출처)", mean["mean_p05"])
for src, lab in [("mean", "(나) mean 프롬프트"), ("gt", "(다) 정답 프롬프트")]:
    for meth, ml in [("B", "상자+점"), ("P", "점만")]:
        for m, mn in MODELS:
            r = res[m][f"{src}/{meth}"]; row(f"{lab} {ml} + {mn}", r, f"{r['time_ms_per_image']:.0f}")
for src, lab in [("v0_mean", "(참고) 1차 규칙, mean 프롬프트 + SAM2.1-L"), ("v0_gt", "(참고) 1차 규칙, 정답 프롬프트 + SAM2.1-L")]:
    r = res["sam2l"][f"{src}/B"]; row(lab, r, f"{r['time_ms_per_image']:.0f}")
L += ["", "넓이 비율 영상별(014/018/023):"]
for src in ["mean", "gt"]:
    for meth in ["B", "P"]:
        for m, mn in MODELS:
            a = res[m][f"{src}/{meth}"]["area_ratio_per_video"]; L.append(f"- {src}/{meth} {mn}: " + " / ".join(f"{a[v]:.2f}" for v in VAL_VIDEOS))
a = mean["mean_argmax"]["area_ratio_per_video"]; L.append("- mean argmax: " + " / ".join(f"{a[v]:.2f}" for v in VAL_VIDEOS))
for src in ["v0_mean", "v0_gt"]:
    a = res["sam2l"][f"{src}/B"]["area_ratio_per_video"]; L.append(f"- {src} SAM2.1-L: " + " / ".join(f"{a[v]:.2f}" for v in VAL_VIDEOS))
L += ["", f"인코더 ms/장: " + ", ".join(f"{mn} {res[m]['encode_ms_per_image']:.0f}" for m, mn in MODELS),
      f"GPU 최대 MB: " + ", ".join(f"{mn} {res[m]['gpu_peak_mb']:.0f}" for m, mn in MODELS) + f", prep {mean['gpu_peak_mb']:.0f}",
      f"조각 수/장: {mean['n_pieces']}, 프롬프트 만들기 ms/장 {mean['time_ms_per_image_prompt_mean']:.0f}", f"예시: {mean['examples']}"]
open(OUT + "/table.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))

T = 360


def tile(img, m=None, text=""):
    t = img[..., ::-1].copy() if m is None else np.where(m[..., None], np.array([0, 255, 0], np.uint8), img[..., ::-1] // 2).astype(np.uint8)
    t = cv2.resize(t, (T, T), interpolation=cv2.INTER_AREA)
    cv2.putText(t, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(t, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return t


def prompt_tile(img, pr):
    t = img[..., ::-1].copy(); s = max(1, img.shape[0] // 240)
    for box, pos, neg in pr:
        cv2.rectangle(t, tuple(int(x) for x in box[:2]), tuple(int(x) for x in box[2:]), (0, 255, 255), s)
        for p in pos: cv2.circle(t, (int(p[0]), int(p[1])), 2 * s, (0, 255, 0), -1)
        for p in neg: cv2.circle(t, (int(p[0]), int(p[1])), 2 * s, (0, 0, 255), -1)
    return tile(t[..., ::-1], None, f"prompts from mean ({len(pr)})")


for i in prep["ex"]:
    v, n, img, lab = its[i]; im = np.array(img); em = prep["exmask"][i]
    r1 = [tile(im, None, f"{v} {n}"), tile(im, em["gt"], "GT"), tile(im, em["mean"], "ours (mean)"), prompt_tile(im, prep["prompts"][i]["mean"])]
    r2 = [tile(im, ex[m][i]["mean/B"], f"{mn} box+pts") for m, mn in MODELS] + [tile(im, ex["sam2l"][i]["v0_mean/B"], "SAM2.1-L old rule")]
    r3 = [tile(im, ex[m][i]["mean/P"], f"{mn} pts only") for m, mn in MODELS] + [tile(im, ex["sam2l"][i]["gt/B"], "SAM2.1-L box+pts, GT prompts")]
    cv2.imwrite(f"{OUT}/fig_{v}_{i:03d}.jpg", np.vstack([np.hstack(r) for r in (r1, r2, r3)]), [cv2.IMWRITE_JPEG_QUALITY, 90])
print("figs done")
