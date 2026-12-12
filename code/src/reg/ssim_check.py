# 대회 지표 점검: 검증 클립 3개에서 "전혀 움직이지 않음(항등 변환)"의 5-frame SSIM. → reg_out/ssim_identity.json
# 참고: 대회 논문 표 5의 시험 클립 평균은 기준 모델 0.9348, 참가팀 0.9019.
import glob, json, sys, numpy as np, cv2
import eval_pairs as E

N = int(sys.argv[1]) if len(sys.argv) > 1 else 5
out, allv = {}, {k: [] for k in ("ssim_box", "ssim_in", "ssim_ins")}
for v in E.VIDEOS:
    fs = sorted(glob.glob(E.CLIP.format(v=v) + "/*.png"))
    im = [cv2.imread(f) for f in fs]
    fov = [E.fov_mask(z) for z in im]
    rows = [E.nframe_ssim(im[i], im[i + N], np.eye(3), fov[i], fov[i + N]) for i in range(len(im) - N)]
    out[v] = dict(n=len(rows), fail=sum(not r["ok"] for r in rows))
    for k in allv:
        x = np.array([r[k] for r in rows if r[k] is not None]); allv[k] += x.tolist()
        out[v][k] = dict(mean=float(x.mean()), median=float(np.median(x)), p10=float(np.percentile(x, 10)), min=float(x.min()))
    print(v, json.dumps(out[v]), flush=True)
out["all"] = {k: dict(mean=float(np.mean(x)), median=float(np.median(x)), mean_of_video_means=float(np.mean([out[v][k]["mean"] for v in E.VIDEOS]))) for k, x in allv.items()}
print("all", json.dumps(out["all"]))
json.dump(out, open(f"{E.OUT}/ssim_identity_n{N}.json", "w"), indent=1)
