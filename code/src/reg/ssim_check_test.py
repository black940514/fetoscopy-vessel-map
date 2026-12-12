# 시험 클립 6개에서 "전혀 움직이지 않음(항등 변환)"의 N-frame SSIM. 계산은 ssim_check.py와 같고 클립 경로와 출력 위치만 다르다.
# 사용: python src/reg/ssim_check_test.py test [N]  → test_out/ssim_identity_test_n{N}.json
#       python src/reg/ssim_check_test.py val [N]   → test_out/ssim_identity_valcheck_n{N}.json (reg_out/ssim_identity_n{N}.json과 같아야 함)
# 참고: 대회 논문 표 5의 시험 클립 평균은 기준 모델 0.9348, 참가팀 0.9019.
import glob, json, os, sys, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_pairs as E

which = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 5
if which == "test":
    CLIP = E.ROOT + "/raw/fetreg2021/FetReg2021_dataset/Test/Test_FetReg2021_Task2_Registration/{v}/images"
    VIDEOS = ["Video010", "Video012", "Video015", "Video020", "Video024", "Video025"]
    assert sorted(os.listdir(os.path.dirname(os.path.dirname(CLIP)))) == VIDEOS
else:
    CLIP, VIDEOS = E.CLIP, E.VIDEOS
OUT = E.ROOT + "/test_out"
os.makedirs(OUT, exist_ok=True)

out, allv = {}, {k: [] for k in ("ssim_box", "ssim_in", "ssim_ins")}
for v in VIDEOS:
    fs = sorted(glob.glob(CLIP.format(v=v) + "/*.png"))
    im = [cv2.imread(f) for f in fs]
    fov = [E.fov_mask(z) for z in im]
    rows = [E.nframe_ssim(im[i], im[i + N], np.eye(3), fov[i], fov[i + N]) for i in range(len(im) - N)]
    out[v] = dict(n=len(rows), fail=sum(not r["ok"] for r in rows), n_frames=len(fs), size=list(im[0].shape[:2]))
    for k in allv:
        x = np.array([r[k] for r in rows if r[k] is not None]); allv[k] += x.tolist()
        out[v][k] = dict(mean=float(x.mean()), median=float(np.median(x)), p10=float(np.percentile(x, 10)), min=float(x.min()))
    print(v, json.dumps(out[v]), flush=True)
out["all"] = {k: dict(mean=float(np.mean(x)), median=float(np.median(x)), mean_of_video_means=float(np.mean([out[v][k]["mean"] for v in VIDEOS]))) for k, x in allv.items()}
print("all", json.dumps(out["all"]))
json.dump(out, open(f"{OUT}/ssim_identity_{'test' if which == 'test' else 'valcheck'}_n{N}.json", "w"), indent=1)
