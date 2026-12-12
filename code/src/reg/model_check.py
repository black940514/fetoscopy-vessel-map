# 닮음으로 충분한가: 사람 점에서 한 점을 빼고 맞춘 뒤 그 점을 예측한 오차(폭 대비 %). 점이 4~6개뿐이라 참고용.
import numpy as np, cv2, eval_pairs as E
rows = {k: [] for k in ["이동(2)", "닮음(4)", "아핀(6)", "호모그래피(8)"]}; fit = {k: [] for k in rows}; n5 = []
for p in E.load_pairs():
    if p["pts"] is None: continue
    W = E.read(p["video"], p["fa"]).shape[1]; a, b = p["pts"][:, :2], p["pts"][:, 2:]; n = len(a)
    def models(a, b):
        T = np.eye(3); T[:2, 2] = (b - a).mean(0)
        out = {"이동(2)": T, "닮음(4)": E.fit_similarity(a, b)}
        if len(a) >= 3: out["아핀(6)"] = np.vstack([np.linalg.lstsq(np.c_[a, np.ones(len(a))], b, rcond=None)[0].T, [0, 0, 1]])
        if len(a) >= 4: out["호모그래피(8)"] = cv2.findHomography(a, b, 0)[0]
        return out
    for k, H in models(a, b).items(): fit[k].append(100 * E.point_error(H, p["pts"]) / W)
    loo = {k: [] for k in rows}
    for i in range(n):
        keep = np.arange(n) != i
        for k, H in models(a[keep], b[keep]).items():
            if H is not None: loo[k].append(100 * np.linalg.norm(E.apply(H, a[i:i + 1]) - b[i]) / W)
    for k in rows:
        if loo[k] and (k != "호모그래피(8)" or n >= 5): rows[k].append(np.mean(loo[k]))
    n5.append(n)
print("점 수 분포", np.bincount(n5))
for k in rows: print(f"{k}: 맞춘 잔차 중앙 {np.median(fit[k]):.2f}% | 한 점 빼기 예측 오차 중앙 {np.median(rows[k]):.2f}% 평균 {np.mean(rows[k]):.2f}% (쌍 {len(rows[k])})")
