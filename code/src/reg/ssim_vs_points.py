# 24쌍에서 "점 오차가 작은 변환이 SSIM도 높은가"를 본다. pairs_results.json을 읽기만 한다.
import json, numpy as np
from scipy.stats import spearmanr
r = json.load(open("/path/to/fetreg/reg_out/pairs_results.json"))
us = [i for i, x in enumerate(r["identity"]) if x["usable"]]
for k in ("ssim_box", "ssim_in", "ssim_ins"):
    a = np.array([r["identity"][i][k] for i in us], float); h = np.array([r["human_sim"][i][k] for i in us], float)
    print(k, "24쌍 평균: 정지 %.4f, 사람 점 변환 %.4f | 사람 점 변환이 더 높은 쌍 %d/%d | 중앙값 차 %+.4f" % (np.nanmean(a), np.nanmean(h), int(np.nansum(h > a)), int(np.isfinite(h).sum()), np.nanmedian(h - a)))
    for g in (5, 20):
        s = [j for j, i in enumerate(us) if r["identity"][i]["gap"] == g]
        print("   간격", g, "정지 %.4f 사람 %.4f 사람>정지 %d/%d" % (np.nanmean(a[s]), np.nanmean(h[s]), int(np.nansum(h[s] > a[s])), len(s)))
    rho = []
    for i in us:  # 쌍 안에서 방법들 사이의 순위 상관(오차 vs SSIM)
        e = [(m[i]["err_pct"], m[i][k]) for n, m in r.items() if n != "human_sim" and m[i].get(k) is not None and "err_pct" in m[i]]
        if len(e) >= 5: rho.append(spearmanr(*zip(*e))[0])
    print("   쌍별 스피어만(오차, SSIM) 중앙값 %.2f, 음수인 쌍 %d/%d" % (np.nanmedian(rho), int(np.nansum(np.array(rho) < 0)), len(rho)))
print("방법별 24쌍 평균 SSIM(ssim_ins, 거부·겹침 25%% 미만 제외) / 겹침 25%% 미만 수 / 중앙 오차%%")
for n, m in r.items():
    v = [m[i]["ssim_ins"] for i in us if m[i].get("ssim_ins") is not None]
    e = [m[i].get("err_pct", np.inf) for i in us]
    print("  %-24s %.4f (n=%d) fail=%d err=%.1f" % (n, np.mean(v), len(v), sum(1 for i in us if m[i]["H"] is not None and m[i].get("ssim_ins") is None), np.median(e)))
best = lambda names, t: sum(1 for i in us if min(r[n][i].get("err_pct", 1e9) for n in names) <= t)
print("참고(사후 관찰): 세 방법 중 하나라도 5%% 이하인 쌍", best(["ncc_wide_flat", "loftr_flat_mask", "vessel_chamfer_noreject"], 5), "/ 3%%", best(["ncc_wide_flat", "loftr_flat_mask", "vessel_chamfer_noreject"], 3))
d = r["vessel_chamfer"]
print("혈관 거부 사유:", [(x["id"][5:], int(x["usable"]), x["diag"].get("why"), round(min(x["diag"]["frac_a"], x["diag"]["frac_b"]), 3), round(x["diag"].get("score", 0), 2), round(x["diag"].get("ratio", 0), 2)) for x in d if x["refused"]])
print("혈관 불가 쌍 중 출력:", [(x["id"][5:], round(x["diag"].get("score", 0), 2), round(x["diag"].get("ratio", 0), 2)) for x in d if not x["usable"] and not x["refused"]])
print("혈관 거부된 가능 쌍의 noreject 오차:", [(x["id"][5:], round(y.get("err_pct", -1), 1)) for x, y in zip(d, r["vessel_chamfer_noreject"]) if x["refused"] and x["usable"]])
