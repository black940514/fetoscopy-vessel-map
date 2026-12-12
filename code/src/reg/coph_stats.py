# COph100 외부 확인의 통계(사전등록 규칙 0.6·0.7). 입력 결과 폴더의 {split}_pairs.json → 표 출력 + {split}_stats.json
# 사용(src/reg에서, PYTHONPATH=cache/reg_site): python coph_stats.py dev|test
import json, sys, numpy as np
from scipy import stats

OUT = "/path/to/fetreg/analysis/coph100"
BAD = 1e9                 # 거부 = "가장 나쁨". 검정은 순위만 쓰므로 어떤 유한한 오차보다 크기만 하면 결과가 같다. 표에는 inf로 적는다
METHODS = ["identity", "loftr", "vessel", "vessel_noreject"]
COMPARE = [("identity", "loftr"), ("identity", "vessel"), ("loftr", "vessel")]   # 차이 = 앞 − 뒤. 양수면 뒤 방법이 낫다
KO = dict(identity="정지", loftr="LoFTR", vessel="혈관", vessel_noreject="혈관(거부 없음, 보조)")


def show(v):
    """BAD가 섞인 값은 inf로."""
    return "nan" if np.isnan(v) else ("inf" if v > 1e6 else "-inf" if v < -1e6 else f"{v:.2f}")


def errors(rows, m, refused):
    """쌍 오차(%). refused='worst'면 거부를 BAD로, 'drop'이면 nan으로."""
    return np.array([(BAD if refused == "worst" else np.nan) if r["methods"][m]["refused"] else r["methods"][m]["err_pct"] for r in rows])


def quart(x):
    x = x[~np.isnan(x)]
    return [float(v) for v in np.percentile(x, [50, 25, 75])] if len(x) else [np.nan] * 3


def describe(rows):
    out = {}
    for m in METHODS:
        w, d = errors(rows, m, "worst"), errors(rows, m, "drop")
        out[m] = dict(n=len(w), refused=int(np.isnan(d).sum()), errors=int(sum("error" in r["methods"][m]["diag"] for r in rows)),
                      worst=dict(zip(("median", "q1", "q3"), quart(w)), le5=float((w <= 5).mean())),
                      drop=dict(zip(("median", "q1", "q3"), quart(d)), le5=float((d[~np.isnan(d)] <= 5).mean()) if (~np.isnan(d)).any() else np.nan))
    for k in ("floor_loo", "floor_fit"):
        out[k] = dict(zip(("median", "q1", "q3"), quart(np.array([r[k] for r in rows]))))
    return out


def patient_medians(rows, refused):
    """환자 → 방법별 쌍 오차의 중앙값. 'drop'에서 한 방법이 모든 쌍을 거부한 환자는 그 방법이 nan."""
    pats = sorted({r["patient"] for r in rows}); out = {}
    for m in METHODS:
        e = errors(rows, m, refused)
        out[m] = np.array([np.nanmedian(x) if (~np.isnan(x)).any() else np.nan for x in ([e[i] for i, r in enumerate(rows) if r["patient"] == p] for p in pats)])
    return pats, out


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty(len(p))
    adj[o] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]))
    return adj


def compare(pm):
    res = []
    for a, b in COMPARE:
        d = pm[a] - pm[b]; d = d[~np.isnan(d)]; nz = d[d != 0]; n = len(nz)
        r = dict(a=a, b=b, patients=len(d), n_nonzero=n, b_better=int((d > 0).sum()), a_better=int((d < 0).sum()), equal=int((d == 0).sum()))
        if n:
            rk = stats.rankdata(np.abs(nz)); ties = len(np.unique(np.abs(nz))) < n
            r["method"] = "asymptotic" if (ties or n > 50) else "exact"   # 동률이 없고 n ≤ 50이면 정확 분포, 아니면 정규 근사(연속성 보정 없음)
            r.update(W_plus=float(rk[nz > 0].sum()), W_minus=float(rk[nz < 0].sum()), ties=bool(ties))
            r["W"] = min(r["W_plus"], r["W_minus"])
            r["p_wilcoxon"] = float(stats.wilcoxon(nz, zero_method="wilcox", correction=False, alternative="two-sided", method=r["method"]).pvalue)
            r["p_sign"] = float(stats.binomtest(int((nz > 0).sum()), n, 0.5).pvalue)
        else:
            r.update(method=None, W_plus=np.nan, W_minus=np.nan, W=np.nan, ties=False, p_wilcoxon=np.nan, p_sign=np.nan)
        rng = np.random.default_rng(0)                                   # 환자 단위 부트스트랩, 10,000회, 시드 0, 백분위 구간
        boot = np.median(d[rng.integers(0, len(d), (10000, len(d)))], axis=1) if len(d) else np.array([np.nan])
        r.update(median_diff=float(np.median(d)) if len(d) else np.nan, ci95=[float(v) for v in np.percentile(boot, [2.5, 97.5])])
        res.append(r)
    for k in ("p_wilcoxon", "p_sign"):
        ok = [i for i, r in enumerate(res) if not np.isnan(r[k])]
        for i, v in zip(ok, holm([res[i][k] for i in ok])): res[i][k + "_holm"] = float(v)
    return res


def clean(o):
    """JSON용: inf·nan·BAD를 글자로."""
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, float) and (np.isnan(o) or abs(o) > 1e6): return show(o)
    return o


if __name__ == "__main__":
    split = sys.argv[1]
    data = json.load(open(f"{OUT}/{split}_pairs.json")); rows, meta = data["pairs"], data["meta"]
    D = describe(rows)
    print(f"## {split}: 환자 {meta['patients']}, 폴더 {meta['folders']}, 쌍 {meta['pairs']}, 뺀 쌍 {meta['excluded']}\n")
    print("| 방법 | 쌍 오차 중앙 % (Q1~Q3), 거부 = 가장 나쁨 | 5% 이하 쌍 | 거부 | 실행 오류 | 보조: 거부 제외 중앙 % (Q1~Q3) | 보조: 5% 이하 |\n|---|---|---|---|---|---|---|")
    for m in METHODS:
        s, w, d = D[m], D[m]["worst"], D[m]["drop"]; na = s["n"] - s["refused"]
        print(f"| {KO[m]} | {show(w['median'])} ({show(w['q1'])}~{show(w['q3'])}) | {round(w['le5'] * s['n'])}/{s['n']} ({100 * w['le5']:.0f}%) | {s['refused']} | {s['errors']} | "
              f"{show(d['median'])} ({show(d['q1'])}~{show(d['q3'])}) | " + (f"{round(d['le5'] * na)}/{na} ({100 * d['le5']:.0f}%) |" if na else "- |"))
    for k, name in (("floor_loo", "바닥: 한 점 빼기 예측 오차"), ("floor_fit", "참고: 맞춘 잔차")):
        print(f"\n{name} 중앙 {D[k]['median']:.2f}% (Q1~Q3 {D[k]['q1']:.2f}~{D[k]['q3']:.2f})", end="")
    print("\n")
    out = dict(meta=meta, pairs=D, patients={})
    for mode, name in (("worst", "주 분석: 거부 = 가장 나쁨"), ("drop", "보조: 거부 제외")):
        pats, pm = patient_medians(rows, mode); C = compare(pm)
        out["patients"][mode] = dict(ids=pats, medians={m: pm[m].tolist() for m in METHODS}, compare=C)
        print(f"### 환자 단위, {name} (환자 {len(pats)}명)\n")
        print("환자별 중앙 오차의 중앙 %: " + ", ".join(f"{KO[m]} {show(float(np.nanmedian(pm[m])))}" for m in METHODS) + "\n")
        print("| 비교 (앞 − 뒤) | 환자 | 0 뺀 n | W (W+, W−) | 방식 | Wilcoxon p | Holm p | 부호 검정 p | Holm p | 차이 중앙 %p [95% 구간] | 뒤가 나은 / 앞이 나은 / 같은 환자 |\n|---|---|---|---|---|---|---|---|---|---|---|")
        for r in C:
            g = lambda k: "-" if np.isnan(r.get(k, np.nan)) else f"{r[k]:.4g}"
            print(f"| {KO[r['a']]} − {KO[r['b']]} | {r['patients']} | {r['n_nonzero']} | {g('W')} ({g('W_plus')}, {g('W_minus')}) | {dict(exact='정확', asymptotic='근사').get(r['method'], '-')}"
                  f"{' (동률)' if r['ties'] else ''} | {g('p_wilcoxon')} | {g('p_wilcoxon_holm')} | {g('p_sign')} | {g('p_sign_holm')} | "
                  f"{show(r['median_diff'])} [{show(r['ci95'][0])}, {show(r['ci95'][1])}] | {r['b_better']} / {r['a_better']} / {r['equal']} |")
        print()
    json.dump(clean(out), open(f"{OUT}/{split}_stats.json", "w"), indent=1, ensure_ascii=False, default=float)
    print("저장", f"{OUT}/{split}_stats.json")
