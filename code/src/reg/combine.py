# 2차: 방법 결합. 규칙은 작업 문서(결과를 보기 전에 적은 v1). (A, B, info) → 3×3 또는 None.
# 사용: python combine.py  → 24쌍+불가 6쌍 평가, reg_out/pairs_results.json에 combine_v1 추가
import sys, json, time, numpy as np, cv2
import eval_pairs as E, methods as M

S = 256
AGREE, WIN, MIN_VES, MIN_FRAC = 5.0, 0.03, 0.4, 0.02
STRICT = False   # True면 후보 방법의 예외를 삼키지 않고 그대로 올린다(2차 평가 채점용). 1차 결과를 낸 기본 동작은 False
CANDS = dict(c=M.ncc_wide_flat, d=M.loftr_flat_mask, e=M.vessel_chamfer_noreject)


def local_score(a, ma, b, mb, Hw, min_e=0.0):
    """H로 옮긴 뒤 이동 ±WIN 안의 겹침 안 정규화 상관의 최댓값. 겹침·에너지 조건이 안 되면 -1."""
    aw = cv2.warpPerspective(a, Hw, (S, S), flags=cv2.INTER_LINEAR)
    mw = cv2.warpPerspective(ma, Hw, (S, S), flags=cv2.INTER_LINEAR)
    sc = M.score_maps(aw, mw, b, mb, 0.3, min_e)
    w = int(round(WIN * S))
    ix = np.r_[0:w + 1, -w:0]
    return float(sc[np.ix_(ix, ix)].max())


def transfer_diff(H1, H2, fov, W):
    ys, xs = np.mgrid[0:W:W // 16, 0:W:W // 16]
    p = np.c_[xs.ravel(), ys.ravel()].astype(np.float64)
    p = p[fov[ys.ravel(), xs.ravel()] > 0]
    return float(100 * np.linalg.norm(E.apply(H1, p) - E.apply(H2, p), axis=1).mean() / W)


def combine(A, B, info):
    W = A.shape[1]; v = info["video"]; dg = info["diag"]
    fovA, fovB = E.fov_mask(A), E.fov_mask(B)
    nA, nB = fovA.sum(), fovB.sum()
    glow = bool(info.get("glow"))                                  # 3차: 붉은 빛 영역을 점수·혈관 비율에서 뺀다(transfer_diff의 격자는 시야 전체 그대로)
    kA, kB = fovA * M.keep(A, info), fovB * M.keep(B, info)
    pa, pb = M._prob(v, info["fa"], "mean"), M._prob(v, info["fb"], "mean")
    frac = min(float(((p > 0.5) & (m > 0)).sum() / max(n, 1)) for p, m, n in ((pa, kA, nA), (pb, kB, nB)))
    dg["frac"] = frac
    ves_ok = frac >= MIN_FRAC
    cand = {}
    for k, fn in CANDS.items():
        if k == "e" and not ves_ok: continue
        sub = dict(video=v, fa=info["fa"], fb=info["fb"], id=info.get("id"), diag={}, glow=glow)
        t = time.time()
        try: H = fn(A, B, sub)
        except Exception as ex:
            if STRICT: raise
            H = None; dg[k + "_error"] = repr(ex)[:100]
        dg["t_" + k] = time.time() - t
        if H is not None: cand[k] = np.asarray(H, np.float64)
    t = time.time()
    fa, ma, fb, mb = M._intensity_inputs(A, B, v, True, info)
    (ia, ima), (ib, imb) = M._band(fa, ma, S), M._band(fb, mb, S)
    r = lambda z: cv2.resize(z, (S, S), interpolation=cv2.INTER_AREA)
    fA, fB = kA.astype(np.float32), kB.astype(np.float32)
    va, vma, vb, vmb = r(pa * fA), r(fA), r(pb * fB), r(fB)
    Sd = np.diag([S / W, S / W, 1.0])
    sc = {}
    for k in list(cand):
        Hw = Sd @ cand[k] @ np.linalg.inv(Sd)
        si = local_score(ia, ima, ib, imb, Hw)
        if si <= -1: del cand[k]; continue          # 겹침 30% 미만
        sv = max(local_score(va, vma, vb, vmb, Hw, 0.2), 0.0) if ves_ok else 0.0
        sc[k] = dict(s_int=si, s_ves=sv, q=si + sv)
    dg["scores"] = sc; dg["cand"] = dict(cand)
    D = {a + b: transfer_diff(cand[a], cand[b], fovA, W) for a in cand for b in cand if a < b}
    dg["D"] = D
    dg["t_select"] = time.time() - t
    if not cand:
        dg["why"] = "후보 없음"; return None
    agree = {"e"} | {k for k in "cd" if k in cand and "e" in cand and D[k + "e"] <= AGREE}
    if "e" in cand and len(agree) > 1:
        k = max(agree, key=lambda z: sc[z]["q"]); dg.update(rule="교차 일치", pick=k, agree="".join(sorted(agree)))
        return cand[k]
    k = max(cand, key=lambda z: sc[z]["q"]); dg["pick"] = k
    if sc[k]["s_ves"] >= MIN_VES:
        dg["rule"] = "점수"; return cand[k]
    dg.update(rule="거부", why="교차 일치 없음, 혈관 겹침 점수 낮음"); return None


if __name__ == "__main__":
    path = E.OUT + "/pairs_results.json"
    res = json.load(open(path))
    res.update(E.evaluate({"combine_v1": combine}))
    [r["diag"].pop("cand", None) for r in res["combine_v1"]]; json.dump(res, open(path, "w"), indent=1)
    print(E.table({k: res[k] for k in ["ncc_wide_flat", "loftr_flat_mask", "vessel_chamfer_noreject", "combine_v1"]}))
    ref = {k: {r["id"]: r for r in res[k]} for k in ["ncc_wide_flat", "loftr_flat_mask", "vessel_chamfer_noreject"]}
    for r in res["combine_v1"]:
        d = r["diag"]
        e = lambda k: "%.1f" % ref[k][r["id"]].get("err_pct", float("nan"))
        print(r["id"], "U" if r["usable"] else "X", d.get("rule"), d.get("pick"), d.get("agree", ""), "err=%.1f" % r.get("err_pct", float("nan")),
              "| c,d,e:", e("ncc_wide_flat"), e("loftr_flat_mask"), e("vessel_chamfer_noreject"),
              "| frac=%.3f" % d["frac"], {k: "%.2f+%.2f" % (v["s_int"], v["s_ves"]) for k, v in d["scores"].items()}, {k: round(v, 1) for k, v in d["D"].items()},
              "t=%.1f/%.1f/%.1f/%.1f" % (d.get("t_c", 0), d.get("t_d", 0), d.get("t_e", 0), d["t_select"]))
