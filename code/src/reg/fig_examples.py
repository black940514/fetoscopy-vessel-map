# 포트폴리오 쪽 11(정합 사진 예시)의 재료. 새 숫자는 만들지 않는다: 어긋남 %는 reg_out/pairs_results.json에서 읽고,
# 다시 돌린 LoFTR는 대응 선을 그리는 데만 쓴다(다시 잰 값이 저장값과 0.1%p 넘게 다르면 멈춘다).
# 10프레임은 2차 이웃 쌍 캐시(reg_out/pair_cache, 결합 v1)의 변환을 그대로 이어 곱한다(GPU 안 씀).
#   python fig_examples.py [쌍 id] [10프레임 시작 번호(0부터)]
#   → reg_out/examples/(큰 판), repo/results/reg_examples/(그림이 읽는 작은 jpg·json)
import sys, os, json, numpy as np, cv2
import eval_pairs as E, methods as M, chain as K

PAIR = sys.argv[1] if len(sys.argv) > 1 else "Video014_00103_g5"
START = int(sys.argv[2]) if len(sys.argv) > 2 else 272
V, N, PX = "Video014", 10, 360
BIG = E.OUT + "/examples"
SMALL = "/path/to/fetreg/repo/results/reg_examples"
KEYS = ["identity", "ncc_wide_flat", "loftr_raw", "loftr_flat_mask"]


def save(name, img, size=PX):
    os.makedirs(BIG, exist_ok=True); os.makedirs(SMALL, exist_ok=True)
    cv2.imwrite(f"{BIG}/{name}.png", img)
    s = size / img.shape[1]
    cv2.imwrite(f"{SMALL}/{name}.jpg", cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])


def u8(f, m):
    """0~1 근처 실수 그림을 시야 안 1~99 백분위로 늘여 0~255로. 시야 밖은 검정."""
    lo, hi = np.percentile(f[m > 0], [1, 99])
    return (np.clip((f - lo) / (hi - lo), 0, 1) * 255 * (m > 0)).astype(np.uint8)


def overlay(A, B, H):
    """A를 H로 B 위에 옮긴다. 자홍 = 옮긴 A, 초록 = B. 맞으면 회색."""
    h, w = B.shape[:2]
    ga, gb = [cv2.cvtColor(z, cv2.COLOR_BGR2GRAY) for z in (A, B)]
    ma, mb = E.fov_mask(A), E.fov_mask(B)
    wa = cv2.warpPerspective(ga, H, (w, h)); wm = cv2.warpPerspective(ma, H, (w, h), flags=cv2.INTER_NEAREST)
    a, b = u8(wa.astype(np.float32), wm), u8(gb.astype(np.float32), mb)
    return np.dstack([a, b, a])  # BGR: 파랑·빨강 = A, 초록 = B


def inliers(pa, pb, W):
    """methods._ransac(닮음)와 같은 설정. 대응 선을 그리려고 inlier 표시를 같이 돌려준다."""
    Mx, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=3.0 * W / 480, maxIters=5000)
    return (None if Mx is None else np.vstack([Mx, [0, 0, 1]])), (np.zeros(len(pa), bool) if inl is None else inl.ravel() > 0)


def row2(out):
    res = json.load(open(E.OUT + "/pairs_results.json"))
    p = next(q for q in E.load_pairs() if q["id"] == PAIR)
    A, B = E.read(p["video"], p["fa"]), E.read(p["video"], p["fb"])
    W = A.shape[1]; k = PX / W
    out["pair"] = dict(id=PAIR, video=p["video"], gap=p["gap"], fa=p["fa"], fb=p["fb"], width=W, err={}, refused={})
    for key in KEYS:
        r = next(x for x in res[key] if x["id"] == PAIR)
        out["pair"]["err"][key] = r.get("err_pct"); out["pair"]["refused"][key] = r["refused"]
        if r["H"] is not None:
            H = np.array(r["H"])
            again = 100 * E.point_error(H, p["pts"]) / W           # 저장된 H로 다시 잰 값 = 저장된 값이어야 한다
            assert abs(again - r["err_pct"]) < 1e-6, (key, again, r["err_pct"])
            save(f"ov_{key}", overlay(A, B, H))
    save("pair_A", A); save("pair_B", B)
    # LoFTR 대응: 그대로 / 무늬 제거 + 시야 마스크 (methods.loftr_raw, loftr_flat_mask와 같은 입력)
    ga, gb = [cv2.cvtColor(z, cv2.COLOR_BGR2GRAY) / 255 for z in (A, B)]
    pa, pb, _ = M._loftr_matches(ga, gb)
    Hr, ir = inliers(pa, pb, W)
    ins, ms = [], []
    for z in (A, B):
        m = E.fov_mask(z); f = np.clip(M.flatten(z, p["video"]) * 0.5, 0, 1); f[m == 0] = 0.5
        ins.append(f); ms.append(E.fov_mask(z, int(0.06 * W)) * (1 - M.bad_mask(z)))
    qa, qb, _ = M._loftr_matches(*ins)
    ok = M._inside(ms[0], qa) & M._inside(ms[1], qb)
    Hf, jf = inliers(qa[ok], qb[ok], W)
    save("pair_A_flat", (ins[0] * 255).astype(np.uint8)); save("pair_B_flat", (ins[1] * 255).astype(np.uint8))
    again = {"loftr_raw": 100 * E.point_error(Hr, p["pts"]) / W, "loftr_flat_mask": None if Hf is None else 100 * E.point_error(Hf, p["pts"]) / W}
    for key, v in again.items():   # 다시 돌린 LoFTR가 저장된 결과와 같은 답을 내는지
        s = out["pair"]["err"][key]
        assert (v is None) == (s is None) and (v is None or abs(v - s) < 0.1), (key, v, s)
    out["pair"]["rerun_err"] = again
    pick = lambda a, b, sel, n=80: (lambda i: dict(a=(a[i] * k).round(1).tolist(), b=(b[i] * k).round(1).tolist()))(
        np.flatnonzero(sel)[np.linspace(0, sel.sum() - 1, min(n, sel.sum())).astype(int)] if sel.sum() else np.array([], int))
    out["loftr"] = dict(raw=dict(matches=int(len(pa)), inliers=int(ir.sum()), **pick(pa, pb, ir)),
                        flat=dict(matches=int(len(qa)), after_mask=int(ok.sum()), inliers=int(jf.sum()), **pick(qa[ok], qb[ok], jf)))
    return A


def row1(A, out):
    m = E.fov_mask(A)
    save("frame", A)
    cm = M.clip_mean(V)
    save("clip_mean", u8(cm, m))
    # 붙은 광섬유 격자는 3픽셀 남짓이라 쪽 크기에서는 안 보인다. 평균의 고주파(σ=6 흐림을 뺀 것)를 가운데 120픽셀만 3배로 키운다
    d = cm - cv2.GaussianBlur(cm, (0, 0), 6); c = A.shape[0] // 2; z = d[c - 60:c + 60, c - 60:c + 60]
    lo, hi = np.percentile(z, [1, 99])
    save("clip_mean_zoom", cv2.resize((np.clip((z - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8), (PX, PX), interpolation=cv2.INTER_NEAREST))
    save("flat", u8(M.flatten(A, V), m))
    out["row1"] = dict(video=V, frame=out["pair"]["fa"])


def row3(out):
    fs = K.frames(V); c = K.load_cache(V)
    rs = [c[(i, i + 1)] for i in range(START, START + N - 1)]
    assert all(r["H"] is not None for r in rs), "거부된 이웃 쌍이 있다"
    Fr = [E.read(V, fs[i]) for i in range(START, START + N)]
    h, w = Fr[0].shape[:2]
    # 가운데 프레임(5번째)을 기준으로: T[i] = 프레임 i → 기준
    T = [np.eye(3) for _ in range(N)]; ref = N // 2
    for i in range(ref - 1, -1, -1): T[i] = T[i + 1] @ np.array(rs[i]["H"])
    for i in range(ref + 1, N): T[i] = T[i - 1] @ np.linalg.inv(np.array(rs[i - 1]["H"]))
    cor = np.float64([[0, 0], [w, 0], [0, h], [w, h]])
    allc = np.vstack([E.apply(t, cor) for t in T]); x0, y0 = allc.min(0); x1, y1 = allc.max(0)
    Sh = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]]); cw, ch = int(np.ceil(x1 - x0)), int(np.ceil(y1 - y0))
    acc, wt = np.zeros((ch, cw, 3)), np.zeros((ch, cw))
    nacc, nwt = np.zeros((h, w, 3)), np.zeros((h, w))
    for F, t in zip(Fr, T):
        m = E.fov_mask(F, 4)  # 가장자리로 갈수록 무게를 줄여 둥근 테두리 자국을 없앤다(40픽셀에 걸쳐 0 → 1)
        m = np.minimum(cv2.distanceTransform(m, cv2.DIST_L2, 5) / 40.0, 1.0).astype(np.float64)
        acc += cv2.warpPerspective(F.astype(np.float64) * m[..., None], Sh @ t, (cw, ch)); wt += cv2.warpPerspective(m, Sh @ t, (cw, ch))
        nacc += F * m[..., None]; nwt += m
    al = (acc / np.maximum(wt, 1e-6)[..., None] * (wt > 0.05)[..., None]).clip(0, 255).astype(np.uint8)
    na = (nacc / np.maximum(nwt, 1e-6)[..., None] * (nwt > 0.05)[..., None]).clip(0, 255).astype(np.uint8)
    save("stack_naive", na); save("stack_aligned", al, size=int(PX * cw / w))
    save("stack_first", Fr[0])
    out["row3"] = dict(video=V, frames=[fs[i] for i in range(START, START + N)], start_index=START, ref=fs[START + ref],
                       picks=[r["pick"] for r in rs], rules=[r["rule"] for r in rs], canvas_over_frame=[cw / w, ch / h],
                       source="reg_out/pair_cache/Video014.*.jsonl (2차 이웃 쌍, 결합 v1)")


if __name__ == "__main__":
    out = {}
    A = row2(out); row1(A, out); row3(out)
    import torch
    out["gpu_peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    json.dump(out, open(SMALL + "/examples.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "loftr"}, ensure_ascii=False))
    print({k: {kk: vv for kk, vv in v.items() if kk not in "ab"} for k, v in out["loftr"].items()})
