# 이어 붙이기 평가 틀. 방법 = (A, B, info) → 3×3 변환(A 좌표 → B 좌표) 또는 None("맞출 수 없음").
# 사람이 찍은 대응점 24쌍에서 옮긴 뒤 오차(쌍별 평균, px와 화면 폭 대비 %)를 재고, "맞출 수 없음" 6쌍의 처리(거부/출력)를 센다.
# 사용: python src/reg/eval_pairs.py [방법 이름 ...]   (없으면 methods.METHODS 전부) → reg_out/pairs_results.json, 표 출력
import json, os, sys, glob, numpy as np, cv2

ROOT = "/path/to/fetreg"
CLIP = ROOT + "/raw/fetreg2021/FetReg2021_dataset/Train/Train_FetReg2021_Task2_Registration/{v}_CLIP/images"
PRED = ROOT + "/preds/val_clips/{m}/{v}/{f}"
VIDEOS = ["Video014", "Video018", "Video023"]
OUT = ROOT + "/reg_out"


def load_pairs():
    pack = json.load(open(ROOT + "/review/pairs/pack.json"))["tasks"]
    ans = json.load(open(ROOT + "/review/pairs/answers_v1.json"))["answers"]
    cor = json.load(open(ROOT + "/review/pairs/corrections_v1.json"))
    out = []
    for t in pack:
        m, a = t["meta"], ans.get(t["id"], {})
        pts = np.float64(a.get("points") or []).reshape(-1, 4)
        if cor.get(t["id"], {}).get("use_points") is False or len(pts) < 3:
            pts = None
        out.append(dict(id=t["id"], video=m["video"], gap=m["gap"], fa=m["frame_a"], fb=m["frame_b"], pts=pts))
    return out


def read(video, f):
    return cv2.imread(CLIP.format(v=video) + "/" + f)


def fov_mask(bgr, erode=0):
    """둥근 시야. 어두운 바깥을 뺀 가장 큰 덩어리를 볼록 껍질로 채운다."""
    g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (0, 0), 3)
    m = (g > 12).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        hull = cv2.convexHull(cv2.findNonZero((lab == k).astype(np.uint8)))
        m = cv2.fillConvexPoly(np.zeros_like(m), hull, 1)
    if erode:
        m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode + 1, 2 * erode + 1)))
    return m


def fit_similarity(pa, pb):
    """최소제곱 닮음 변환(이동·회전·크기) pa → pb. 3×3."""
    ma, mb = pa.mean(0), pb.mean(0)
    a, b = pa - ma, pb - mb
    za, zb = a[:, 0] + 1j * a[:, 1], b[:, 0] + 1j * b[:, 1]
    c = (np.conj(za) * zb).sum() / (np.abs(za) ** 2).sum()
    R = np.array([[c.real, -c.imag], [c.imag, c.real]])
    H = np.eye(3); H[:2, :2] = R; H[:2, 2] = mb - R @ ma
    return H


def apply(H, p):
    q = np.c_[p, np.ones(len(p))] @ np.asarray(H, np.float64).T
    return q[:, :2] / q[:, 2:3]


def point_error(H, pts):
    """사람 점 A를 H로 옮겨 B의 점과 잰 거리의 평균(px)."""
    return float(np.linalg.norm(apply(H, pts[:, :2]) - pts[:, 2:], axis=1).mean())


# ---------- 대회 지표: N-frame SSIM (논문 3.2.2절) ----------
def ssim_map(x, y):
    """Wang et al. SSIM 지도. 회색조 0~255, 11×11 가우시안 σ=1.5 창."""
    x, y = x.astype(np.float64), y.astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    g = lambda z: cv2.GaussianBlur(z, (11, 11), 1.5)
    mx, my = g(x), g(y)
    vx, vy, cxy = g(x * x) - mx * mx, g(y * y) - my * my, g(x * y) - mx * my
    return ((2 * mx * my + C1) * (2 * cxy + C2)) / ((mx * mx + my * my + C1) * (vx + vy + C2))


def nframe_ssim(A, B, H, fa=None, fb=None):
    """A를 H로 B에 포갠 뒤의 SSIM. 반환 dict: overlap(B 시야 대비 겹침 비율), ok(겹침 ≥ 25%),
    ssim_box(겹침의 외접 사각형 crop, 겹침 밖은 두 사진 모두 0), ssim_in(겹침 안쪽 픽셀만 평균)."""
    h, w = B.shape[:2]
    fa = fov_mask(A) if fa is None else fa
    fb = fov_mask(B) if fb is None else fb
    ga = cv2.GaussianBlur(cv2.cvtColor(A, cv2.COLOR_BGR2GRAY), (9, 9), 2)
    gb = cv2.GaussianBlur(cv2.cvtColor(B, cv2.COLOR_BGR2GRAY), (9, 9), 2)
    H = np.asarray(H, np.float64)
    wa = cv2.warpPerspective(ga, H, (w, h), flags=cv2.INTER_LINEAR)
    ov = (cv2.warpPerspective(fa, H, (w, h), flags=cv2.INTER_NEAREST) > 0) & (fb > 0)
    frac = float(ov.sum() / max(fb.sum(), 1))
    if frac < 0.25:
        return dict(overlap=frac, ok=False, ssim_box=None, ssim_in=None, ssim_ins=None)
    x, y, bw, bh = cv2.boundingRect(ov.astype(np.uint8))
    sl = (slice(y, y + bh), slice(x, x + bw))
    o = ov[sl]
    s = ssim_map(wa[sl] * o, gb[sl] * o)
    inner = cv2.erode(o.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0  # 창이 겹침 밖을 보지 않는 픽셀
    # 겹침 안에 들어가는 사각형: 외접 사각형을 겹침의 무게중심 쪽으로 줄여 가며 전부 겹침 안일 때 멈춘다
    cy, cx = [float(v.mean()) for v in np.nonzero(ov)]
    s_ins = None
    for t in np.arange(1.0, 0.1, -0.02):
        x0, x1, y0, y1 = [int(round(v)) for v in (cx - t * (cx - x), cx + t * (x + bw - cx), cy - t * (cy - y), cy + t * (y + bh - cy))]
        if x1 - x0 > 16 and y1 - y0 > 16 and ov[y0:y1, x0:x1].all():
            s_ins = float(ssim_map(wa[y0:y1, x0:x1], gb[y0:y1, x0:x1]).mean()); break
    return dict(overlap=frac, ok=True, ssim_box=float(s.mean()), ssim_in=float(s[inner].mean()) if inner.any() else None, ssim_ins=s_ins)


# ---------- 평가 ----------
def evaluate(methods, pairs=None):
    pairs = pairs or load_pairs()
    res = {}
    for name, fn in methods.items():
        rows = []
        for p in pairs:
            A, B = read(p["video"], p["fa"]), read(p["video"], p["fb"])
            info = dict(video=p["video"], fa=p["fa"], fb=p["fb"], gap=p["gap"], id=p["id"], diag={})
            try:
                H = fn(A, B, info)
            except Exception as e:  # 방법이 죽으면 거부로 세고 이유를 남긴다
                H, info["diag"]["error"] = None, repr(e)[:200]
            r = dict(id=p["id"], video=p["video"], gap=p["gap"], width=A.shape[1], usable=p["pts"] is not None,
                     refused=H is None, H=None if H is None else np.asarray(H, float).tolist(), diag=info["diag"])
            if H is not None:
                s = nframe_ssim(A, B, H)
                r.update(overlap=s["overlap"], ssim_box=s["ssim_box"], ssim_in=s["ssim_in"], ssim_ins=s["ssim_ins"])
                if p["pts"] is not None:
                    r["err_px"] = point_error(H, p["pts"]); r["err_pct"] = 100 * r["err_px"] / A.shape[1]
            rows.append(r)
        res[name] = rows
        print(name, "done", flush=True)
    return res


def summarize(rows):
    """거부한 쌍은 오차 무한대로 센다(중앙값·3%·5% 모두 24쌍 기준)."""
    us = [r for r in rows if r["usable"]]
    e = np.array([r.get("err_pct", np.inf) for r in us])
    def sub(sel):
        x = e[[i for i, r in enumerate(us) if sel(r)]]
        return f"{np.median(x):.1f}|{int((x <= 3).sum())}|{int((x <= 5).sum())}/{len(x)}" if len(x) else "-"
    un = [r for r in rows if not r["usable"]]
    return dict(median=float(np.median(e)), le3=int((e <= 3).sum()), le5=int((e <= 5).sum()), n=len(e),
                refused_usable=int(sum(r["refused"] for r in us)), un_refused=int(sum(r["refused"] for r in un)), un_n=len(un),
                g5=sub(lambda r: r["gap"] == 5), g20=sub(lambda r: r["gap"] == 20),
                **{v[-3:]: sub(lambda r, v=v: r["video"] == v) for v in VIDEOS})


def table(res):
    L = ["| 방법 | 중앙 오차 % | ≤3% | ≤5% | 24쌍 중 거부 | 간격5 (중앙|≤3|≤5/n) | 간격20 | 014 | 018 | 023 | 불가 6쌍: 거부/출력 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, rows in res.items():
        s = summarize(rows)
        L.append(f"| {k} | {s['median']:.1f} | {s['le3']} | {s['le5']} | {s['refused_usable']} | {s['g5']} | {s['g20']} | {s['014']} | {s['018']} | {s['023']} | {s['un_refused']}/{s['un_n'] - s['un_refused']} |")
    return "\n".join(L)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import methods
    names = sys.argv[1:] or list(methods.METHODS)
    path = OUT + "/pairs_results.json"
    res = json.load(open(path)) if os.path.exists(path) else {}
    res.update(evaluate({n: methods.METHODS[n] for n in names}))
    json.dump(res, open(path, "w"), indent=1)
    print(table(res))
