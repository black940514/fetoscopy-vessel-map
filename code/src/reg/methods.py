# 정합 방법들. 모두 (A_bgr, B_bgr, info) → 3×3 변환(A 좌표 → B 좌표) 또는 None("맞출 수 없음"). 학습 없음.
# info["diag"]에 판정에 쓴 숫자를 남긴다. 기준값은 처음 정한 값이며 바꾼 이력은 작업 문서에 적는다.
import os, glob, numpy as np, cv2
from scipy.optimize import minimize
import eval_pairs as E

_cache = {}
MEAN_DIR = None   # 클립 평균을 저장할 폴더. None이면 reg_out(1차와 같음). 2차 채점은 실행별 폴더를 준다


def clip_mean(video):
    """클립 전체 프레임의 회색조 시간 평균(카메라에 붙은 무늬). 그 클립 자신에서만 낸다."""
    if video not in _cache:
        path = f"{MEAN_DIR or E.OUT}/clip_mean_{video}.npy"
        if not os.path.exists(path):
            fs = sorted(glob.glob(E.CLIP.format(v=video) + "/*.png"))
            acc = sum(cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY).astype(np.float64) for f in fs) / len(fs)
            np.save(path, acc.astype(np.float32))
        _cache[video] = np.load(path)
    return _cache[video]


def bad_mask(bgr):
    """조준광(붉은 빛)과 반사."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    b, gr, r = [cv2.GaussianBlur(c, (0, 0), 5).astype(int) for c in cv2.split(bgr)]
    bad = (((r - gr) > 45) & (r > 120)) | (cv2.GaussianBlur(g, (0, 0), 2) > 235)
    return cv2.dilate(bad.astype(np.uint8), np.ones((9, 9), np.uint8))


GLOW_TAU = 0.25   # 3차: 붉은 빛 영역 기준. 후보 5개 중 사용자 20구간과 일치가 가장 많은 값(19/20)으로 골랐다(작업 문서)


def glow_frac_map(bgr):
    """3차: 흐리게 퍼진 붉은 빛. 붉음 log((R+16)/(G+16))의 저주파(σ=폭의 4%)에서 그 프레임 시야 안 25번째 백분위수를 뺀 값."""
    m = E.fov_mask(bgr).astype(np.float32)
    q = np.log((bgr[..., 2].astype(np.float32) + 16) / (bgr[..., 1].astype(np.float32) + 16))
    sg = 0.04 * bgr.shape[1]
    ql = cv2.GaussianBlur(q * m, (0, 0), sg) / np.maximum(cv2.GaussianBlur(m, (0, 0), sg), 1e-3)
    return (ql - np.percentile(ql[m > 0], 25)) * m, m


def glow_mask(bgr, tau=None):
    d, m = glow_frac_map(bgr)
    return ((d > (GLOW_TAU if tau is None else tau)) & (m > 0)).astype(np.uint8)


def keep(bgr, info):
    """info["glow"]가 켜져 있으면 붉은 빛 영역(9×9로 넓힘)을 0으로 하는 마스크, 아니면 전부 1."""
    if not info.get("glow"): return np.ones(bgr.shape[:2], np.uint8)
    return 1 - cv2.dilate(glow_mask(bgr), np.ones((9, 9), np.uint8))


def flatten(bgr, video):
    """클립 평균으로 나눈 회색조(시야 안 중앙값이 1)."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    f = g / (cv2.GaussianBlur(clip_mean(video), (0, 0), 2) + 4.0)
    m = E.fov_mask(bgr)
    return f / max(float(np.median(f[m > 0])), 1e-3)


def sim_mat(deg, s, c):
    t = np.deg2rad(deg)
    R = s * np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    G = np.eye(3); G[:2, :2] = R; G[:2, 2] = c - R @ c
    return G


def to_full(Hw, s):
    """작업 크기(원본×s)의 변환을 원본 픽셀 변환으로."""
    S = np.diag([s, s, 1.0])
    return np.linalg.inv(S) @ Hw @ S


def xcorr(a, b, n):
    return np.fft.irfft2(np.conj(np.fft.rfft2(a, (n, n))) * np.fft.rfft2(b, (n, n)), (n, n))


def score_maps(a, ma, b, mb, min_ov, min_e=0.0):
    """모든 이동 d에 대한 겹침 안 정규화 상관. 반환 (score[n,n], n). score[dy,dx]: A의 x가 B의 x+d로 간다."""
    n = 2 * a.shape[0]
    num = xcorr(a * ma, b * mb, n)
    ea, eb, ov = xcorr(a * a * ma, mb, n), xcorr(ma, b * b * mb, n), xcorr(ma, mb, n)
    sc = num / np.sqrt(np.maximum(ea * eb, 1e-9))
    sc[ov < min_ov * min(ma.sum(), mb.sum())] = -1
    if min_e:  # 겹침 안에 각 지도 에너지의 min_e 이상이 들어와야 한다(분모가 0에 가까워 점수가 터지는 것을 막는다)
        sc[(ea < min_e * (a * a * ma).sum()) | (eb < min_e * (b * b * mb).sum())] = -1
    return sc


def global_search(a, ma, b, mb, rots, scales, min_ov=0.3, near=None, win=None, min_e=0.0):
    """회전·크기 격자 × 전체 이동(FFT). near=(dx,dy), win이 있으면 그 주변 이동만 본다.
    반환 dict(score, deg, s, d, H(작업 크기 3×3), second=봉우리에서 0.15×폭 넘게 떨어진 곳의 최고 점수)."""
    S = a.shape[0]; n = 2 * S; c = np.array([(S - 1) / 2, (S - 1) / 2])
    yy, xx = np.meshgrid(np.fft.fftfreq(n, 1 / n), np.fft.fftfreq(n, 1 / n), indexing="ij")  # 부호 있는 이동
    best, maps = None, []
    for deg in rots:
        for s in scales:
            G = sim_mat(deg, s, c)
            aw = cv2.warpAffine(a, G[:2], (S, S), flags=cv2.INTER_LINEAR)
            mw = cv2.warpAffine(ma, G[:2], (S, S), flags=cv2.INTER_LINEAR)
            sc = score_maps(aw, mw, b, mb, min_ov, min_e)
            if near is not None:
                sc[(np.abs(xx - near[0]) > win) | (np.abs(yy - near[1]) > win)] = -1
            i = np.unravel_index(np.argmax(sc), sc.shape)
            maps.append(sc)
            if best is None or sc[i] > best["score"]:
                d = np.array([xx[i], yy[i]])
                T = np.eye(3); T[:2, 2] = d
                best = dict(score=float(sc[i]), deg=float(deg), s=float(s), d=d, H=T @ G)
    far = (np.hypot(xx - best["d"][0], yy - best["d"][1]) > 0.15 * S)
    best["second"] = float(max(m[far].max() for m in maps))
    return best


def coarse_to_fine(fa, ma, fb, mb, S1=128, S2=256, min_ov=0.3, min_e=0.0):
    """S1에서 넓게(회전 ±30° 5° 간격, 크기 0.8~1.25, 전체 이동) 찾고 S2에서 좁게 다시 찾는다. 변환은 S2 크기 기준."""
    r = lambda z, S, it=cv2.INTER_AREA: cv2.resize(z, (S, S), interpolation=it)
    g = global_search(r(fa, S1), r(ma, S1), r(fb, S1), r(mb, S1), np.arange(-30, 31, 5), [0.8, 0.9, 1.0, 1.1, 1.25], min_ov, min_e=min_e)
    k = S2 / S1
    # S1 격자의 이동 d는 "중심 기준 회전·크기 뒤의 이동"이라 그대로 k배 하면 된다.
    f = global_search(r(fa, S2), r(ma, S2), r(fb, S2), r(mb, S2), g["deg"] + np.arange(-4, 5, 1.0), g["s"] * np.array([0.94, 0.97, 1.0, 1.03, 1.06]),
                      min_ov, near=g["d"] * k, win=0.06 * S2, min_e=min_e)
    f["coarse_score"], f["second"] = g["score"], g["second"]
    return f


# ---------- a. 정지, 바닥값 ----------
def identity(A, B, info):
    return np.eye(3)


def human_sim(A, B, info):
    """사람 점에 직접 맞춘 닮음 변환(바닥값, 방법이 아님)."""
    p = {q["id"]: q for q in _pairs()}[info["id"]]["pts"]
    return None if p is None else E.fit_similarity(p[:, :2], p[:, 2:])


def _pairs():
    if "pairs" not in _cache: _cache["pairs"] = E.load_pairs()
    return _cache["pairs"]


# ---------- b. 밝기 정합 그대로 ----------
def phase_raw(A, B, info):
    a, b = [np.float32(cv2.GaussianBlur(cv2.cvtColor(z, cv2.COLOR_BGR2GRAY), (0, 0), 2)) for z in (A, B)]
    (dx, dy), resp = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F))
    info["diag"]["resp"] = float(resp)
    H = np.eye(3); H[:2, 2] = dx, dy
    return H


def _ecc(a, b, mask, S=256):
    s = S / a.shape[1]
    a, b = [cv2.GaussianBlur(cv2.resize(np.float32(z), (S, S)), (0, 0), 2) for z in (a, b)]
    m = cv2.resize(mask, (S, S), interpolation=cv2.INTER_NEAREST)
    try:  # template=a, input=b, W: a 좌표 → b 좌표
        _, W = cv2.findTransformECC(a, b, np.eye(2, 3, dtype=np.float32), cv2.MOTION_EUCLIDEAN,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6), m * 255, 5)
    except cv2.error:
        return None
    return to_full(np.vstack([W, [0, 0, 1]]).astype(np.float64), s)


def ecc_raw(A, B, info):
    return _ecc(cv2.cvtColor(A, cv2.COLOR_BGR2GRAY), cv2.cvtColor(B, cv2.COLOR_BGR2GRAY), E.fov_mask(A, 7))


# ---------- c. 밝기 정합 + 무늬 제거 + 넓은 탐색 ----------
def _band(f, m, S):
    """마스크를 고려한 대역 통과(가우시안 차, σ=1.5·6 @S)."""
    f, m = cv2.resize(f, (S, S), interpolation=cv2.INTER_AREA), cv2.resize(m, (S, S), interpolation=cv2.INTER_NEAREST).astype(np.float32)
    nb = lambda sg: cv2.GaussianBlur(f * m, (0, 0), sg) / np.maximum(cv2.GaussianBlur(m, (0, 0), sg), 1e-3)
    return (nb(1.5) - nb(6.0)) * m, m


def _intensity_inputs(A, B, video, flat, info={}):
    out = []
    for z in (A, B):
        m = E.fov_mask(z, max(3, z.shape[1] // 50)) * (1 - bad_mask(z)) * keep(z, info)
        f = flatten(z, video) if flat else cv2.cvtColor(z, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        out += [f, m]
    return out


def _ncc_search(A, B, info, flat):
    fa, ma, fb, mb = _intensity_inputs(A, B, info["video"], flat, info)
    S2 = 256
    (a, ma), (b, mb) = _band(fa, ma, S2), _band(fb, mb, S2)
    r = coarse_to_fine(a, ma, b, mb, S2=S2)
    info["diag"].update(score=r["score"], coarse=r["coarse_score"], second=r["second"], deg=r["deg"], s=r["s"])
    return to_full(r["H"], S2 / A.shape[1])


def ncc_wide(A, B, info):          # 무늬 제거 없이 넓은 탐색(대조용)
    return _ncc_search(A, B, info, flat=False)


def ncc_wide_flat(A, B, info):     # 클립 평균으로 나눈 뒤 넓은 탐색
    return _ncc_search(A, B, info, flat=True)


def ecc_flat(A, B, info):          # 클립 평균으로 나눈 뒤 ECC(넓은 탐색 없음)
    return _ecc(flatten(A, info["video"]) * 128, flatten(B, info["video"]) * 128, E.fov_mask(A, 7) * (1 - bad_mask(A)))


# ---------- d. LoFTR ----------
def _loftr():
    if "loftr" not in _cache:
        import torch, kornia.feature as KF
        torch.cuda.set_per_process_memory_fraction(3.0 / (torch.cuda.get_device_properties(0).total_memory / 2**30))
        _cache["loftr"] = KF.LoFTR(pretrained="outdoor").cuda().eval()
    return _cache["loftr"]


def _loftr_matches(ga, gb, S=480):
    """ga, gb: 0~1 회색조. 반환: 원본 픽셀의 대응점 (N,2),(N,2), 신뢰도."""
    import torch
    t = lambda z: torch.from_numpy(cv2.resize(np.float32(z), (S, S), interpolation=cv2.INTER_AREA))[None, None].cuda()
    with torch.no_grad():
        o = _loftr()({"image0": t(ga), "image1": t(gb)})
    k = ga.shape[1] / S
    return o["keypoints0"].cpu().numpy() * k, o["keypoints1"].cpu().numpy() * k, o["confidence"].cpu().numpy()


def _ransac(pa, pb, info, kind, thr, min_inl):
    info["diag"]["matches"] = int(len(pa))
    if len(pa) < 4:
        return None
    if kind == "homography":
        H, inl = cv2.findHomography(pa, pb, cv2.RANSAC, thr)
    else:
        M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=thr, maxIters=5000)
        H = None if M is None else np.vstack([M, [0, 0, 1]])
    n = 0 if inl is None else int(inl.sum())
    info["diag"]["inliers"] = n
    if H is not None and n:
        d = np.linalg.norm(pa - pb, axis=1)[inl.ravel() > 0]
        info["diag"]["inlier_static_frac"] = float((d < 0.01 * info["W"]).mean())  # 거의 안 움직인 대응의 비율
    return H if (H is not None and n >= min_inl) else None


def loftr_raw_h(A, B, info):       # 그대로 + RANSAC 호모그래피(맥에서 본 설정)
    info["W"] = A.shape[1]
    pa, pb, _ = _loftr_matches(cv2.cvtColor(A, cv2.COLOR_BGR2GRAY) / 255, cv2.cvtColor(B, cv2.COLOR_BGR2GRAY) / 255)
    return _ransac(pa, pb, info, "homography", 3.0 * A.shape[1] / 480, 10)


def loftr_raw(A, B, info):         # 그대로 + RANSAC 닮음
    info["W"] = A.shape[1]
    pa, pb, _ = _loftr_matches(cv2.cvtColor(A, cv2.COLOR_BGR2GRAY) / 255, cv2.cvtColor(B, cv2.COLOR_BGR2GRAY) / 255)
    return _ransac(pa, pb, info, "similarity", 3.0 * A.shape[1] / 480, 10)


def _inside(m, p):
    q = np.round(p).astype(int)
    ok = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < m.shape[1]) & (q[:, 1] < m.shape[0])
    ok[ok] = m[q[ok, 1], q[ok, 0]] > 0
    return ok


def loftr_flat_mask(A, B, info):   # 클립 평균으로 나누고 시야 밖을 중간 밝기로 채운 입력 + 테두리·조준광 근처 대응 제거 + 닮음
    info["W"] = W = A.shape[1]
    ins, ms = [], []
    for z in (A, B):
        m = E.fov_mask(z)
        f = np.clip(flatten(z, info["video"]) * 0.5, 0, 1)
        f[m == 0] = 0.5
        ins.append(f); ms.append(E.fov_mask(z, int(0.06 * W)) * (1 - bad_mask(z)) * keep(z, info))
    pa, pb, _ = _loftr_matches(*ins)
    info["diag"]["matches_before_mask"] = int(len(pa))
    ok = _inside(ms[0], pa) & _inside(ms[1], pb)
    return _ransac(pa[ok], pb[ok], info, "similarity", 3.0 * W / 480, 10)


def loftr_mask_only(A, B, info):   # 원본 입력 + 테두리·조준광 근처 대응 제거만
    info["W"] = W = A.shape[1]
    ms = [E.fov_mask(z, int(0.06 * W)) * (1 - bad_mask(z)) for z in (A, B)]
    pa, pb, _ = _loftr_matches(cv2.cvtColor(A, cv2.COLOR_BGR2GRAY) / 255, cv2.cvtColor(B, cv2.COLOR_BGR2GRAY) / 255)
    ok = _inside(ms[0], pa) & _inside(ms[1], pb)
    return _ransac(pa[ok], pb[ok], info, "similarity", 3.0 * W / 480, 10)


# ---------- f. DISK + LightGlue (kornia) ----------
def _disk_lg_matches(ia, ib, S=480):
    """ia, ib: 0~1, (H,W) 회색조 또는 (H,W,3) RGB. 반환: 원본 픽셀 대응점."""
    import torch, kornia.feature as KF
    if "disk" not in _cache:
        torch.cuda.set_per_process_memory_fraction(3.0 / (torch.cuda.get_device_properties(0).total_memory / 2**30))
        _cache["disk"] = (KF.DISK.from_pretrained("depth").cuda().eval(), KF.LightGlueMatcher("disk").cuda().eval())
    disk, lg = _cache["disk"]
    def t(z):
        z = cv2.resize(np.float32(z), (S, S), interpolation=cv2.INTER_AREA)
        z = np.repeat(z[..., None], 3, 2) if z.ndim == 2 else z
        return torch.from_numpy(z).permute(2, 0, 1)[None].cuda()
    with torch.no_grad():
        fa, fb = disk(torch.cat([t(ia), t(ib)]), 2048, pad_if_not_divisible=True)
        laf = lambda k: KF.laf_from_center_scale_ori(k[None], torch.ones(1, len(k), 1, 1, device=k.device))
        _, idx = lg(fa.descriptors, fb.descriptors, laf(fa.keypoints), laf(fb.keypoints), hw1=torch.tensor([S, S]), hw2=torch.tensor([S, S]))
    k = ia.shape[1] / S
    return fa.keypoints[idx[:, 0]].cpu().numpy() * k, fb.keypoints[idx[:, 1]].cpu().numpy() * k


def disk_lg_raw(A, B, info):       # 그대로 + RANSAC 닮음
    info["W"] = A.shape[1]
    pa, pb = _disk_lg_matches(A[..., ::-1] / 255.0, B[..., ::-1] / 255.0)
    return _ransac(pa, pb, info, "similarity", 3.0 * A.shape[1] / 480, 10)


def disk_lg_flat_mask(A, B, info):  # loftr_flat_mask와 같은 입력·마스크
    info["W"] = W = A.shape[1]
    ins, ms = [], []
    for z in (A, B):
        m = E.fov_mask(z)
        f = np.clip(flatten(z, info["video"]) * 0.5, 0, 1)
        f[m == 0] = 0.5
        ins.append(f); ms.append(E.fov_mask(z, int(0.06 * W)) * (1 - bad_mask(z)))
    pa, pb = _disk_lg_matches(*ins)
    info["diag"]["matches_before_mask"] = int(len(pa))
    ok = _inside(ms[0], pa) & _inside(ms[1], pb)
    return _ransac(pa[ok], pb[ok], info, "similarity", 3.0 * W / 480, 10)


# ---------- e. 혈관 지도 정합 ----------
VESSEL = dict(min_frac=0.02, min_score=0.4, max_second_ratio=0.9)  # 처음 정한 "맞출 수 없음" 기준


def _prob(video, f, model):
    p = cv2.imread(E.PRED.format(m=model, v=video, f=f), cv2.IMREAD_GRAYSCALE)
    if p is None: raise FileNotFoundError(E.PRED.format(m=model, v=video, f=f))   # 지도가 없으면 거부가 아니라 오류
    return p.astype(np.float32) / 255


def _chamfer_polish(pa, pb, ma, mb, H0, S, tau=10.0):
    """양방향 절단 chamfer를 Nelder-Mead로 다듬는다(회전, log 크기, 이동). 입력은 S 크기의 혈관 확률·시야."""
    va, vb = (pa > 0.5).astype(np.uint8), (pb > 0.5).astype(np.uint8)
    if va.sum() < 30 or vb.sum() < 30:
        return H0, None
    dt = lambda v: np.minimum(cv2.distanceTransform(1 - v, cv2.DIST_L2, 3), tau)
    da, db = dt(va), dt(vb)
    rng = np.random.default_rng(0)
    pts = lambda v: (lambda p: p[rng.choice(len(p), min(len(p), 1500), replace=False)])(np.argwhere(v > 0)[:, ::-1].astype(np.float64))
    xa, xb = pts(va), pts(vb)
    c = np.array([(S - 1) / 2, (S - 1) / 2])

    def one(x, H, d, m):
        q = E.apply(H, x); ok = _inside(m, q)
        if ok.mean() < 0.3: return tau
        qi = np.round(q[ok]).astype(int)
        return float(d[qi[:, 1], qi[:, 0]].mean())

    def cost(p):
        D = sim_mat(p[0], np.exp(p[1]), c); D[:2, 2] += p[2:4]
        H = D @ H0
        return one(xa, H, db, mb) + one(xb, np.linalg.inv(H), da, ma)

    r = minimize(cost, np.zeros(4), method="Nelder-Mead",
                 options=dict(initial_simplex=np.vstack([np.zeros(4), np.diag([2.0, 0.03, 3.0, 3.0])]), xatol=0.05, fatol=1e-3, maxiter=400))
    D = sim_mat(r.x[0], np.exp(r.x[1]), c); D[:2, 2] += r.x[2:4]
    return D @ H0, dict(chamfer0=cost(np.zeros(4)), chamfer=float(r.fun))


def _vessel(A, B, info, model, polish, reject=True):
    S2 = 256
    pa, pb = _prob(info["video"], info["fa"], model), _prob(info["video"], info["fb"], model)
    ma, mb = E.fov_mask(A).astype(np.float32), E.fov_mask(B).astype(np.float32)
    na, nb = ma.sum(), mb.sum()                                    # 혈관 비율의 분모는 시야 넓이 그대로
    ma, mb = ma * keep(A, info), mb * keep(B, info)                # 3차: 붉은 빛 영역을 뺀다(꺼져 있으면 그대로)
    fr = [float(((p > 0.5) & (m > 0)).sum() / max(n, 1)) for p, m, n in ((pa, ma, na), (pb, mb, nb))]
    info["diag"].update(frac_a=fr[0], frac_b=fr[1])
    if reject and min(fr) < VESSEL["min_frac"]:
        info["diag"]["why"] = "혈관 픽셀 부족"; return None
    r = coarse_to_fine(pa * ma, ma, pb * mb, mb, S2=S2, min_e=0.2)
    ratio = r["second"] / max(r["coarse_score"], 1e-6)
    info["diag"].update(score=r["score"], coarse=r["coarse_score"], second=r["second"], ratio=ratio, deg=r["deg"], s=r["s"])
    if reject and (r["score"] < VESSEL["min_score"] or ratio > VESSEL["max_second_ratio"]):
        info["diag"]["why"] = "봉우리가 낮거나 뚜렷하지 않음"; return None
    H = r["H"]
    if polish:
        rs = lambda z: cv2.resize(z, (S2, S2), interpolation=cv2.INTER_AREA)
        H, d = _chamfer_polish(rs(pa * ma), rs(pb * mb), rs(ma), rs(mb), H, S2)
        if d: info["diag"].update(d)
    return to_full(H, S2 / A.shape[1])


def vessel_corr(A, B, info):        return _vessel(A, B, info, "mean", polish=False)
def vessel_chamfer(A, B, info):     return _vessel(A, B, info, "mean", polish=True)
def vessel_chamfer_noreject(A, B, info): return _vessel(A, B, info, "mean", polish=True, reject=False)
def vessel_chamfer_unet(A, B, info):  return _vessel(A, B, info, "unet_r34_s0", polish=True)
def vessel_chamfer_dino(A, B, info):  return _vessel(A, B, info, "dinov2_b_s0", polish=True)


METHODS = {f.__name__: f for f in [identity, human_sim, phase_raw, ecc_raw, ncc_wide, ecc_flat, ncc_wide_flat,
                                   loftr_raw_h, loftr_raw, loftr_mask_only, loftr_flat_mask, disk_lg_raw, disk_lg_flat_mask,
                                   vessel_corr, vessel_chamfer, vessel_chamfer_noreject, vessel_chamfer_unet, vessel_chamfer_dino]}
