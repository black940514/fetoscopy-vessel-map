# 한꺼번에 조정: 기준 화면(키프레임)들 가운데 서로 겹치는 쌍을 모두 맞춰, 자리(회전·이동)를 한 번에 다시 구한다.
# 설계는 작업 문서, 규칙은 작업 문서.
#   python global_adjust.py selfcheck          # 자리를 아는 가짜 기준 화면으로 계산 점검(영상·GPU 불필요)
#   python global_adjust.py check <쌍 id>      # 예전 쌍 하나: 조정을 끄면 v3.keychain과 같은지, 켜면 끝까지 도는지
# 두 값(겹침 문턱 min_overlap, 덜 믿기 시작하는 어긋남 delta)은 인자다. 고른 값은 아직 없다(예전 영상의 먼 쌍으로 고른다).
import sys, numpy as np, cv2
from scipy.optimize import least_squares

MIN_OVERLAP, DELTA = None, None   # 아직 고르지 않았다. score_pairs2.py dev의 표로 고른 뒤 여기 적고 커밋한다(규칙 문서 3절)


def pose(x):
    """(각도, x, y) → 3×3 회전·이동."""
    c, s = np.cos(x[0]), np.sin(x[0])
    return np.array([[c, -s, x[1]], [s, c, x[2]], [0, 0, 1.0]])


def params(P):
    return np.array([np.arctan2(P[1, 0], P[0, 0]), P[0, 2], P[1, 2]])


def ap(H, p):
    return p @ H[:2, :2].T + H[:2, 2]


def grid(fov, W):
    """시야 안의 표본점(combine.transfer_diff와 같은 격자)."""
    ys, xs = np.mgrid[0:W:W // 16, 0:W:W // 16]
    p = np.c_[xs.ravel(), ys.ravel()].astype(np.float64)
    return p[fov[ys.ravel(), xs.ravel()] > 0]


def overlap(R, fov):
    """한 화면의 시야를 R로 옮겼을 때 다른 화면의 시야와 겹친 넓이 ÷ 합친 넓이.
    두 시야를 모두 담는 캔버스에서 잰다(화면 밖으로 나간 넓이도 합집합에 들어간다)."""
    h, w = fov.shape
    c = np.array([[0, 0], [w, 0], [0, h], [w, h]], np.float64)
    q = np.r_[c, ap(R, c)]; (x0, y0), (x1, y1) = np.floor(q.min(0)), np.ceil(q.max(0))
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]]); size = (int(x1 - x0), int(y1 - y0))
    m = cv2.warpAffine(fov, (T @ R)[:2], size, flags=cv2.INTER_NEAREST)
    f = cv2.warpAffine(fov, T[:2], size, flags=cv2.INTER_NEAREST)
    return float((m & f).sum() / max((m | f).sum(), 1))


def solve(n, edges, init, delta, p, W, loss="huber"):
    """자리 n개(0번 고정)를 다시 구한다. edges = [(i, j, 잰 변환 i→j)], init = 처음 자리(첫 화면 → 각 화면).
    잔차는 표본점마다 어긋난 거리(화면 폭 대비 %)다. Huber 문턱 delta는 x·y 성분이 아니라 이 거리에 걸린다.
    쌍이 모자라거나 수렴하지 않으면 init을 그대로 돌려준다. 반환 (자리 목록, 상태)."""
    if n < 2 or len(edges) < n - 1: return init, "쌍 부족으로 물러남"
    def res(x):
        P = [np.eye(3)] + [pose(x[3 * i:3 * i + 3]) for i in range(n - 1)]
        return np.concatenate([np.linalg.norm(ap(M, p) - ap(P[j] @ np.linalg.inv(P[i]), p), axis=1) * 100 / W for i, j, M in edges])
    r = least_squares(res, np.concatenate([params(P) for P in init[1:]]), loss=loss, f_scale=delta)
    if not r.success: return init, "수렴 실패로 물러남"
    return [np.eye(3)] + [pose(r.x[3 * i:3 * i + 3]) for i in range(n - 1)], "조정함"


def keyframes(v, a, b, tag, fov0, W):
    """v3.keychain(rigid=True)과 같은 규칙으로 a에서 b까지 가되 기준 화면을 모두 돌려준다.
    반환 (기준 화면 번호, 자리, 이웃 기준 화면 사이의 변환 [(i, i+1, H)], 마지막 기준 화면 → b 변환) 또는 None."""
    import chain as K, combine as C, mosaic as MO, v3
    keys, poses, seq, k, ok = [a], [np.eye(3)], [], a, a
    for t in range(a + 1, b + 1):
        if t - ok > MO.MAX_GAP: return None
        H = K.accept(K.reg(v, k, t, tag), "v1")
        if H is None: continue
        ok = t; far = C.transfer_diff(H, np.eye(3), fov0, W) > v3.KEY
        H = MO.rigid_of(H, W)
        if t == b: return keys, poses, seq, H
        if far: seq.append((len(keys) - 1, len(keys), H)); keys.append(t); poses.append(H @ poses[-1]); k = t
    return None


def pair_transform(v, a, b, tag, fov0, W, min_overlap=None, delta=None):
    """a → b 변환과 기록. min_overlap이 None이면 조정하지 않는다(기준 화면에 맞추기와 같다).
    상태(규칙 문서 3절): 거부 | 조정 끔 | 기준 화면 2개 이하라 추가 간선 없음 | 겹치는 추가 간선 없음 | 조정함 | 수렴 실패로 물러남 | 쌍 부족으로 물러남.
    조정함이 아닌 상태는 모두 "기준 화면에 맞추기"와 같은 답을 낸다(거부는 답 없음)."""
    import chain as K, mosaic as MO
    kf = keyframes(v, a, b, tag, fov0, W)
    if kf is None: return None, dict(status="거부")
    keys, poses, seq, Hb = kf
    if min_overlap is None: return Hb @ poses[-1], dict(status="조정 끔", keys=len(keys), tried=0, extra=0)
    extra, tried = [], 0
    for i in range(len(keys)):
        for j in range(i + 2, len(keys)):      # 이웃이 아닌 쌍만 새로 잰다
            if overlap(poses[j] @ np.linalg.inv(poses[i]), fov0) < min_overlap: continue
            tried += 1
            H = K.accept(K.reg(v, keys[i], keys[j], tag), "v1")
            if H is not None: extra.append((i, j, MO.rigid_of(H, W)))
    if extra: new, status = solve(len(keys), seq + extra, poses, delta, grid(fov0, W), W)
    else: new, status = poses, ("기준 화면 2개 이하라 추가 간선 없음" if len(keys) <= 2 else "겹치는 추가 간선 없음")
    return Hb @ new[-1], dict(status=status, keys=len(keys), tried=tried, extra=len(extra))


def selfcheck():
    rng = np.random.default_rng(0); W, n = 448, 10
    fov = np.zeros((W, W), np.uint8); cv2.circle(fov, (W // 2, W // 2), W // 2 - 8, 1, -1); p = grid(fov, W)
    true = [pose([0.05 * i, 0.25 * W * (np.cos(2 * np.pi * i / n) - 1), 0.25 * W * np.sin(2 * np.pi * i / n)]) for i in range(n)]   # 한 바퀴 돌아 제자리 근처로
    rel = lambda i, j: true[j] @ np.linalg.inv(true[i])
    noisy = lambda M, deg, pct: pose(params(M) + rng.normal(0, [np.deg2rad(deg), pct * W / 100, pct * W / 100]))
    seq = [(i, i + 1, noisy(rel(i, i + 1), 0.5, 1.0)) for i in range(n - 1)]
    init = [np.eye(3)]
    for _, _, M in seq: init.append(M @ init[-1])
    extra = [(i, j, noisy(rel(i, j), 0.2, 0.5)) for i in range(n) for j in range(i + 2, n)]
    bad = next(k for k, e in enumerate(extra) if e[:2] == (2, 7)); wrong = extra[bad][2].copy(); wrong[0, 2] += 0.30 * W; extra[bad] = (2, 7, wrong)   # 틀린 쌍 하나
    err = lambda Ps: float(np.mean([np.linalg.norm(ap(a, p) - ap(t, p), axis=1).mean() for a, t in zip(Ps, true)]) * 100 / W)
    hub, s1 = solve(n, seq + extra, init, 3.0, p, W)
    lin, _ = solve(n, seq + extra, init, 3.0, p, W, loss="linear")
    e0, e1, e2 = err(init), err(hub), err(lin)
    print(f"자리 오차(화면 폭 %): 조정 전 {e0:.2f}, 조정 후 {e1:.2f}, 덜 믿기 없이 {e2:.2f} | 상태 {s1}")
    assert s1 == "조정함" and e1 < 1.0 and e1 < e0 and e1 < e2
    assert solve(n, seq[:3], init, 3.0, p, W) == (init, "쌍 부족으로 물러남")
    assert abs(overlap(np.eye(3), fov) - 1) < 1e-9 and overlap(pose([0, 2 * W, 0]), fov) == 0
    r, d = W / 2 - 8, W / 2   # 반지름 r 원을 d만큼 옮긴 겹침의 해석값과 비교(옮긴 시야가 화면 밖으로 반쯤 나간다)
    lens = 2 * r * r * np.arccos(d / (2 * r)) - d / 2 * np.sqrt(4 * r * r - d * d)
    iou, got = lens / (2 * np.pi * r * r - lens), overlap(pose([0, d, 0]), fov)
    print(f"겹침 점검: 해석값 {iou:.4f}, 계산 {got:.4f}")
    assert abs(got - iou) < 0.01
    print("selfcheck 통과")


def check(pid):
    import eval_pairs as E, chain as K, v3
    v3.setup("off")
    q = next(x for x in E.load_pairs() if x["id"] == pid); v = q["video"]; fs = K.frames(v); a, b = fs.index(q["fa"]), fs.index(q["fb"])
    A = E.read(v, q["fa"]); W = A.shape[1]; fov0 = E.fov_mask(A)
    H0 = v3.keychain(v, a, b, True, "ga", fov0, W)[0]
    H1, i1 = pair_transform(v, a, b, "ga", fov0, W)
    assert (H0 is None and H1 is None) or np.allclose(H0, H1), "조정을 껐을 때 keychain과 다르다"
    H2, i2 = pair_transform(v, a, b, "ga", fov0, W, min_overlap=0.3, delta=3.0)
    assert H2 is None or np.isfinite(H2).all()
    print(pid, "조정 끔 = keychain:", True, "| 조정 켬:", i2)


if __name__ == "__main__":
    selfcheck() if sys.argv[1] == "selfcheck" else check(sys.argv[2])
