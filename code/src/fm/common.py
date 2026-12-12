# FM 비교 공통: 검증 사진 읽기, 프롬프트 만들기(조각 방식과 1차 규칙 v0), 예시 사진 고르기.
# 상수는 작업 문서에 미리 적은 것 그대로다.
import sys, numpy as np, cv2
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize
sys.path.insert(0, "/path/to/fetreg/src")
from data import load_pairs, VAL_VIDEOS  # noqa: E402

ROOT = "/path/to/fetreg"
OUT = ROOT + "/fm_out"
AREA_MIN = 0.001      # 덩어리 최소 넓이(S² 비율)
SEG_LEN = 0.12        # 조각 길이 L(화면 폭 비율). 씨앗 덮는 반지름 = L/2
PAD = 0.01            # 상자 넓힘(화면 폭 비율)
N_POS, N_NEG = 3, 2
NEG_MIN = 5           # 음성 점이 혈관에서 떨어져야 하는 최소 거리(픽셀), max(5, PAD·S)


def limit_gpu(gb=8.0):
    import torch
    torch.cuda.set_per_process_memory_fraction(gb / (torch.cuda.get_device_properties(0).total_memory / 2**30))


def items():
    return load_pairs(VAL_VIDEOS)


def example_ids(its):
    """영상마다 파일 이름 순 n//3, 2n//3번째(0부터). its는 영상별로 파일 이름 순."""
    out = []
    for v in VAL_VIDEOS:
        idx = [i for i, it in enumerate(its) if it[0] == v]
        out += [idx[len(idx) // 3], idx[2 * len(idx) // 3]]
    return out


def fps(pts, first, k):
    """서로 가장 먼 점 고르기. pts (N,2), first: 시작 점 번호."""
    sel = [first]; d = np.linalg.norm(pts - pts[first], axis=1)
    while len(sel) < min(k, len(pts)):
        i = int(d.argmax()); sel.append(i); d = np.minimum(d, np.linalg.norm(pts - pts[i], axis=1))
    return pts[sel]


def clean(mask):
    h, w = mask.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool); keep[1:] = st[1:, cv2.CC_STAT_AREA] >= AREA_MIN * h * w
    return keep[lab]


def pieces(mask):
    """조각 방식 프롬프트. 돌려주는 것: [(box[4], pos(n,2), neg(m,2)), ...] 좌표는 원래 사진 픽셀(x, y)."""
    h, w = mask.shape; S = w
    mf = clean(mask)
    if not mf.any():
        return []
    sk = skeletonize(mf)
    ys, xs = np.nonzero(sk)
    P = np.stack([xs, ys], 1).astype(np.float32)
    dt_in = cv2.distanceTransform(mf.astype(np.uint8), cv2.DIST_L2, 5)
    r = SEG_LEN * S / 2
    first = int(dt_in[ys, xs].argmax())
    seeds = [first]; d = np.linalg.norm(P - P[first], axis=1); assign = np.zeros(len(P), int)
    while d.max() > r:
        i = int(d.argmax()); seeds.append(i)
        di = np.linalg.norm(P - P[i], axis=1); upd = di < d
        assign[upd] = len(seeds) - 1; d = np.minimum(d, di)
    skidx = -np.ones((h, w), int); skidx[ys, xs] = np.arange(len(P))
    _, (iy, ix) = distance_transform_edt(~sk, return_indices=True)
    vy, vx = np.nonzero(mf)
    vpiece = assign[skidx[iy[vy, vx], ix[vy, vx]]]
    pad = int(round(PAD * S)); negd = max(NEG_MIN, pad)
    dt_out = cv2.distanceTransform((~mf).astype(np.uint8), cv2.DIST_L2, 5)
    out = []
    for k, s in enumerate(seeds):
        sel = vpiece == k
        if not sel.any():
            continue
        x0, x1 = max(vx[sel].min() - pad, 0), min(vx[sel].max() + pad, w - 1)
        y0, y1 = max(vy[sel].min() - pad, 0), min(vy[sel].max() + pad, h - 1)
        sk_k = np.nonzero(assign == k)[0]
        pos = fps(P[sk_k], int(np.nonzero(sk_k == s)[0][0]), N_POS)
        sub = dt_out[y0:y1 + 1, x0:x1 + 1]
        by, bx = np.nonzero(sub > negd)
        if len(by):
            bg = np.stack([bx + x0, by + y0], 1).astype(np.float32)
            neg = fps(bg, int(sub[by, bx].argmax()), N_NEG)
        else:
            neg = np.zeros((0, 2), np.float32)
        out.append((np.array([x0, y0, x1, y1], np.float32), pos.astype(np.float32), neg.astype(np.float32)))
    return out


def pieces_v0(mask):
    """1차(작업 문서) 규칙 그대로: 덩어리 최대 8개, 외접 상자 + 양성 5 + 음성 3."""
    h, w = mask.shape; m = mask.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    ks = [k for k in np.argsort(-st[1:, cv2.CC_STAT_AREA]) + 1 if st[k, cv2.CC_STAT_AREA] >= 0.001 * h * w][:8]
    far = cv2.distanceTransform(1 - m, cv2.DIST_L2, 3) > 5
    out = []
    for k in ks:
        x, y, bw, bh = st[k, :4]; c = (lab == k)
        dt = cv2.distanceTransform(c.astype(np.uint8), cv2.DIST_L2, 3)
        pos = np.argwhere(c)[:, ::-1].astype(np.float32)
        pos = fps(pos, int(dt[c].argmax()), 5)
        bg = np.argwhere(far[y:y + bh, x:x + bw])[:, ::-1].astype(np.float32) + [x, y]
        neg = fps(bg, len(bg) // 2, 3) if len(bg) else np.zeros((0, 2), np.float32)
        out.append((np.array([x, y, x + bw, y + bh], np.float32), pos.astype(np.float32), neg.astype(np.float32)))
    return out
