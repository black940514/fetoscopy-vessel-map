# 2차: 누적 변환으로 넓어지는 지도와 데모 영상. 미리 계산한 쌍 결과(chain.py 캐시)를 쓴다. 실시간이 아니다.
#   python mosaic.py <영상> <정책 v1|strict>  → reg_out/mosaic/<영상>_<정책>_seg<k>_{color,flat,vessel}.jpg, reg_out/demo/<영상>_<정책>.mp4, reg_out/mosaic/<영상>_<정책>.json
import sys, os, json, time, subprocess, numpy as np, cv2
import eval_pairs as E, methods as M, chain as K, combine as C

TAG = "mos"   # 캐시 파일 꼬리표(3차: 여러 설정을 동시에 돌릴 때 v3.py가 바꾼다)
MAX_GAP, MAX_EXT, MIN_SEG, P = 20, 5.0, 10, 480   # 건너뛰기 한도(프레임), 캔버스 한도(폭의 배수), 지도를 만드는 최소 프레임 수, 패널 크기


def rigid_of(H, W):
    """3차: 닮음 변환의 크기를 1로 고정(회전각은 그대로, 화면 중심이 가는 곳이 같게)."""
    c = np.array([(W - 1) / 2, (W - 1) / 2]); a = np.arctan2(H[1, 0], H[0, 0])
    G = np.eye(3); G[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]; G[:2, 2] = H[:2, :2] @ c + H[:2, 2] - G[:2, :2] @ c
    return G


def place(v, policy, key=None, rigid=False):
    """프레임마다 (구간 번호, 구간 첫 프레임 좌표로 가는 변환) 또는 건너뛴 이유.
    3차: key(화면 폭 대비 %)를 주면 직전 키프레임에 맞추고 이동량이 key를 넘을 때만 놓는다. rigid면 놓을 때 크기를 1로 고정한다."""
    fs = K.frames(v); W = E.read(v, fs[0]).shape[1]; fov0 = E.fov_mask(E.read(v, fs[0]))
    seg, last, ok, T = 0, 0, 0, {0: np.eye(3)}   # last: 기준 프레임(마지막으로 놓은 프레임), ok: 마지막으로 맞춘 프레임(key가 없으면 last와 같다)
    info = [dict(seg=0, placed=True, why="구간 시작")]
    corners = np.array([[0, 0], [W, 0], [W, W], [0, W]], float)
    ext = lambda Ts: np.ptp(np.vstack([E.apply(t, corners) for t in Ts]), axis=0).max() / W
    for t in range(1, len(fs)):
        if t - ok > MAX_GAP:
            seg += 1; last = ok = t; T = {**T, t: np.eye(3)}; info.append(dict(seg=seg, placed=True, why="구간 시작(20프레임 넘게 못 맞춤)")); continue
        r = K.reg(v, last, t, TAG)
        H = K.accept(r, policy)
        if H is None:
            why = "혈관 적음" if r["frac"] < 0.02 else ("후보 없음" if not r["cand"] else "방법끼리 불일치")
            info.append(dict(seg=seg, placed=False, why=why, ref=last)); continue
        ok = t; hs = float(np.hypot(H[0, 0], H[1, 0]))
        if key is not None:
            d = C.transfer_diff(H, np.eye(3), fov0, W)
            if d <= key: info.append(dict(seg=seg, placed=False, tracked=True, why="키프레임 아님", ref=last, d=d)); continue
            if rigid: H = rigid_of(H, W)
        Tt = T[last] @ np.linalg.inv(H)
        sc = np.sqrt(abs(np.linalg.det(Tt[:2, :2])))
        cur = [T[i] for i in T if info[i]["seg"] == seg and info[i]["placed"]] + [Tt]
        if ext(cur) > MAX_EXT or not 0.4 < sc < 2.5:
            seg += 1; last = t; T[t] = np.eye(3); info.append(dict(seg=seg, placed=True, why="구간 시작(누적 변환이 한도를 넘음)")); continue
        T[t] = Tt; last = t; info.append(dict(seg=seg, placed=True, why="", ref=r["i"], rule=r["rule"], pick=r["pick"], hs=hs))
    return fs, W, T, info


def run(v, policy, key=None, rigid=False, name=None, sub=""):
    """3차: key, rigid는 place로 넘긴다. name은 파일 이름에 쓰는 설정 이름(기본은 정책 이름), sub는 산출 폴더 뒤에 붙는 말(예: _v3)."""
    fs, W, T, info = place(v, policy, key, rigid)
    name = name or policy
    out = E.OUT + "/mosaic" + sub; os.makedirs(out, exist_ok=True); os.makedirs(E.OUT + "/demo" + sub, exist_ok=True)
    segs, att = {}, {}
    for t, d in enumerate(info):
        if d["placed"]: segs.setdefault(d["seg"], []).append(t)
        if d["placed"] or d.get("tracked"): att[d["seg"]] = att.get(d["seg"], 0) + 1
    # 지도를 만드는 구간: 놓은 프레임 MIN_SEG장 이상. 키프레임 방식은 키프레임 3장 이상이거나 붙은 프레임 MIN_SEG장 이상
    mapped = {k: len(x) >= MIN_SEG or (key is not None and (len(x) >= 3 or att[k] >= MIN_SEG)) for k, x in segs.items()}
    corners = np.array([[0, 0], [W, 0], [W, W], [0, W]], float)
    mp4 = f"{E.OUT}/demo{sub}/{v}_{name}.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{3 * P}x{P + 24}", "-r", "15", "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", mp4], stdin=subprocess.PIPE)
    cur, acc, t_comp = None, None, []
    fit = lambda img: (lambda s: cv2.copyMakeBorder(cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))), interpolation=cv2.INTER_AREA),
                                                    0, P - max(1, int(img.shape[0] * s)), 0, P - max(1, int(img.shape[1] * s)), cv2.BORDER_CONSTANT))(P / max(img.shape[:2]))
    def maps():
        w = np.maximum(acc["w"], 1e-6)[..., None]
        col = (acc["col"] / w).astype(np.uint8); flat = (acc["flat"] / w[..., 0]).astype(np.uint8); ves = (acc["ves"] / w[..., 0] * 255).astype(np.uint8)
        return col, flat, ves
    def save(k):
        col, flat, ves = maps()
        for n, z in [("color", col), ("flat", flat), ("vessel", ves)]: cv2.imwrite(f"{out}/{v}_{name}_seg{k:02d}_{n}.jpg", z, [cv2.IMWRITE_JPEG_QUALITY, 90])
    right = np.zeros((P, P, 3), np.uint8); right2 = right.copy()
    for t, d in enumerate(info):
        t0 = time.time()
        A = E.read(v, fs[t]); pr = M._prob(v, fs[t], "mean")
        left = A.copy(); left[pr > 0.5] = (0.5 * left[pr > 0.5] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
        kp = M.keep(A, dict(glow=K.GLOW))            # 3차: 붉은 빛 영역(켜져 있을 때만). 왼쪽 패널에 테두리를 그리고 지도에 섞을 때 무게 0
        if K.GLOW: cv2.drawContours(left, cv2.findContours(1 - kp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 0, 255), max(1, W // 200))
        left = cv2.resize(left, (P, P), interpolation=cv2.INTER_AREA)
        k = d["seg"]
        if d["placed"] and mapped[k]:
            if cur != k:
                if cur is not None: save(cur)
                pts = np.vstack([E.apply(T[i], corners) for i in segs[k]]); lo = np.floor(pts.min(0)); hw = np.ceil(pts.max(0) - lo).astype(int)
                off = np.eye(3); off[:2, 2] = -lo
                acc = dict(w=np.zeros((hw[1], hw[0]), np.float32), col=np.zeros((hw[1], hw[0], 3), np.float32),
                           flat=np.zeros((hw[1], hw[0]), np.float32), ves=np.zeros((hw[1], hw[0]), np.float32)); cur = k
            Hc = off @ T[t]; sz = acc["w"].shape[::-1]
            fov = E.fov_mask(A)
            wt = np.minimum(cv2.distanceTransform(fov, cv2.DIST_L2, 3) / (0.15 * W), 1.0).astype(np.float32) * kp   # 시야 가장자리로 갈수록 0
            wp = lambda z: cv2.warpPerspective(z, Hc, sz, flags=cv2.INTER_LINEAR)
            ww = wp(wt)
            acc["w"] += ww; acc["col"] += wp(A.astype(np.float32) * wt[..., None])
            acc["flat"] += wp(np.clip(M.flatten(A, v) * 128, 0, 255) * wt); acc["ves"] += wp(pr * wt)
            col, flat, ves = maps()
            cv2.polylines(col, [np.int32(cv2.findContours((ww > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0])], True, (0, 255, 255), max(2, W // 200))
            right, right2 = fit(col), fit(cv2.cvtColor(ves, cv2.COLOR_GRAY2BGR))
            msg, colr = f"seg {k}  placed {sum(1 for i in segs[k] if i <= t)}/{len(segs[k])}", (255, 255, 255)
        elif d["placed"]:
            msg, colr = f"seg {k} too short (<{MIN_SEG} frames), not mapped", (0, 165, 255)
        elif d.get("tracked"):
            msg, colr = f"seg {k}  tracked to last keyframe, moved {d['d']:.1f}% (<{key:g}%), not added", (200, 200, 200)
        else:
            msg, colr = "SKIP: " + {"혈관 적음": "few vessels", "후보 없음": "no candidate", "방법끼리 불일치": "methods disagree"}[d["why"]], (0, 0, 255)
            cv2.rectangle(left, (0, 0), (P - 1, P - 1), (0, 0, 255), 6)
        t_comp.append(time.time() - t0)
        bar = np.zeros((24, 3 * P, 3), np.uint8)
        cv2.putText(bar, f"{v} frame {t + 1}/{len(fs)}  |  {msg}  |  precomputed, not real time", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colr, 1, cv2.LINE_AA)
        ff.stdin.write(np.vstack([bar, np.hstack([left, right, right2])]).tobytes())
    if cur is not None: save(cur)
    ff.stdin.close(); ff.wait()
    reg_t = [K.load_cache(v)[(i, i + 1)]["t"] for i in range(len(fs) - 1) if (i, i + 1) in K.load_cache(v)] or [float("nan")]
    for d in info: d["mapped"] = bool(mapped.get(d["seg"], False))
    summ = dict(video=v, policy=policy, name=name, key=key, rigid=rigid, glow=K.GLOW, frames=len(fs), placed=sum(d["placed"] for d in info),
                tracked=sum(bool(d.get("tracked")) for d in info), skipped=sum(not d["placed"] and not d.get("tracked") for d in info),
                skip_why={w: sum(1 for d in info if not d["placed"] and d["why"] == w) for w in ["혈관 적음", "후보 없음", "방법끼리 불일치"]},
                segments=[dict(seg=k, first=x[0] + 1, last=x[-1] + 1, placed=len(x), mapped=mapped[k], start_why=info[x[0]]["why"]) for k, x in segs.items()],
                rules={r: sum(1 for d in info if d.get("rule") == r) for r in ["교차 일치", "점수"]},
                reg_sec_per_pair=float(np.mean(reg_t)), compose_sec_per_frame=float(np.mean(t_comp)), info=info)
    json.dump(summ, open(f"{out}/{v}_{name}.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: summ[k] for k in summ if k != "info"}, ensure_ascii=False))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
