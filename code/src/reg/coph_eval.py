# 외부 확인: COph100(영아 망막 사진 쌍)에서 정합기를 설정 그대로 돌린다. 규칙은 사전등록 규칙(공개하지 않음)을 따른다.
# methods.py·eval_pairs.py는 고치지 않고 그 함수를 그대로 부른다. 여기서 하는 적응은 두 가지뿐이다.
#   (1) 640×480 사진·마스크를 위아래 검은 테두리 80픽셀로 640×640에 덧댄다. 변환은 원래 좌표로 되돌려 저장하고 오차도 원래 좌표에서 잰다.
#   (2) 혈관 확률을 읽는 methods._prob 자리에 COph100의 자동 혈관 마스크(0/1 → 0.0/1.0)를 넣는다. _vessel 본문은 그대로 돈다.
# 사용(src/reg에서, PYTHONPATH=cache/reg_site TORCH_HOME=cache/torch):
#   python coph_eval.py --count                    환자·폴더·쌍 수(라벨만 읽는다)
#   python coph_eval.py --selfcheck                자가 점검 3가지(dev 사진만 쓴다)
#   python coph_eval.py --split dev                → 결과 폴더의 dev_pairs.json
#   python coph_eval.py --fig                      → fig_dev.jpg, fig_fov_dev.jpg (dev만)
#   python coph_eval.py --split test --i-am-sure   채점용. 한 번만 돌린다(결과 파일이 있으면 거부).
import argparse, glob, hashlib, json, os, sys, time, numpy as np, cv2
import eval_pairs as E, methods as M

COPH = E.ROOT + "/raw/extra/coph100/data"
RIDIRP = E.ROOT + "/raw/extra/ridirp_rop/data"
OUT = E.ROOT + "/analysis/coph100"
W, PAD, N_DEV = 640, 80, 10
T = np.eye(3); T[1, 2] = PAD                      # 원래 좌표 → 덧댄 좌표(y + 80)
Ti = np.linalg.inv(T)
_masks, _idx = {}, {}
M._prob = lambda video, f, model: _masks[f]       # (2) 혈관 확률 자리에 덧댄 COph100 마스크
METHODS = dict(identity=M.identity, loftr=M.loftr_raw, vessel=M.vessel_chamfer, vessel_noreject=M.vessel_chamfer_noreject)


# ---------- 데이터 ----------
def folders(split):
    """환자 = 폴더 이름의 '-' 앞 번호. 번호 순 앞 N_DEV명이 dev, 나머지가 test."""
    ds = sorted(d for d in os.listdir(COPH) if os.path.isdir(f"{COPH}/{d}"))
    pats = sorted({d.split("-")[0] for d in ds}, key=int)
    sel = set(pats[:N_DEV] if split == "dev" else pats[N_DEV:])
    return [d for d in ds if d.split("-")[0] in sel]


def load_pairs(split):
    """반환 (쌍 목록, 뺀 쌍 수). 쌍: 폴더 안 i < j(파일 이름 정렬 순), A = i, B = j. 점은 원래 640×480 좌표, 공통 라벨만."""
    out, n_ex = [], 0
    for d in folders(split):
        ims = []
        for stem in sorted(os.path.basename(j)[:-5] for j in glob.glob(f"{COPH}/{d}/*.json")):
            sh = json.load(open(f"{COPH}/{d}/{stem}.json"))["shapes"]
            lab = [s["label"] for s in sh]        # 한 사진에 두 번 찍힌 라벨은 어느 점인지 알 수 없어 그 사진에서 뺀다
            ims.append((stem, {s["label"]: s["points"][0] for s in sh if lab.count(s["label"]) == 1}))
        for i in range(len(ims)):
            for j in range(i + 1, len(ims)):
                c = sorted(set(ims[i][1]) & set(ims[j][1]), key=int)
                if len(c) < 4:
                    n_ex += 1; continue
                out.append(dict(patient=d.split("-")[0], folder=d, i=i, j=j, a=ims[i][0], b=ims[j][0],
                                pa=np.float64([ims[i][1][l] for l in c]), pb=np.float64([ims[j][1][l] for l in c])))
    return out, n_ex


def read_raw(folder, stem):
    """원래 사진(480×640 BGR)과 혈관 마스크(0.0/1.0). 사진은 RIDIRP에서 이름으로 찾는다(복사하지 않는다)."""
    if not _idx:
        fs = glob.glob(RIDIRP + "/**/*.jpg", recursive=True)
        _idx.update({os.path.basename(p): p for p in fs})
        assert len(_idx) == len(fs), "RIDIRP에 같은 이름의 사진이 있다"
    im = cv2.imread(_idx[stem + ".jpg"]); mk = cv2.imread(f"{COPH}/{folder}/{stem}_mask.png", cv2.IMREAD_GRAYSCALE)
    assert im.shape == (480, W, 3) and mk.shape == (480, W), (im.shape, mk.shape)
    return im, (mk > 0).astype(np.float32)


def pad(z):
    return cv2.copyMakeBorder(z, PAD, PAD, 0, 0, cv2.BORDER_CONSTANT, value=0)


# ---------- 재기 ----------
def err_pct(H, pa, pb):
    """원래 좌표의 변환 H로 옮긴 A의 점과 B의 점 사이 평균 거리 ÷ 폭 × 100."""
    return 100 * E.point_error(H, np.c_[pa, pb]) / W


def floor(pa, pb):
    """측정 바닥(닮음 변환). 반환 (맞춘 잔차 %, 한 점 빼기 예측 오차 %). model_check.py와 같은 정의."""
    n = len(pa)
    loo = [np.linalg.norm(E.apply(E.fit_similarity(pa[np.arange(n) != i], pb[np.arange(n) != i]), pa[i:i + 1]) - pb[i]) for i in range(n)]
    return err_pct(E.fit_similarity(pa, pb), pa, pb), 100 * float(np.mean(loo)) / W


def eval_pair(A, ma, B, mb, pa, pb, methods=METHODS):
    """A, B: 덧댄 사진. ma, mb: 덧댄 마스크. pa, pb: 원래 좌표의 점. 방법별 dict(refused, why, H(원래 좌표), err_pct, diag, sec)."""
    _masks.update(a=ma, b=mb); res = {}
    for name, fn in methods.items():
        info = dict(video=None, fa="a", fb="b", diag={}); t0 = time.time()
        try:
            H = fn(A, B, info)
        except Exception as e:                    # eval_pairs.evaluate와 같게: 방법이 죽으면 거부로 세고 이유를 남긴다
            H, info["diag"]["error"] = None, repr(e)[:200]
        dg = info["diag"]; r = dict(refused=H is None, why=None, H=None, err_pct=None, diag=dg, sec=round(time.time() - t0, 2))
        if H is None:
            r["why"] = dg.get("why") or dg.get("error") or ("대응 4개 미만" if dg.get("matches", 0) < 4 else "RANSAC 내점 부족")
        else:
            Ho = Ti @ np.asarray(H, np.float64) @ T   # 덧댄 좌표의 변환 → 원래 좌표의 변환
            r.update(H=Ho.tolist(), err_pct=err_pct(Ho, pa, pb))
        res[name] = r
    return res


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def run_split(split):
    path = f"{OUT}/{split}_pairs.json"
    if split == "test" and os.path.exists(path):
        sys.exit("채점용 결과 파일이 이미 있다. 채점용은 한 번만 돌린다(PREREG 0.3).")
    ps, n_ex = load_pairs(split); rows = []; t0 = time.time()
    for k, p in enumerate(ps):
        (A, ma), (B, mb) = [[pad(z) for z in read_raw(p["folder"], p[s])] for s in "ab"]
        fit, loo = floor(p["pa"], p["pb"])
        rows.append(dict(pair=k, patient=p["patient"], folder=p["folder"], i=p["i"], j=p["j"], n_points=len(p["pa"]),
                         floor_fit=fit, floor_loo=loo, methods=eval_pair(A, ma, B, mb, p["pa"], p["pb"])))
        print(k + 1, "/", len(ps), p["folder"], p["i"], p["j"],
              " ".join(f"{m}={'거부' if r['refused'] else format(r['err_pct'], '.2f')}" for m, r in rows[-1]["methods"].items()),
              f"바닥={loo:.2f} {time.time() - t0:.0f}s", flush=True)
    here = os.path.dirname(os.path.abspath(__file__))
    meta = dict(split=split, patients=len({p["patient"] for p in ps}), folders=len(folders(split)), pairs=len(ps), excluded=n_ex,
                width=W, pad=PAD, fov="eval_pairs.fov_mask", vessel=M.VESSEL, glow=False, seconds=round(time.time() - t0),
                md5={f: md5(f"{here}/{f}") for f in ("methods.py", "eval_pairs.py", "coph_eval.py")}, date=time.strftime("%Y-%m-%d %H:%M"))
    json.dump(dict(meta=meta, pairs=rows), open(path + ".tmp", "w"), indent=1, ensure_ascii=False, default=float)
    os.replace(path + ".tmp", path)
    print("저장", path, meta)


def count():
    for split in ("dev", "test"):
        ps, n_ex = load_pairs(split)
        print(split, "환자", len({p["patient"] for p in ps}), "폴더", len(folders(split)), "쌍", len(ps), "뺀 쌍", n_ex,
              "쌍별 공통 점 수 분포", dict(zip(*np.unique([len(p["pa"]) for p in ps], return_counts=True))))


# ---------- 자가 점검 (dev 사진만) ----------
def selfcheck():
    ps, _ = load_pairs("dev"); ok = True
    # (a) 사람 점에 맞춘 닮음 변환을 덧댄 좌표의 "방법"으로 넣으면 오차가 바닥의 맞춘 잔차와 같아야 한다
    d = []
    for p in ps:
        human = {"human_sim": lambda A, B, info: E.fit_similarity(p["pa"] + [0, PAD], p["pb"] + [0, PAD])}
        d.append(abs(eval_pair(None, None, None, None, p["pa"], p["pb"], human)["human_sim"]["err_pct"] - floor(p["pa"], p["pb"])[0]))
    print(f"(a) 정답 닮음 변환의 오차 − 바닥의 맞춘 잔차: 최대 절댓값 {max(d):.2e} %p (dev {len(d)}쌍)")
    ok &= max(d) < 1e-9

    # (b) 아는 닮음 변환(회전 5도, 크기 1.05, 이동 30픽셀)을 입힌 합성 쌍. (c) A와 B를 바꾸면 역변환
    G = M.sim_mat(5.0, 1.05, np.array([319.5, 239.5])); G[:2, 2] += (24.0, -18.0)   # 원래 좌표, 사진 중심 기준 회전·크기 뒤 이동 (24, −18) = 30픽셀
    names = {m: METHODS[m] for m in ("loftr", "vessel", "vessel_noreject")}
    seen = []
    for p in ps:
        if p["folder"] in seen or len(seen) == 3: continue
        seen.append(p["folder"])
        A0, m0 = read_raw(p["folder"], p["a"])
        B0 = cv2.warpAffine(A0, G[:2], (W, 480), flags=cv2.INTER_LINEAR)
        mB = (cv2.warpAffine(m0, G[:2], (W, 480), flags=cv2.INTER_LINEAR) > 0.5).astype(np.float32)
        pa = p["pa"]; pb = E.apply(G, pa)
        fw = eval_pair(pad(A0), pad(m0), pad(B0), pad(mB), pa, pb, names)
        bw = eval_pair(pad(B0), pad(mB), pad(A0), pad(m0), pb, pa, names)
        for m in names:
            f, b = fw[m], bw[m]
            if f["refused"] or b["refused"]:
                print(f"(b) 합성 {len(seen)} {m}: 거부 A→B={f['why']} B→A={b['why']}"); ok = False; continue
            rt = 100 * float(np.linalg.norm(E.apply(np.array(b["H"]) @ np.array(f["H"]), pa) - pa, axis=1).mean()) / W
            print(f"(b) 합성 {len(seen)} {m}: 참값 대비 오차 A→B {f['err_pct']:.3f}%  B→A {b['err_pct']:.3f}% | (c) 왕복(B→A∘A→B) 오차 {rt:.3f}%")
            ok &= f["err_pct"] < 1 and b["err_pct"] < 1 and rt < 1

    # (c) 실제 dev 쌍(폴더마다 첫 쌍): 방법이 대칭이 아니라 정확히 0은 아니다. 참고용 숫자
    rts = {m: [] for m in names}; ref = {m: 0 for m in names}; seen = []
    for p in ps:
        if p["folder"] in seen: continue
        seen.append(p["folder"])
        (A, ma), (B, mb) = [[pad(z) for z in read_raw(p["folder"], p[s])] for s in "ab"]
        fw, bw = eval_pair(A, ma, B, mb, p["pa"], p["pb"], names), eval_pair(B, mb, A, ma, p["pb"], p["pa"], names)
        for m in names:
            if fw[m]["refused"] or bw[m]["refused"]:
                ref[m] += 1; continue
            rts[m].append(100 * float(np.linalg.norm(E.apply(np.array(bw[m]["H"]) @ np.array(fw[m]["H"]), p["pa"]) - p["pa"], axis=1).mean()) / W)
    for m in names:
        x = np.array(rts[m])
        print(f"(c) 실제 dev {len(seen)}쌍 {m}: 왕복 오차 중앙 {np.median(x):.3f}% 최대 {x.max():.3f}% (양쪽 다 답한 {len(x)}쌍, 한쪽이라도 거부 {ref[m]}쌍)" if len(x) else f"(c) {m}: 답한 쌍 없음")
    print("자가 점검", "통과" if ok else "실패")
    return ok


# ---------- 그림 (dev만. 파일 이름은 찍지 않는다) ----------
def put(im, s, y=18):
    cv2.putText(im, s, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(im, s, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def fig_fov():
    """dev 폴더마다 첫 사진: 덧댄 사진 위에 fov_mask의 테두리(초록)."""
    tiles = []
    for d in folders("dev"):
        stem = sorted(os.path.basename(j)[:-5] for j in glob.glob(f"{COPH}/{d}/*.json"))[0]
        A = pad(read_raw(d, stem)[0]); m = E.fov_mask(A)
        cv2.drawContours(A, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, (0, 255, 0), 2)
        rows = np.nonzero(m.any(1))[0]
        tiles.append(put(cv2.resize(A, (320, 320)), f"{len(tiles) + 1}: area {m.mean():.2f} rows {rows.min()}-{rows.max()}"))
        print("시야", len(tiles), f"넓이 비율 {m.mean():.3f} 행 {rows.min()}~{rows.max()} (사진은 80~559)")
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
    cv2.imwrite(OUT + "/fig_fov_dev.jpg", np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]), [cv2.IMWRITE_JPEG_QUALITY, 88])


def fig_dev(n=6):
    """[A | B | 방법별로 옮긴 A(자홍)를 B(초록)에 겹친 것 + 대응점(노랑 = B의 점, 하늘 = 옮긴 A의 점)]."""
    rows = json.load(open(OUT + "/dev_pairs.json"))["pairs"]; ps, _ = load_pairs("dev")
    title = dict(identity="identity", loftr="LoFTR", vessel="vessel", vessel_noreject="vessel (no reject)")
    out = []
    for k in np.linspace(0, len(rows) - 1, n).round().astype(int):
        r, p = rows[k], ps[k]
        A, B = read_raw(p["folder"], p["a"])[0], read_raw(p["folder"], p["b"])[0]
        ga, gb = cv2.cvtColor(A, cv2.COLOR_BGR2GRAY), cv2.cvtColor(B, cv2.COLOR_BGR2GRAY)
        tiles = []
        for im, pts, s in ((A.copy(), p["pa"], f"pair {r['pair']}  A"), (B.copy(), p["pb"], f"B  floor {r['floor_loo']:.1f}%")):
            for x, y in pts: cv2.circle(im, (int(round(x)), int(round(y))), 5, (0, 255, 255), 1, cv2.LINE_AA)
            tiles.append(put(im, s))
        for m, t in title.items():
            q = r["methods"][m]
            if q["refused"]:
                tiles.append(put(np.full_like(A, 40), f"{t}: REFUSED")); continue
            H = np.array(q["H"]); wa = cv2.warpPerspective(ga, H, (W, 480))
            im = cv2.merge([wa, gb, wa])
            for (x0, y0), (x1, y1) in zip(E.apply(H, p["pa"]), p["pb"]):
                a, b = (int(round(x0)), int(round(y0))), (int(round(x1)), int(round(y1)))
                cv2.line(im, a, b, (255, 255, 255), 1, cv2.LINE_AA); cv2.circle(im, b, 5, (0, 255, 255), 1, cv2.LINE_AA)
                cv2.drawMarker(im, a, (255, 255, 0), cv2.MARKER_CROSS, 9, 1, cv2.LINE_AA)
            tiles.append(put(im, f"{t}: {q['err_pct']:.1f}%"))
        out.append(np.hstack([cv2.resize(z, (400, 300), interpolation=cv2.INTER_AREA) for z in tiles]))
    cv2.imwrite(OUT + "/fig_dev.jpg", np.vstack(out), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("저장", OUT + "/fig_dev.jpg")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"]); ap.add_argument("--i-am-sure", action="store_true")
    ap.add_argument("--count", action="store_true"); ap.add_argument("--selfcheck", action="store_true"); ap.add_argument("--fig", action="store_true")
    a = ap.parse_args()
    if a.split == "test" and not a.i_am_sure:
        sys.exit("채점용(test)은 --i-am-sure 없이는 돌리지 않는다. 사용자 지시가 있을 때 한 번만 돌린다.")
    os.makedirs(OUT, exist_ok=True)
    if a.count: count()
    if a.selfcheck: sys.exit(0 if selfcheck() else 1)
    if a.split: run_split(a.split)
    if a.fig: fig_fov(); fig_dev()
