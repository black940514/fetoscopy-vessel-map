# 이어 붙이기 2차 평가의 채점. 규칙은 작업 문서. 결과는 reg_out/pairs2/{split}_results.json.
#   python score_pairs2.py selfcheck  # 합성 답안으로 답 검사·판정 규칙 점검(영상·GPU 불필요, 임시 폴더는 끝나면 지운다)
#   python score_pairs2.py check dev|test   # 답 파일 검사만(미응답·미완성·상충 등). 숫자는 쌍 수만 찍는다
#   python score_pairs2.py old        # 예전 24쌍으로 채점 코드 점검: 알려진 값(12.0%, 2.4%, 눈금 2.1%, p 0.00124)과
#                                     #   v3 humans_off.json의 쌍별 값(바로 앞 화면, 기준 화면)이 그대로 나오는지 단언. 캐시만 읽는다(GPU를 쓰지 않음)
#   python score_pairs2.py dev        # 개발용 12쌍: 한꺼번에 조정의 두 값 아홉 조합 표와 고른 조합
#   python score_pairs2.py test       # 새 클립 54쌍 한 번 채점. 두 값이 global_adjust.py에 적혀 있고, code/src가 커밋과 같고, 결과가 없어야 돈다
# dev·test는 [--pack-dir 폴더] [--out-dir 폴더]로 답 폴더와 결과 폴더를 바꿀 수 있다(점검용).
# 답 파일·예측 지도·클립이 없거나 읽히지 않거나 방법 코드가 예외를 내면 채점을 멈춘다. 방법이 스스로 낸 거부(None)만 벌점으로 센다.
import sys, os, json, math, shutil, subprocess, statistics as st, numpy as np, cv2
from scipy import stats
import eval_pairs as E, methods as M, chain as K, combine as C, v3, global_adjust as GA

PENALTY_MIN = 100.0   # 거부한 쌍의 어긋남(화면 폭 %). 실제 오차가 이보다 크면 max(실제 최대 + 1)로 올린다(규칙 4절)
MIN_POINTS = 4        # 쌍마다 필요한 완전한 점(왼쪽·오른쪽) 개수. 점 찍기 화면과 같다
RAW = E.ROOT + "/raw/fetreg2021/FetReg2021_dataset"
SPLIT = dict(old=dict(clip=E.CLIP, pred=E.PRED, videos=E.VIDEOS),
             dev=dict(clip=E.CLIP, pred=E.PRED, videos=["Video014", "Video018"]),
             test=dict(clip=RAW + "/Test/Test_FetReg2021_Task2_Registration/{v}/images", pred=E.ROOT + "/preds/test_clips/{m}/{v}/{f}",
                       videos=["Video010", "Video012", "Video015", "Video020", "Video024", "Video025"]))
NAMES = ["안 움직임", "한 번에 맞추기", "바로 앞 화면에만 맞추기", "기준 화면에 맞추기", "한꺼번에 조정"]
COMPS = [("바로 앞 화면에만 맞추기", "기준 화면에 맞추기", (40, 60)), ("기준 화면에 맞추기", "한꺼번에 조정", (40, 60)), ("안 움직임", "한 번에 맞추기", (20, 40, 60))]
GRID = [(mo, de) for mo in (0.2, 0.3, 0.5) for de in (2.0, 3.0, 5.0)]
OUT = E.OUT + "/pairs2"


def stop(msg):
    raise SystemExit("채점 중단: " + msg)


# ---------- 답 검사 ----------
def load(split, d=None):
    """[dict(id, video, gap, fa, fb, ia, ib, status=점|판정 불가, reason, pts)]. 답 파일이 규칙에 안 맞으면 멈춘다(미응답·미완성 포함)."""
    if split == "old":
        return [dict(q, status="점" if q["pts"] is not None else "판정 불가", reason=None) for q in E.load_pairs()]
    d = d or f"{E.ROOT}/review/pairs2/{split}"; want = f"fetreg_pairs2_{split}"
    for f in ("pack.json", "answers.json"):
        if not os.path.isfile(f"{d}/{f}"): stop(f"{d}/{f}가 없다")
    pack, raw = json.load(open(d + "/pack.json")), json.load(open(d + "/answers.json"))
    if pack.get("name") != want or raw.get("pack") != want: stop(f"묶음 이름이 다르다: 묶음 {pack.get('name')}, 답 {raw.get('pack')}, 기대 {want}")
    tasks, ans = pack["tasks"], raw.get("answers") or {}; ids = [t["id"] for t in tasks]
    if len(set(ids)) != len(ids): stop("묶음에 같은 ID가 두 번 있다")
    extra = sorted(set(ans) - set(ids))
    if extra: stop(f"묶음에 없는 답 ID {len(extra)}개: {extra[:5]}")
    out, bad, blank = [], [], []
    for t in tasks:
        m, a, i = t["meta"], ans.get(t["id"]) or {}, t["id"]
        pts, ch = a.get("points") or [], a.get("choice")
        base = dict(id=i, video=m["video"], gap=m["gap"], fa=m["frame_a"], fb=m["frame_b"], ia=m["index_a"], ib=m["index_b"])
        if ch is None and not pts: blank.append(i); continue
        if ch is not None and pts: bad.append(f"{i}: 점 {len(pts)}개와 사유 '{ch}'가 함께 있다"); continue
        if ch is not None:
            if ch not in t["options"]: bad.append(f"{i}: 묶음에 없는 사유 {ch!r}"); continue
            out.append(dict(base, status="판정 불가", reason=ch, pts=None)); continue
        if any(not isinstance(p, list) or len(p) != 4 for p in pts): bad.append(f"{i}: 오른쪽 짝이 없는 점이 있다"); continue
        P = np.float64(pts)
        if len(P) < MIN_POINTS: bad.append(f"{i}: 완전한 점 {len(P)}개(최소 {MIN_POINTS})"); continue
        img = [cv2.imread(f"{d}/{n}") for n in t["images"]]
        if any(x is None for x in img): stop(f"{i}: 묶음 그림을 읽지 못했다 {t['images']}")
        (ha, wa), (hb, wb) = img[0].shape[:2], img[1].shape[:2]
        lim = np.array([wa - 1, ha - 1, wb - 1, hb - 1])
        if not (np.isfinite(P).all() and (P >= 0).all() and (P <= lim).all()): bad.append(f"{i}: 그림 밖 좌표"); continue
        out.append(dict(base, status="점", reason=None, pts=P))
    if blank: bad.append(f"미응답 {len(blank)}쌍: {blank[:5]}{' …' if len(blank) > 5 else ''}")
    if bad: stop("답 파일 검사 실패\n  " + "\n  ".join(bad))
    return out


def check_inputs(pairs, need_maps):
    """클립 프레임, 묶음의 화면 번호, (필요하면) 클립 전체의 혈관 지도가 있는지. 하나라도 없으면 멈춘다."""
    miss = []
    for v in sorted({q["video"] for q in pairs}):
        fs = K.frames(v)
        if not fs: miss.append(f"{v}: 클립 프레임이 없다 ({E.CLIP.format(v=v)})"); continue
        for q in (q for q in pairs if q["video"] == v):
            if q["fa"] not in fs or q["fb"] not in fs: miss.append(f"{q['id']}: 클립에 화면이 없다"); continue
            if "ia" in q and (fs.index(q["fa"]), fs.index(q["fb"])) != (q["ia"], q["ib"]): miss.append(f"{q['id']}: 화면 번호가 묶음과 다르다")
        if need_maps:
            gone = [f for f in fs if not os.path.isfile(E.PRED.format(m="mean", v=v, f=f))]
            if gone: miss.append(f"{v}: 혈관 지도 {len(gone)}/{len(fs)}장이 없다 ({E.PRED.format(m='mean', v=v, f='')})")
    if miss: stop("입력 검사 실패\n  " + "\n  ".join(miss))


# ---------- 방법 실행 ----------
def run(pairs, names, tag, ga=(None, None)):
    """쌍마다 방법별 a→b 변환, 어긋남(화면 폭 %), 상태. 예외는 잡지 않는다(채점 중단). H가 None이면 방법의 거부."""
    rows = []
    for q in pairs:
        v = q["video"]; fs = K.frames(v); a, b = fs.index(q["fa"]), fs.index(q["fb"]); A, B = E.read(v, q["fa"]), E.read(v, q["fb"])
        if A is None or B is None: stop(f"{q['id']}: 화면을 읽지 못했다")
        W = A.shape[1]; fov0 = E.fov_mask(A); got, info = {}, {}
        for n in names:
            if n == "안 움직임": H, i = np.eye(3), {}
            elif n == "한 번에 맞추기": H, i = M.METHODS["ncc_wide_flat"](A, B, dict(video=v, fa=q["fa"], fb=q["fb"], gap=q["gap"], id=q["id"], diag={})), {}
            elif n == "바로 앞 화면에만 맞추기": H, tried, skipped = K.chain(v, a, b, 1, "v1", tag=tag); i = dict(tried=tried, skipped=skipped)
            elif n == "기준 화면에 맞추기": H, k = v3.keychain(v, a, b, True, tag, fov0, W); i = dict(multiplied=k)
            else: H, i = GA.pair_transform(v, a, b, tag, fov0, W, *ga)
            got[n] = None if H is None else np.asarray(H, float); info[n] = dict(answer=H is not None, **i)
        rows.append(dict(id=q["id"], video=v, gap=q["gap"], W=W, status=q["status"], reason=q["reason"], info=info,
                         H={n: None if H is None else H.tolist() for n, H in got.items()},
                         err={n: None if (H is None or q["pts"] is None) else float(100 * E.point_error(H, q["pts"]) / W) for n, H in got.items()}))
        print(q["id"], "ok", flush=True)
    return rows


def penalty(rows):
    """거부 벌점: 100과 (관측된 실제 오차의 최댓값 + 1, 올림) 중 큰 값. 그래서 거부는 항상 어떤 실제 오차보다 나쁘다."""
    errs = [e for r in rows for e in r["err"].values() if e is not None]
    return max(PENALTY_MIN, float(math.ceil(max(errs)) + 1) if errs else PENALTY_MIN)


def val(r, n, pen): return pen if r["err"][n] is None else r["err"][n]


def tick(pairs, rows, gaps=None):
    """자의 눈금: 한 점을 빼고 나머지로 닮음 변환을 맞춰 뺀 점을 예측한 오차(화면 폭 %)의 쌍별 평균, 그 중앙값.
    사람의 반복 측정 오차가 아니다(점 위치의 흔들림과 닮음 변환으로 못 담는 움직임이 섞인다). gaps를 주면 그 간격의 쌍만 쓴다."""
    W = {r["id"]: r["W"] for r in rows}; out = []
    for q in pairs:
        if q["pts"] is None or (gaps and q["gap"] not in gaps): continue
        pa, pb = q["pts"][:, :2], q["pts"][:, 2:]; keep = lambda k: [i for i in range(len(pa)) if i != k]
        out.append(np.mean([np.linalg.norm(E.apply(E.fit_similarity(pa[keep(k)], pb[keep(k)]), pa[k:k + 1])[0] - pb[k]) for k in range(len(pa))]) * 100 / W[q["id"]])
    return float(st.median(out)) if out else float("nan")


# ---------- 판정 ----------
def wilcoxon_p(d):
    """짝지은 부호순위 검정, 양쪽, 정확 계산(scipy). 차이 0은 뺀다(zero_method="wilcox"), 같은 크기는 중간 순위. 남는 쌍이 없으면 1."""
    if not any(x != 0 for x in d): return 1.0
    return float(stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="exact").pvalue)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj, top = [0.0] * len(ps), 0.0
    for k, i in enumerate(order): top = max(top, min(1.0, (len(ps) - k) * ps[i])); adj[i] = top
    return adj


def direction(clip_meds):
    """규칙 4절. clip_meds = 유효 클립의 (앞 − 뒤) 중앙값. 양수 = 뒤쪽 방법의 어긋남이 낮다."""
    k = len(clip_meds); up = sum(m > 0 for m in clip_meds); down = sum(m < 0 for m in clip_meds)
    if k < 3: return "판단 보류"
    if up > k / 2: return "개선"
    if down > k / 2: return "악화"
    return "방향 불명"


WORDS = {("개선", True): "이 클립들에서 뒤쪽 방법의 어긋남이 낮았고, 차이가 눈금보다 컸다",
         ("개선", False): "이 클립들에서 뒤쪽 방법의 어긋남이 낮은 쪽이었지만, 차이가 눈금 이하였다",
         ("악화", True): "이 클립들에서 뒤쪽 방법의 어긋남이 높았고, 차이가 눈금보다 컸다",
         ("악화", False): "이 클립들에서 뒤쪽 방법의 어긋남이 높은 쪽이었지만, 차이가 눈금 이하였다",
         ("방향 불명", True): "클립마다 방향이 갈렸다", ("방향 불명", False): "클립마다 방향이 갈렸다",
         ("판단 보류", True): "유효 클립이 3개 미만이라 판단하지 않는다", ("판단 보류", False): "유효 클립이 3개 미만이라 판단하지 않는다"}


def summarize(rs, a, b, videos, pen, t):
    d = [val(r, a, pen) - val(r, b, pen) for r in rs]
    meds = {v: (float(st.median(x)) if (x := [di for di, r in zip(d, rs) if r["video"] == v]) else None) for v in videos}
    ok = [m for m in meds.values() if m is not None]; eff = float(st.median(ok)) if ok else None; dr = direction(ok)
    big = eff is not None and not math.isnan(t) and abs(eff) > t
    return dict(clip_medians=meds, clips_valid=len(ok), clips_total=len(videos), clips_down=sum(m > 0 for m in ok), clips_up=sum(m < 0 for m in ok),
                clips_same=sum(m == 0 for m in ok), effect=eff, direction=dr, beyond_tick=big, words=WORDS[(dr, big)],
                n_pairs=len(d), pair_median=float(st.median(d)) if d else None, pairs_down=sum(x > 0 for x in d), pairs_zero=sum(x == 0 for x in d), p=wilcoxon_p(d))


def judge(rows, pairs, comps, videos, pen):
    """주 결과는 클립 단위(규칙 4절). 쌍 단위 Wilcoxon·Holm은 탐색용. 거부 쌍을 뺀 민감도 분석도 같이 낸다."""
    res = []
    for a, b, gaps in comps:
        rs = [r for r in rows if r["status"] == "점" and r["gap"] in gaps]; t = tick(pairs, rows, gaps)
        both = [r for r in rs if r["err"][a] is not None and r["err"][b] is not None]
        res.append(dict(a=a, b=b, gaps=list(gaps), tick=t, refused_a=sum(r["err"][a] is None for r in rs), refused_b=sum(r["err"][b] is None for r in rs),
                        main=summarize(rs, a, b, videos, pen, t), no_refused=summarize(both, a, b, videos, pen, t)))
    for key in ("main", "no_refused"):
        for r, p in zip(res, holm([r[key]["p"] for r in res])): r[key]["p_holm"] = p
    for r in res:
        for key, lab in (("main", "주(거부=벌점)"), ("no_refused", "민감도(거부 쌍 뺌)")):
            s = r[key]; e = "-" if s["effect"] is None else f"{s['effect']:+.2f}%p"
            print(f"- [{lab}] {r['a']} − {r['b']} ({'·'.join(map(str, r['gaps']))}장): 유효 클립 {s['clips_valid']}/{s['clips_total']}, "
                  f"뒤쪽이 낮은 클립 {s['clips_down']}, 높은 클립 {s['clips_up']}, 같은 클립 {s['clips_same']}, 클립 중앙 차이 {e}(눈금 {r['tick']:.2f}%) → {s['direction']}: {s['words']}"
                  f" | 탐색: {s['n_pairs']}쌍, p {s['p']:.4f}, Holm {s['p_holm']:.4f}")
    return res


def table(rows, names, pen):
    use = [r for r in rows if r["status"] == "점"]; gaps = sorted({r["gap"] for r in rows}); vids = sorted({r["video"] for r in rows})
    cell = lambda rs, n: "-" if not rs else f"{st.median([val(r, n, pen) for r in rs]):.1f} \\| {sum(val(r, n, pen) <= 5 for r in rs)}/{len(rs)}"
    print(f"쓸 수 있는 쌍 {len(use)}/{len(rows)} (간격별 " + ", ".join(f"{g}장 {sum(r['gap'] == g for r in use)}/{sum(r['gap'] == g for r in rows)}" for g in gaps) + f"), 거부 벌점 {pen:g}")
    print("| 방법 | " + " | ".join(f"간격 {g}" for g in gaps) + " | 전체 | 거부(쓸 수 있는 쌍) | 거부(판정 불가 쌍) |\n|---" + "|---" * (len(gaps) + 3) + "|")
    for n in names:
        print(f"| {n} | " + " | ".join(cell([r for r in use if r["gap"] == g], n) for g in gaps) + f" | {cell(use, n)} | {sum(r['H'][n] is None for r in use)} | {sum(r['H'][n] is None for r in rows if r['status'] != '점')} |")
    print("\n| 방법 | " + " | ".join(vids) + " |\n|---" + "|---" * len(vids) + "|")
    for n in names: print(f"| {n} | " + " | ".join(cell([r for r in use if r["video"] == v], n) for v in vids) + " |")
    if "한꺼번에 조정" in names:
        cnt = {}
        for r in rows: cnt[r["info"]["한꺼번에 조정"]["status"]] = cnt.get(r["info"]["한꺼번에 조정"]["status"], 0) + 1
        print("한꺼번에 조정 상태:", cnt)


def pick(grid):
    """가장 낮은 중앙 어긋남(소수 둘째 자리까지). 같으면 (0.3, 3%)에서 후보 칸 수로 가까운 것, 그래도 같으면 겹침 문턱이 큰 것, 그다음 어긋남이 작은 것."""
    i = lambda x, xs: xs.index(x)
    return min(GRID, key=lambda g: (round(grid[f"{g[0]},{g[1]}"], 2), abs(i(g[0], [0.2, 0.3, 0.5]) - 1) + abs(i(g[1], [2.0, 3.0, 5.0]) - 1), -g[0], g[1]))


# ---------- 실행 준비 ----------
def code_state():
    here = os.path.dirname(os.path.realpath(__file__)); git = lambda *a: subprocess.run(["git", *a], cwd=here, capture_output=True, text=True, check=True).stdout.strip()
    return git("rev-parse", "HEAD"), git("status", "--porcelain", "--", os.path.dirname(here))


def setup(split, run_name, read=()):
    """2차 캐시를 실행별로 나누고, 후보 방법의 예외를 그대로 올리게 한다."""
    v3.setup("off"); C.STRICT = True
    E.CLIP, E.PRED = SPLIT[split]["clip"], SPLIT[split]["pred"]
    cache = K.use_run(run_name, read); os.makedirs(cache, exist_ok=True); M.MEAN_DIR = cache if split == "test" else None
    for v in SPLIT[split]["videos"]: M._cache.pop(v, None)
    return cache


def args(argv):
    o = dict(pack=None, out=OUT)
    for k, v in zip(argv[::2], argv[1::2]): o[{"--pack-dir": "pack", "--out-dir": "out"}[k]] = v
    return o


def write(path, obj, exclusive):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "x" if exclusive else "w") as f: json.dump(obj, f, ensure_ascii=False, indent=1)


def selfcheck():
    """합성 답안으로 답 검사와 판정 규칙을 점검한다. 시험 답안은 열지 않는다."""
    tmp = E.ROOT + "/tmp_reg2_selfcheck"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    try:
        src = E.ROOT + "/review/pairs2/dev"; pack = json.load(open(src + "/pack.json")); tasks = pack["tasks"]
        for t in tasks:
            for n in t["images"]:
                if not os.path.exists(f"{tmp}/{n}"): os.symlink(f"{src}/{n}", f"{tmp}/{n}")
        json.dump(pack, open(tmp + "/pack.json", "w"))
        good = {t["id"]: dict(points=[[10 + 5 * k, 20 + 7 * k, 12 + 5 * k, 22 + 7 * k] for k in range(4)]) for t in tasks}
        good[tasks[0]["id"]] = dict(choice=tasks[0]["options"][0], points=[])
        def expect(answers, text, name="fetreg_pairs2_dev", write_ans=True):
            if write_ans: json.dump(dict(pack=name, answers=answers), open(tmp + "/answers.json", "w"))
            try: load("dev", tmp)
            except SystemExit as e:
                assert text in str(e), (text, str(e)); print("  멈춤 확인:", text); return
            raise AssertionError("멈추지 않았다: " + text)
        os.remove(tmp + "/pack.json"); expect(good, "pack.json가 없다", write_ans=False); json.dump(pack, open(tmp + "/pack.json", "w"))
        expect(good, "answers.json가 없다", write_ans=False)
        expect(good, "묶음 이름이 다르다", name="fetreg_pairs2_test")
        expect({k: v for k, v in good.items() if k != tasks[1]["id"]}, "미응답 1쌍")
        expect(dict(good, **{tasks[1]["id"]: dict(points=[])}), "미응답 1쌍")
        expect(dict(good, **{tasks[1]["id"]: dict(points=good[tasks[2]["id"]]["points"][:3] + [[5, 5]])}), "오른쪽 짝이 없는 점")
        expect(dict(good, **{tasks[1]["id"]: dict(points=good[tasks[2]["id"]]["points"][:3])}), "완전한 점 3개")
        expect(dict(good, **{tasks[1]["id"]: dict(points=good[tasks[2]["id"]]["points"], choice=tasks[1]["options"][1])}), "함께 있다")
        expect(dict(good, **{tasks[1]["id"]: dict(points=good[tasks[2]["id"]]["points"][:3] + [[1, 1, 99999, 1]])}), "그림 밖 좌표")
        expect(dict(good, **{tasks[1]["id"]: dict(choice="아무 이유")}), "묶음에 없는 사유")
        expect(dict(good, zzz=dict(choice=None)), "묶음에 없는 답 ID")
        json.dump(dict(pack="fetreg_pairs2_dev", answers=good), open(tmp + "/answers.json", "w"))
        ps = load("dev", tmp); assert [q["status"] for q in ps].count("판정 불가") == 1 and all(q["pts"].shape == (4, 4) for q in ps if q["status"] == "점")
        print("  정상 답 통과:", len(ps), "쌍")
        # 유효 쌍 0: 모든 쌍이 판정 불가여도 표와 판정이 죽지 않는다
        none = [dict(q, status="판정 불가", pts=None, reason="x") for q in ps]
        rows = [dict(id=q["id"], video=q["video"], gap=q["gap"], W=448, status="판정 불가", reason="x", info={n: dict(answer=True, status="조정 끔") for n in NAMES},
                     H={n: np.eye(3).tolist() for n in NAMES}, err={n: None for n in NAMES}) for q in none]
        pen = penalty(rows); table(rows, NAMES, pen); res = judge(rows, none, COMPS[:2], SPLIT["dev"]["videos"], pen)
        assert pen == 100 and all(r["main"]["direction"] == "판단 보류" and r["main"]["n_pairs"] == 0 and r["main"]["p"] == 1.0 for r in res)
        print("  유효 쌍 0: 판단 보류로 끝남")
        # 판정 규칙
        assert direction([1, 2, 3, -1, 0, 4]) == "개선" and direction([1, 2, 3, -1, -2, -3]) == "방향 불명" and direction([0, 0, 0, 0]) == "방향 불명"
        assert direction([-1, -2, -3, 1]) == "악화" and direction([5, 5]) == "판단 보류" and direction([1, 1, -1, -1, 0, 0]) == "방향 불명"
        assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06] and abs(wilcoxon_p([1, 2, 3, 4, 5, 6]) - 2 / 64) < 1e-12
        assert abs(wilcoxon_p([1, 2, 2, -2, 3, 0, 4]) - 0.15625) < 1e-12 and wilcoxon_p([0, 0]) == 1.0   # 동점은 중간 순위, 0은 뺀다(직접 센 값)
        rows2 = [dict(err={"x": 3.0, "y": None}), dict(err={"x": 250.4, "y": 1.0})]; assert penalty(rows2) == 252.0
        assert pick({f"{mo},{de}": 5.0 for mo, de in GRID}) == (0.3, 3.0) and pick(dict({f"{mo},{de}": 5.0 for mo, de in GRID}, **{"0.2,5.0": 4.994})) == (0.2, 5.0)
        assert pick(dict({f"{mo},{de}": 5.0 for mo, de in GRID}, **{"0.3,3.0": 6.0})) == (0.5, 3.0)
        # 예측 지도가 없으면 입력 검사에서 멈추고, 검사를 건너뛰어도 방법 실행이 거부가 아니라 예외로 멈춘다
        q = next(q for q in load("old") if q["gap"] == 5); cache = setup("old", "selfcheck_tmp"); E.PRED = tmp + "/none/{m}/{v}/{f}"
        try: check_inputs([q], True); raise AssertionError("지도 없음에서 멈추지 않았다")
        except SystemExit as e: assert "혈관 지도" in str(e); print("  멈춤 확인: 혈관 지도가 없다")
        try: run([q], ["바로 앞 화면에만 맞추기"], "selfcheck"); raise AssertionError("지도 없음이 예외가 아니었다")
        except FileNotFoundError: print("  멈춤 확인: 실행 중 지도 없음은 거부가 아니라 예외")
        shutil.rmtree(cache, ignore_errors=True)
        print("selfcheck 통과")
    finally:
        shutil.rmtree(tmp, ignore_errors=True); shutil.rmtree(E.OUT + "/pair_cache_runs/selfcheck_tmp", ignore_errors=True)


if __name__ == "__main__":
    split, o = sys.argv[1], args(sys.argv[2:])
    if split == "selfcheck": selfcheck()
    elif split == "check": ps = load(sys.argv[2], args(sys.argv[3:])["pack"]); print(f"답 검사 통과: {sys.argv[2]} {len(ps)}쌍")
    elif split == "old":
        setup("old", "reg2_old", [E.OUT + "/pair_cache", E.OUT + "/pair_cache_v3/off"])
        pairs = load("old"); check_inputs(pairs, True); rows = run(pairs, NAMES, "reg2"); pen = penalty(rows); table(rows, NAMES, pen)
        res = judge(rows, pairs, [(NAMES[0], NAMES[1], (5, 20))], E.VIDEOS, pen); use = [r for r in rows if r["status"] == "점"]
        m0, m1 = (st.median([val(r, n, pen) for r in use]) for n in NAMES[:2]); t = tick(pairs, rows); p = res[0]["main"]["p"]
        print(f"안 움직임 {m0:.2f}, 한 번에 맞추기 {m1:.2f}, 눈금 {t:.2f}, p {p:.5f}")
        assert len(use) == 24 and abs(m0 - 12.0) < 0.051 and abs(m1 - 2.4) < 0.051 and abs(t - 2.1) < 0.051 and abs(p - 0.00124) < 5e-5
        ref = {r["id"]: r for r in json.load(open(E.OUT + "/v3/humans_off.json"))}; same = 0
        for r in rows:
            for n, k in (("바로 앞 화면에만 맞추기", "1프레임씩"), ("기준 화면에 맞추기", "키프레임(크기 고정)"), ("한꺼번에 조정", "키프레임(크기 고정)")):
                x, y = r["err"][n], ref[r["id"]][k]["err"]
                assert (r["H"][n] is None) == ref[r["id"]][k]["refused"] and ((x is None and y is None) or abs(x - y) < 1e-9), (r["id"], n, x, y)
                same += 1
        print(f"humans_off.json과 같은 값 {same}/{3 * len(rows)} (바로 앞 화면, 기준 화면, 조정 끈 한꺼번에 조정)")
        write(o["out"] + "/old_results.json", dict(rows=rows, tick=t, penalty=pen, comps=res), False); print("old 점검 통과")
    elif split == "dev":
        pairs = load("dev", o["pack"]); setup("dev", "reg2_dev", [E.OUT + "/pair_cache", E.OUT + "/pair_cache_v3/off"]); check_inputs(pairs, True)
        base = run(pairs, NAMES[3:4], "reg2"); t = tick(pairs, base); grid, per = {}, {}
        for mo, de in GRID:
            rows = run(pairs, NAMES[4:], "reg2", (mo, de)); pen = penalty(rows); k = f"{mo},{de}"
            use = [r for r in rows if r["status"] == "점"]; grid[k] = float(st.median([val(r, NAMES[4], pen) for r in use])) if use else float("nan")
            per[k] = [dict(id=r["id"], err=r["err"][NAMES[4]], **r["info"][NAMES[4]]) for r in rows]
        print(f"눈금 {t:.2f}\n| 겹침 \\ 어긋남 | 2% | 3% | 5% |\n|---|---|---|---|")
        for mo in (0.2, 0.3, 0.5): print(f"| {mo} | " + " | ".join(f"{grid[f'{mo},{de}']:.2f}" for de in (2.0, 3.0, 5.0)) + " |")
        best = pick(grid) if not any(math.isnan(x) for x in grid.values()) else None; print("고른 조합:", best)
        write(o["out"] + "/dev_results.json", dict(rows=base, tick=t, grid=grid, per_pair=per, pick=best), False)
    elif split == "test":
        if GA.MIN_OVERLAP is None or GA.DELTA is None: stop("두 값을 먼저 고른다(score_pairs2.py dev → global_adjust.py의 MIN_OVERLAP, DELTA)")
        path = o["out"] + "/test_results.json"
        if os.path.exists(path): stop("이미 채점했다. 다시 채점하지 않는다(버그를 고쳐 다시 돌릴 때는 결과 파일을 다른 이름으로 옮기고 그 사실을 규칙 문서에 적는다)")
        commit, dirty = code_state()
        if dirty: stop("code/src에 커밋하지 않은 변경이 있다(동결한 코드로만 채점한다)\n" + dirty)
        pairs = load("test", o["pack"]); run_name = f"reg2_test_{commit[:10]}"; cache = setup("test", run_name); check_inputs(pairs, True)
        rows = run(pairs, NAMES, "reg2", (GA.MIN_OVERLAP, GA.DELTA)); pen = penalty(rows); table(rows, NAMES, pen)
        res = judge(rows, pairs, COMPS, SPLIT["test"]["videos"], pen)
        write(path, dict(rows=rows, tick=tick(pairs, rows), tick_by_gap={g: tick(pairs, rows, (g,)) for g in (20, 40, 60)}, penalty=pen, comps=res,
                         ga=[GA.MIN_OVERLAP, GA.DELTA], commit=commit, run=run_name, cache=cache), True)
    else: stop("selfcheck | check dev|test | old | dev | test")
