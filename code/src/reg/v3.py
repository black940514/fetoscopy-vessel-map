# 3차: 붉은 빛 가리기, 키프레임, 크기 고정. 사전 기록은 작업 문서. 산출물은 reg_out/{v3,pair_cache_v3,mosaic_v3,demo_v3}.
#   python v3.py glow                 # A: 프레임별 붉은 빛 비율(τ 후보별)과 20구간 일치 → reg_out/v3/glow.json
#   python v3.py fig                  # A: 예시 그림 reg_out/v3/fig_glow.jpg
#   python v3.py pre on <영상> <시작> <끝> <번호>   # B: 붉은 빛을 뺀 이웃 쌍 미리 계산 → reg_out/pair_cache_v3/on/
#   python v3.py pairs30              # B: 사람 점 30쌍, c·d·e·결합 × 끔/켬 → reg_out/v3/pairs30.json
#   python v3.py shift | bug014       # B: 이웃 쌍 이동 분포, Video014 불변 검사
#   python v3.py humans off|on        # C: 사람 점 쌍 누적 오차(한 번에 / 1프레임씩 / 키프레임 닮음 / 키프레임 크기 고정)
#   python v3.py mosaic <영상> mask|key|both       # D: 지도와 데모 → reg_out/{mosaic_v3,demo_v3}
#   python v3.py scale | dtable       # C: 누적 크기 배율, D: 20구간 표
import sys, os, json, numpy as np, cv2
import eval_pairs as E, methods as M, chain as K, combine as C, mosaic as MO

KEY = 10.0    # 새 키프레임 기준: 직전 키프레임 대비 이동량(화면 폭 대비 %). 작업 문서에서 정한 값 하나
CONF = dict(mask=("on", None, False), key=("off", KEY, True), both=("on", KEY, True))   # 설정 → (붉은 빛 마스크, 키프레임 기준, 크기 고정)

V3 = E.OUT + "/v3"
TAUS = [0.10, 0.15, 0.20, 0.25, 0.30]


def segs():
    """사용자가 답한 20구간(cases_v1). glow·dtable만 쓴다. import 때 읽지 않는다(이 파일이 없어도 keychain은 쓸 수 있게)."""
    ans = json.load(open(E.ROOT + "/analysis/cases_v1_answers.json"))["answers"]
    return sorted(((k.rsplit("_", 2)[0], int(k.split("_")[-2]), int(k.split("_")[-1]), a) for k, a in ans.items()), key=lambda x: x[:2])


def glow():
    out = {}
    for v in E.VIDEOS:
        rows = []
        for f in K.frames(v):
            a = E.read(v, f); d, m = M.glow_frac_map(a); n = m.sum()
            b, g, r = [a[..., i].astype(int) for i in range(3)]
            rows.append([float(((r > 180) & (r - g > 60) & (r - b > 40))[m > 0].mean())] + [float((d > t).sum() / n) for t in TAUS])
        out[v] = rows
    json.dump(dict(cols=["old"] + TAUS, frames=out), open(V3 + "/glow.json", "w"))
    SEGS = segs(); hit = np.zeros(len(TAUS) + 1, int); lines = []
    for v, s, e, a in SEGS:
        x = np.array(out[v][s:e]).mean(0) * 100; user = "붉은 빛" in (a.get("tags") or [])
        hit += ((x >= 2) == user)
        cells = [f"{z:.1f}" + ("" if (z >= 2) == user else " ✗") for z in x]
        lines.append(f"| {v[-3:]} {s}~{e} | {'예' if user else '-'} | " + " | ".join(cells) + " |")
    print("| 구간 | 사용자 | 이전 규칙 | " + " | ".join(f"τ={t}" for t in TAUS) + " |\n|" + "---|" * (len(TAUS) + 3)); print("\n".join(lines))
    print("| 일치 | | " + " | ".join(f"{h}/{len(SEGS)}" for h in hit) + " |")
    for v in E.VIDEOS:
        x = np.array(out[v]) * 100
        print(v, "프레임별 2% 이상인 프레임 수:", (x >= 2).sum(0).tolist(), "/", len(x), " 넓이 중앙:", np.round(np.median(x, 0), 1).tolist())


def fig():
    rows = []
    for v in E.VIDEOS:
        fs = K.frames(v); cells = []
        for t in np.linspace(10, len(fs) - 10, 6).astype(int):
            a = E.read(v, fs[t]); k = M.glow_mask(a)
            o = a.copy(); cv2.drawContours(o, cv2.findContours(k, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 255, 255), max(1, a.shape[1] // 150))
            g = np.where(k[..., None] > 0, np.uint8([0, 0, 255]), (a * 0.35).astype(np.uint8))
            c = np.vstack([cv2.resize(z, (240, 240), interpolation=cv2.INTER_AREA) for z in (a, o, g)])
            cv2.putText(c, f"{v[-3:]} #{t + 1}  {100 * k.sum() / max(E.fov_mask(a).sum(), 1):.0f}%", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            cells.append(c)
        rows.append(np.hstack(cells))
    cv2.imwrite(V3 + "/fig_glow.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


def setup(g):
    """g: off(마스크 끔. 2차 캐시를 읽기만 하고 새 쌍은 pair_cache_v3/off에 적는다) | on(마스크 켬, pair_cache_v3/on)."""
    K.GLOW = g == "on"; K.CACHE = f"{E.OUT}/pair_cache_v3/{g}"; K.READ = [] if K.GLOW else [E.OUT + "/pair_cache"]
    K._mem.clear(); K._out.clear()


def pre(g, v, s, e, w):
    setup(g)
    for i in range(int(s), min(int(e), len(K.frames(v)) - 1)): K.reg(v, i, i + 1, "pre" + w)
    print("done", v, s, e, flush=True)


def pairs30():
    base = dict(c=M.ncc_wide_flat, d=M.loftr_flat_mask, e=M.vessel_chamfer_noreject, comb=C.combine)
    wrap = lambda fn, g: (lambda A, B, info: (info.update(glow=g), fn(A, B, info))[1])
    res = E.evaluate({f"{k}_{'on' if g else 'off'}": wrap(fn, g) for k, fn in base.items() for g in (False, True)})
    for rows in res.values(): [r["diag"].pop("cand", None) for r in rows]
    json.dump(res, open(V3 + "/pairs30.json", "w"), indent=1)
    print(E.table(res))
    old = json.load(open(E.OUT + "/pairs_results.json"))
    for k, n in [("c", "ncc_wide_flat"), ("d", "loftr_flat_mask"), ("e", "vessel_chamfer_noreject"), ("comb", "combine_v1")]:
        same = sum(a["H"] == b["H"] for a, b in zip(res[k + "_off"], old[n]))
        s14 = [a["H"] == b["H"] for a, b in zip(res[k + "_off"], res[k + "_on"]) if a["video"] == "Video014"]
        print(f"{k}: 끔 결과가 2차 저장값과 같은 쌍 {same}/30, Video014에서 끔=켬인 쌍 {sum(s14)}/{len(s14)}")
    for a, b in zip(res["comb_off"], res["comb_on"]):
        f = lambda r: ("거부" if r["refused"] else r["diag"].get("rule", "?") + "/" + r["diag"].get("pick", "?")) + (" %.1f" % r["err_pct"] if "err_pct" in r else "")
        if a["video"] != "Video014": print(a["id"], "U" if a["usable"] else "X", "| 끔:", f(a), "| 켬:", f(b), "| frac %.3f → %.3f" % (a["diag"]["frac"], b["diag"]["frac"]))


def _neigh(v):
    mem = K.load_cache(v); return [mem.get((i, i + 1)) for i in range(len(K.frames(v)) - 1)]


def shift():
    q = lambda x: "-" if not len(x) else "%.2f / %.2f / %.2f" % tuple(np.percentile(x, [10, 50, 90]))
    print("| 영상 | 방법 | 끔: 이동 10/50/90% | 끔: 변환 없음 | 켬: 이동 10/50/90% | 켬: 변환 없음 |\n|---|---|---|---|---|---|")
    out = {}
    for v in E.VIDEOS:
        W = E.read(v, K.frames(v)[0]).shape[1]; cell = {}
        for g in ("off", "on"):
            setup(g); rows = _neigh(v)
            for k in ("c", "d", "e", "결합"):
                Hs = [None if r is None else (r["H"] if k == "결합" else r["cand"].get(k)) for r in rows]
                tr = np.array([100 * np.hypot(H[0][2], H[1][2]) / W for H in Hs if H is not None])
                cell[(k, g)] = (q(tr), f"{sum(H is None for H in Hs)}/{len(Hs)}"); out[f"{v}/{k}/{g}"] = tr.tolist()
            cell[("rule", g)] = {x: sum(1 for r in rows if r and r["rule"] == x) for x in ("교차 일치", "점수", "거부", None)}
        for k in ("c", "d", "e", "결합"): print(f"| {v[-3:]} | {k} | {cell[(k, 'off')][0]} | {cell[(k, 'off')][1]} | {cell[(k, 'on')][0]} | {cell[(k, 'on')][1]} |")
        print(v, "판정 끔:", cell[("rule", "off")], "켬:", cell[("rule", "on")])
    json.dump(out, open(V3 + "/shift.json", "w"))
    for p in E.load_pairs():   # 참고: 사람 점이 말하는 프레임당 이동(정지 오차 ÷ 간격)
        if p["pts"] is not None:
            W = E.read(p["video"], p["fa"]).shape[1]; out.setdefault("hum" + p["video"], []).append(100 * E.point_error(np.eye(3), p["pts"]) / W / p["gap"])
    print("사람 점의 프레임당 이동(%) 중앙 [최소~최대]:", {v[-3:]: "%.2f [%.2f~%.2f] n=%d" % (np.median(out["hum" + v]), min(out["hum" + v]), max(out["hum" + v]), len(out["hum" + v])) for v in E.VIDEOS})


def bug014():
    setup("off"); a = _neigh("Video014"); setup("on"); b = _neigh("Video014")
    same = [x is not None and y is not None and x["H"] == y["H"] and x["cand"] == y["cand"] and x["rule"] == y["rule"] for x, y in zip(a, b)]
    print("Video014 이웃 쌍에서 끔과 켬의 변환·후보·판정이 완전히 같은 쌍:", sum(same), "/", len(same), " 다른 쌍 번호:", [i for i, s in enumerate(same) if not s][:20])


def keychain(v, a, b, rigid, tag, fov0, W):
    """프레임 a를 첫 키프레임으로 두고 b까지. 이동량이 KEY를 넘는 프레임만 누적에 곱하고, b는 마지막 키프레임에 직접 맞춘다. 반환 (a→b 변환 또는 None, 곱한 횟수)."""
    k, cum, ok, n = a, np.eye(3), a, 0
    for t in range(a + 1, b + 1):
        if t - ok > MO.MAX_GAP: return None, n
        H = K.accept(K.reg(v, k, t, tag), "v1")
        if H is None: continue
        ok = t; far = C.transfer_diff(H, np.eye(3), fov0, W) > KEY
        if rigid: H = MO.rigid_of(H, W)
        if t == b: return H @ cum, n + 1
        if far: cum, k, n = H @ cum, t, n + 1
    return None, n


def humans(g):
    setup(g); out = []
    for p in E.load_pairs():
        v = p["video"]; fs = K.frames(v); a, b = fs.index(p["fa"]), fs.index(p["fb"]); A = E.read(v, p["fa"]); W = A.shape[1]; fov0 = E.fov_mask(A)
        d = K.accept(K.reg(v, a, b, "hum"), "v1")
        got = {"한 번에": (d, 1), "한 번에(크기 고정)": (None if d is None else MO.rigid_of(d, W), 1), "1프레임씩": K.chain(v, a, b, 1, "v1", tag="hum")[:2],
               "키프레임(닮음)": keychain(v, a, b, False, "hum", fov0, W), "키프레임(크기 고정)": keychain(v, a, b, True, "hum", fov0, W)}
        out.append(dict(id=p["id"], video=v, gap=p["gap"], usable=p["pts"] is not None,
                        **{k: dict(err=None if (H is None or p["pts"] is None) else 100 * E.point_error(H, p["pts"]) / W, refused=H is None, n=n) for k, (H, n) in got.items()}))
        print(p["id"], "ok", flush=True)
    json.dump(out, open(f"{V3}/humans_{g}.json", "w"), ensure_ascii=False, indent=1)
    print(f"| 방식 (마스크 {g}) | 간격 5 | 간격 20 | 023만(간격 무관) | 불가 6쌍 거부 | 간격 20에서 곱한 횟수 중앙 |\n|---|---|---|---|---|---|")
    for k in ["한 번에", "한 번에(크기 고정)", "1프레임씩", "키프레임(닮음)", "키프레임(크기 고정)"]:
        def cell(sel):
            e = np.array([np.inf if r[k]["err"] is None else r[k]["err"] for r in out if r["usable"] and sel(r)])
            return f"{np.median(e):.1f} \\| {int((e <= 5).sum())}/{len(e)}"
        un = [r[k]["refused"] for r in out if not r["usable"]]
        print(f"| {k} | {cell(lambda r: r['gap'] == 5)} | {cell(lambda r: r['gap'] == 20)} | {cell(lambda r: r['video'] == 'Video023')} | {sum(un)}/{len(un)} | {np.median([r[k]['n'] for r in out if r['usable'] and r['gap'] == 20]):.0f} |")


def mosaic(v, conf):
    g, key, rigid = CONF[conf]; setup(g); MO.TAG = "mos_" + conf
    MO.run(v, "v1", key=key, rigid=rigid, name=conf, sub="_v3")


def scale(*vs):
    """vs: 영상 이름(주지 않으면 세 영상 전부). 클립 전체의 누적 크기 배율. 이웃: 수용된 이웃 쌍 변환의 크기를 전부 곱한 값(2차 진단과 같은 계산). 키프레임(닮음): 키프레임으로 놓을 때 쓴 변환의 크기를 곱한 값."""
    print("| 영상 | 이웃 이어 곱하기(끔) | 이웃(켬) | 키프레임 닮음(끔) | 키프레임 닮음(켬) | 키프레임 수(끔/켬) |\n|---|---|---|---|---|---|")
    for v in vs or E.VIDEOS:
        c = []
        for g in ("off", "on"):
            setup(g); hs = [np.hypot(r["H"][0][0], r["H"][1][0]) for r in _neigh(v) if r and r["H"] is not None]; c.append((float(np.prod(hs)), len(hs)))
        kf = []
        for g in ("off", "on"):
            setup(g); MO.TAG = "scale"; info = MO.place(v, "v1", KEY, False)[3]; hs = [d["hs"] for d in info if d["placed"] and "hs" in d]
            kf.append((float(np.prod(hs)), len(hs), sum("구간 시작" in d["why"] for d in info)))
        print(f"| {v[-3:]} | {c[0][0]:.2f} ({c[0][1]}번) | {c[1][0]:.2f} ({c[1][1]}번) | {kf[0][0]:.2f} ({kf[0][1]}번, 구간 {kf[0][2]}) | {kf[1][0]:.2f} ({kf[1][1]}번, 구간 {kf[1][2]}) | {kf[0][1]}/{kf[1][1]} |")


def dtable():
    """20구간마다 '지도에 붙은 프레임' 비율(설정 4개)과 사용자 답. 절반 이상이면 넣음."""
    names = ["v1", "mask", "key", "both"]; att = {}
    for v in E.VIDEOS:
        for n in names:
            fn = f"{E.OUT}/mosaic/{v}_v1.json" if n == "v1" else f"{E.OUT}/mosaic_v3/{v}_{n}.json"
            if not os.path.exists(fn): print(v, n, "지도 없음(돌리지 않음)"); continue
            s = json.load(open(fn))
            mp = {x["seg"]: x["mapped"] for x in s["segments"]}
            att[(v, n)] = np.array([(d["placed"] or bool(d.get("tracked"))) and mp.get(d["seg"], False) for d in s["info"]])
            why = {}
            for d in s["info"]:
                if not d["placed"] and not d.get("tracked"): why[d["why"]] = why.get(d["why"], 0) + 1
            print(v, n, "놓음", s["placed"], "따라감", s.get("tracked", 0), "건너뜀", why, "구간", [(x["first"], x["last"], x["placed"], x["mapped"]) for x in s["segments"]])
    print("| 구간 | 사용자: 지도 | 사용자: 사람이 | ① v1 | ② 마스크만 | ③ 키프레임+크기 고정 | ④ 둘 다 |\n|---|---|---|---|---|---|---|")
    cnt = np.zeros((2, 4), int); SEGS = segs()
    for i, (v, s, e, a) in enumerate(SEGS):
        fr = [att[(v, n)][s:e].mean() if (v, n) in att else None for n in names]; imp = a["human"] == "불가능"
        cnt[int(imp)] += [f is not None and ((f < 0.5) if imp else (f >= 0.5)) for f in fr]
        print(f"| {v[-3:]} {s + 1}~{e} | {a['map']} | {a['human']} | " + " | ".join("-" if f is None else f"{'넣음' if f >= 0.5 else '건너뜀'} {100 * f:.0f}%" for f in fr) + " |")
    print("| 불가능 10구간 중 건너뜀 | | | " + " | ".join(f"{x}/10" for x in cnt[1]) + " |")
    print("| 가능 10구간 중 넣음 | | | " + " | ".join(f"{x}/10" for x in cnt[0]) + " |")


def cmpfig(v, kind="vessel"):
    """D: 2차(v1)와 3차 설정의 지도를 나란히 → reg_out/v3/cmp_<영상>_<판>.jpg. 설정마다 붙은 프레임이 가장 많은 구간 하나."""
    H, cells = 720, []
    for n, lab in [("v1", "2nd: v1 neighbor chain"), ("mask", "3rd (2) glow mask"), ("key", "3rd (3) keyframe+scale=1"), ("both", "3rd (4) both")]:
        fn = f"{E.OUT}/mosaic/{v}_v1.json" if n == "v1" else f"{E.OUT}/mosaic_v3/{v}_{n}.json"
        if not os.path.exists(fn): continue
        s = json.load(open(fn)); att = {}
        for d in s["info"]:
            if d["placed"] or d.get("tracked"): att[d["seg"]] = att.get(d["seg"], 0) + 1
        x = max((x for x in s["segments"] if x["mapped"]), key=lambda x: att[x["seg"]])
        im = cv2.imread(f"{E.OUT}/mosaic{'' if n == 'v1' else '_v3'}/{v}_{n}_seg{x['seg']:02d}_{kind}.jpg")
        im = cv2.resize(im, (max(1, round(im.shape[1] * H / im.shape[0])), H), interpolation=cv2.INTER_AREA)
        im = cv2.copyMakeBorder(im, 44, 0, 0, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(im, lab, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(im, f"frames {x['first']}-{x['last']}, attached {att[x['seg']]}, keyframes/placed {x['placed']}", (4, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        cells.append(im)
    cv2.imwrite(f"{V3}/cmp_{v}_{kind}.jpg", np.hstack(cells), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
