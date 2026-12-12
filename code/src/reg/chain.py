# 2차: 프레임 쌍 결합 결과의 캐시와 이웃 프레임 누적.
#   python chain.py pre <영상> <시작> <끝> <작업자 번호>   # (t, t+1) 쌍을 미리 계산 → reg_out/pair_cache/<영상>.<번호>.jsonl
#   python chain.py humans                                   # 사람 점 쌍에서 "한 번에" 대 "이어 곱하기" 비교 → reg_out/chain_humans.json
import sys, os, glob, json, time, numpy as np, cv2
import eval_pairs as E, combine as C

CACHE = E.OUT + "/pair_cache"
READ = []      # 3차: 읽기만 하는 캐시 폴더(2차 캐시를 덮어쓰지 않고 다시 쓰기 위해)
GLOW = False   # 3차: 켜면 붉은 빛 영역을 빼고 맞춘다. 켤 때는 CACHE도 다른 폴더로 바꿔야 한다(v3.py가 한다)
_frames, _mem, _out = {}, {}, {}


def use_run(name, read=()):
    """새 쌍은 reg_out/pair_cache_runs/<name>/에만 적고, read에 준 폴더는 읽기만 한다. 실행 이름이 다르면 캐시가 섞이지 않는다."""
    global CACHE, READ
    CACHE, READ = f"{E.OUT}/pair_cache_runs/{name}", list(read)
    _mem.clear(); _frames.clear()
    for f in _out.values(): f.close()
    _out.clear()
    return CACHE


def frames(v):
    if v not in _frames:
        _frames[v] = [os.path.basename(f) for f in sorted(glob.glob(E.CLIP.format(v=v) + "/*.png"))]
    return _frames[v]


def load_cache(v):
    if v not in _mem:
        _mem[v] = {}
        for f in sorted(sum((glob.glob(f"{d}/{v}.*.jsonl") for d in [*READ, CACHE]), [])):
            for line in open(f):
                r = json.loads(line); _mem[v][(r["i"], r["j"])] = r
    return _mem[v]


def reg(v, i, j, tag="x"):
    """프레임 i → j(0부터 세는 번호)의 결합 결과. dict(H 또는 None, rule, pick, cand={방법: H}, ...). 캐시에 없으면 계산해 적는다."""
    mem = load_cache(v)
    if (i, j) not in mem:
        fs = frames(v)
        A, B = E.read(v, fs[i]), E.read(v, fs[j])
        info = dict(video=v, fa=fs[i], fb=fs[j], diag={}, glow=GLOW)
        t = time.time()
        H = C.combine(A, B, info)
        d = info["diag"]
        r = dict(i=i, j=j, H=None if H is None else H.tolist(), rule=d.get("rule"), pick=d.get("pick"), frac=d["frac"],
                 cand={k: h.tolist() for k, h in d.get("cand", {}).items()}, scores=d.get("scores"), D=d.get("D"), t=time.time() - t,
                 tt=[d.get("t_c"), d.get("t_d"), d.get("t_e"), d.get("t_select")])
        os.makedirs(CACHE, exist_ok=True)
        if (v, tag) not in _out: _out[(v, tag)] = open(f"{CACHE}/{v}.{tag}.jsonl", "a")
        _out[(v, tag)].write(json.dumps(r) + "\n"); _out[(v, tag)].flush()
        mem[(i, j)] = r
    return mem[(i, j)]


def accept(r, policy):
    """policy: v1(규칙 그대로) | strict(교차 일치만) | c, d, e(한 방법만, 거부 없음)."""
    if policy == "v1": H = r["H"]
    elif policy == "strict": H = r["H"] if r["rule"] == "교차 일치" else None
    else: H = r["cand"].get(policy)
    return None if H is None else np.array(H)


def chain(v, a, b, step, policy, max_gap=20, tag="x"):
    """a에서 b까지 step 간격으로, 마지막으로 맞춘 프레임에 다음 프레임을 맞춰 가며 이어 곱한다. 못 맞춘 프레임은 건너뛴다.
    반환 (a→b 변환 또는 None, 시도한 프레임 수, 건너뛴 프레임 수)."""
    last, cum, tried, skipped = a, np.eye(3), 0, 0
    for t in range(a + step, b + 1, step):
        if t - last > max_gap: return None, tried, skipped
        H = accept(reg(v, last, t, tag), policy); tried += 1
        if H is None: skipped += 1; continue
        cum, last = H @ cum, t
    return (cum if last == b else None), tried, skipped


if __name__ == "__main__":
    if sys.argv[1] == "pre":
        v, s, e, w = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
        for i in range(s, min(e, len(frames(v)) - 1)):
            reg(v, i, i + 1, "pre" + w)
        print("done", v, s, e, flush=True)
    else:
        pairs = E.load_pairs(); out = []
        for p in pairs:
            v = p["video"]; a, b = frames(v).index(p["fa"]), frames(v).index(p["fb"]); W = E.read(v, p["fa"]).shape[1]
            row = dict(id=p["id"], video=v, gap=p["gap"], usable=p["pts"] is not None)
            for pol in ["v1", "strict", "c", "d", "e"]:
                todo = {"direct": lambda: (accept(reg(v, a, b, "hum"), pol), 1, 0), "chain1": lambda: chain(v, a, b, 1, pol, tag="hum")}
                if p["gap"] == 20: todo["chain5"] = lambda: chain(v, a, b, 5, pol, tag="hum")
                for name, fn in todo.items():
                    H, tried, skipped = fn()
                    row[f"{pol}/{name}"] = dict(err=None if (H is None or p["pts"] is None) else 100 * E.point_error(H, p["pts"]) / W,
                                                refused=H is None, tried=tried, skipped=skipped)
            out.append(row); print(p["id"], "ok", flush=True)
        json.dump(out, open(E.OUT + "/chain_humans.json", "w"), indent=1)
        for sel, lab in [(lambda r: True, "전체"), (lambda r: r["gap"] == 5, "간격 5"), (lambda r: r["gap"] == 20, "간격 20")]:
            print("##", lab)
            for key in sorted({k for r in out for k in r if "/" in k}):
                us = [r[key] for r in out if r["usable"] and sel(r) and key in r]
                un = [r[key] for r in out if not r["usable"] and sel(r) and key in r]
                if not us: continue
                e = np.array([np.inf if x["err"] is None else x["err"] for x in us])
                print(f"{key:16s} n={len(e)} 중앙={np.median(e):.1f} ≤3={int((e<=3).sum())} ≤5={int((e<=5).sum())} 거부={sum(x['refused'] for x in us)} "
                      f"건너뜀={sum(x['skipped'] for x in us)}/{sum(x['tried'] for x in us)} 불가쌍 거부={sum(x['refused'] for x in un)}/{len(un)}")
