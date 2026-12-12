# 시험 세트 평가(한 번만, 작업 문서). 학습 없음. last.pt 3개 + mean(unet_r34+dinov2_b 클래스 확률 평균).
# data.py의 경로 assert는 그대로 두고, 시험용 데이터셋 클래스를 여기 따로 둔다. 전처리는 data.py 함수(to_tensor_norm, SIZE)를 그대로 쓴다.
# 사용: python src/eval_test.py check    검증 3영상: 이 파일의 데이터셋·추론과 data.ValSet + train.py 방식의 예측이 같은지 확인
#       python src/eval_test.py fetreg   시험 1: FetReg Test 6영상 658장, 4클래스
#       python src/eval_test.py tttsnet  시험 2: TTTSNet 병원 C~F 18수술 1,690장, 혈관만
# 출력: test_out/{check,fetreg,tttsnet}/ (metrics.json, stats.npz, items.json, preds/, fig/)
import json, os, sys, time
import numpy as np
import torch, torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, "/path/to/fetreg/src")
import data
from models import build_model

ROOT = data.ROOT
TEST_SEG = f"{ROOT}/raw/fetreg2021/FetReg2021_dataset/Test/Test_FetReg2021_Task1_Segmentation"
TTTS = f"{ROOT}/raw/tttsnet/TTTSNet_dataset/test"
RUNS = {"unet_r34": "unet_r34_s0", "dinov2_b": "dinov2_b_s0", "dinov3_b": "dinov3_b_s0"}
MODELS = ["unet_r34", "dinov2_b", "dinov3_b", "mean"]
CLASSES = ["bg", "vessel", "tool", "fetus"]
torch.cuda.set_per_process_memory_fraction(6.0 / (torch.cuda.get_device_properties(0).total_memory / 2**30))
dev = "cuda"


def list_items(which):
    if which == "check":
        dirs = [("val", v, f"{data.SEG}/{v}") for v in data.VAL_VIDEOS]
    elif which == "fetreg":
        dirs = [("test", v, f"{TEST_SEG}/{v}") for v in sorted(os.listdir(TEST_SEG)) if v.startswith("Video")]
    else:
        dirs = [(h, v, f"{TTTS}/{h}/{v}") for h in "CDEF" for v in sorted(os.listdir(f"{TTTS}/{h}")) if v.startswith("Video")]
    items = []
    for g, v, d in dirs:
        names = sorted(n for n in os.listdir(f"{d}/images") if not n.startswith("."))
        assert names == sorted(n for n in os.listdir(f"{d}/labels") if not n.startswith(".")), d
        items += [(g, v, n, f"{d}/images/{n}", f"{d}/labels/{n}") for n in names]
    return items


def read_label(path, which):
    lab = np.asarray(Image.open(path))
    if lab.ndim == 3:  # data.load_pairs와 같이 첫 채널
        lab = lab[..., 0]
    if which == "tttsnet":
        u = set(np.unique(lab).tolist())
        if not u <= {0, 255} and not u <= {0, 1}:
            raise ValueError(f"TTTSNet label values {sorted(u)} in {path}")
        return (lab > 0).astype(np.uint8)  # 혈관 = 1
    if lab.max() > 3:
        raise ValueError(f"label value outside 0..3 in {path}: {np.unique(lab)}")
    return lab.astype(np.uint8)


class EvalSet(Dataset):
    def __init__(self, items, which):
        self.items, self.which = items, which

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        _, _, _, ip, lp = self.items[i]
        img = Image.open(ip).convert("RGB")
        lab = read_label(lp, self.which)
        assert lab.shape == img.size[::-1], (ip, lab.shape, img.size)
        x = data.to_tensor_norm(img.resize((data.SIZE, data.SIZE), Image.BILINEAR))  # data.ValSet과 같은 전처리
        return x, torch.from_numpy(lab).long(), i


def collate(b):
    return torch.stack([z[0] for z in b]), [z[1] for z in b], [z[2] for z in b]


def load_models():
    ms = {}
    for k, r in RUNS.items():
        m = build_model(k)
        m.load_state_dict(torch.load(f"{ROOT}/runs/{r}/last.pt", map_location="cpu")["model"])
        ms[k] = m.to(dev).eval()
    return ms


@torch.no_grad()
def run(ms, ds, keep=(), save_dir=None):
    """모든 사진에 4개 모델을 돌려 사진별·클래스별 교집합/합집합/예측 픽셀/정답 픽셀 수를 모은다."""
    n, nc = len(ds), (2 if ds.which == "tttsnet" else 4)
    I, U, P = (np.zeros((n, len(MODELS), nc), np.int64) for _ in range(3))
    G = np.zeros((n, nc), np.int64)
    fwd = {k: 0.0 for k in RUNS}
    preds = {}
    dl = DataLoader(ds, 16, num_workers=4, collate_fn=collate)
    torch.cuda.reset_peak_memory_stats()
    t_all = time.perf_counter()
    for x, labs, idx in dl:
        x = x.to(dev)
        lg = {}
        for k, m in ms.items():
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with torch.autocast("cuda", torch.bfloat16):
                lg[k] = m(x)
            torch.cuda.synchronize(); fwd[k] += time.perf_counter() - t0
        for j, (lb, i) in enumerate(zip(labs, idx)):
            lb = lb.to(dev)
            size = lb.shape
            out = {k: F.interpolate(lg[k][j][None].float(), size=size, mode="bilinear", align_corners=False).argmax(1)[0]
                   for k in RUNS}  # train.py predict()와 같음
            pm = (lg["unet_r34"][j].float().softmax(0) + lg["dinov2_b"][j].float().softmax(0)) / 2  # 448에서 확률 평균
            out["mean"] = F.interpolate(pm[None], size=size, mode="bilinear", align_corners=False).argmax(1)[0]
            for c in range(nc):
                b = lb == c
                G[i, c] = b.sum().item()
                for mi, k in enumerate(MODELS):
                    a = ((out[k] == 1) == bool(c)) if ds.which == "tttsnet" else (out[k] == c)  # 시험 2: 혈관 예측만
                    I[i, mi, c] = (a & b).sum().item(); U[i, mi, c] = (a | b).sum().item(); P[i, mi, c] = a.sum().item()
            if i in keep:
                preds[i] = {k: v.cpu().numpy().astype(np.uint8) for k, v in out.items()}
            if save_dir:
                g, v, name = ds.items[i][:3]
                for k in MODELS:
                    os.makedirs(f"{save_dir}/{k}/{g}_{v}", exist_ok=True)
                    Image.fromarray(out[k].cpu().numpy().astype(np.uint8)).save(f"{save_dir}/{k}/{g}_{v}/{name}")
    wall = time.perf_counter() - t_all
    timing = {"n_images": n, "batch": 16, "wall_s_total": wall, "wall_ms_per_image_all_models": 1000 * wall / n,
              "forward_ms_per_image": {k: 1000 * t / n for k, t in fwd.items()},
              "gpu_max_allocated_mb": torch.cuda.max_memory_allocated() / 2**20,
              "gpu_max_reserved_mb": torch.cuda.max_memory_reserved() / 2**20}
    return dict(I=I, U=U, P=P, G=G), timing, preds


def safe_div(a, b, valid):
    return np.where(valid, a / np.maximum(b, 1), np.nan)


def summarize(st, items, which):
    I, U, G = st["I"], st["U"], st["G"]
    groups = list(dict.fromkeys((it[0], it[1]) for it in items))
    gidx = np.array([groups.index((it[0], it[1])) for it in items])
    res = {}
    for mi, k in enumerate(MODELS):
        r = {}
        # (a) 영상별 픽셀 합산 IoU. 두 가지 NaN 규칙: 0절 문장("정답에 없는 클래스는 그 영상에서 빠짐")과 train.py validate()(합집합 0일 때만 빠짐)
        vi = np.stack([I[gidx == g, mi].sum(0) for g in range(len(groups))])
        vu = np.stack([U[gidx == g, mi].sum(0) for g in range(len(groups))])
        vg = np.stack([G[gidx == g].sum(0) for g in range(len(groups))])
        for rule, valid in (("gt_present", vg > 0), ("union_present", vu > 0)):
            iou = safe_div(vi, vu, valid)
            with np.errstate(all="ignore"):
                cls = np.nanmean(iou, 0)
            r[f"a_{rule}"] = {"per_video": {f"{g[0]}/{g[1]}": iou[n].tolist() for n, g in enumerate(groups)},
                              "per_class": cls.tolist()}
            if which != "tttsnet":
                r[f"a_{rule}"]["fg_mean"] = float(np.nanmean(cls[1:]))
                r[f"a_{rule}"]["all_mean"] = float(np.nanmean(cls))
            else:
                r[f"a_{rule}"]["vessel_video_mean"] = float(np.nanmean(iou[:, 1]))
                hos = {}
                for h in dict.fromkeys(g[0] for g in groups):
                    sel = [n for n, g in enumerate(groups) if g[0] == h]
                    hos[h] = float(np.nanmean(iou[sel, 1]))
                r[f"a_{rule}"]["vessel_hospital_video_mean"] = hos
        # (b) 사진별 IoU, 예측과 정답 모두 없으면(합집합 0) 제외
        pi = safe_div(I[:, mi], U[:, mi], U[:, mi] > 0)
        with np.errstate(all="ignore"):
            if which != "tttsnet":
                img_all, img_fg = np.nanmean(pi, 1), np.nanmean(pi[:, 1:], 1)
                r["b"] = {"per_class_image_mean": np.nanmean(pi, 0).tolist(),
                          "with_bg_image_mean": float(np.nanmean(img_all)), "without_bg_image_mean": float(np.nanmean(img_fg)),
                          "n_images_without_bg_excluded": int(np.isnan(img_fg).sum()),
                          "per_video_without_bg": {f"{g[0]}/{g[1]}": float(np.nanmean(img_fg[gidx == n])) for n, g in enumerate(groups)},
                          "per_video_with_bg": {f"{g[0]}/{g[1]}": float(np.nanmean(img_all[gidx == n])) for n, g in enumerate(groups)}}
            else:
                v = pi[:, 1]
                r["b"] = {"vessel_image_mean": float(np.nanmean(v)), "n_images_excluded": int(np.isnan(v).sum()),
                          "vessel_hospital_image_mean": {h: float(np.nanmean(v[[it[0] == h for it in items]]))
                                                         for h in dict.fromkeys(g[0] for g in groups)},
                          "per_video_image_mean": {f"{g[0]}/{g[1]}": float(np.nanmean(v[gidx == n])) for n, g in enumerate(groups)}}
        res[k] = r
    return res


def pick_examples(items, which):
    """그림용: 영상(시험 2는 병원) 안에서 (영상, 파일 이름) 순으로 정렬해 1/3, 2/3 지점. 결과를 보고 고르지 않는다."""
    key = (lambda it: it[0]) if which == "tttsnet" else (lambda it: (it[0], it[1]))
    out = []
    for g in dict.fromkeys(key(it) for it in items):
        idx = sorted((i for i, it in enumerate(items) if key(it) == g), key=lambda i: (items[i][1], items[i][2]))
        out += [idx[len(idx) // 3], idx[2 * len(idx) // 3]]
    return out


def save_figs(ds, preds, picks, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    for i in picks:
        g, v, name, ip, lp = ds.items[i]
        img = np.asarray(Image.open(ip).convert("RGB"))
        lab = read_label(lp, ds.which)
        panels = [img, data.colorize(lab), data.colorize(preds[i]["dinov3_b"]), data.colorize(preds[i]["mean"])]
        titles = ["image", "label" + (" (TTTSNet vessel)" if ds.which == "tttsnet" else ""), "dinov3_b", "mean(unet+dinov2)"]
        h = img.shape[0]
        s = min(1.0, 360 / h)
        row = []
        for p, t in zip(panels, titles):
            im = Image.fromarray(p).resize((max(1, round(p.shape[1] * s)), max(1, round(h * s))), Image.NEAREST)
            ImageDraw.Draw(im).text((4, 4), t, fill=(255, 255, 0))
            row.append(np.asarray(im))
        Image.fromarray(np.concatenate(row, 1)).save(f"{fig_dir}/{g}_{v}_{os.path.splitext(name)[0]}.jpg", quality=92)


def check_against_valset(ms, my_preds):
    """data.ValSet + train.py predict()로 단일 모델 예측을 다시 만들어 이 파일의 예측과 픽셀 단위로 비교."""
    vs = data.ValSet(data.VAL_VIDEOS)
    dl = DataLoader(vs, 16, num_workers=4, collate_fn=data.val_collate)
    diff = {k: [0, 0, 0] for k in RUNS}  # 다른 픽셀, 전체 픽셀, 완전히 같은 사진 수
    i = 0
    with torch.no_grad():
        for x, labs, _ in dl:
            for k, m in ms.items():
                with torch.autocast("cuda", torch.bfloat16):
                    lg = m(x.to(dev))
                for j, lb in enumerate(labs):
                    p = F.interpolate(lg[j][None].float(), size=lb.shape, mode="bilinear", align_corners=False).argmax(1)[0]
                    d = int((p.cpu().numpy().astype(np.uint8) != my_preds[i + j][k]).sum())
                    diff[k][0] += d; diff[k][1] += lb.numel(); diff[k][2] += int(d == 0)
            i += len(labs)
    return {k: {"diff_pixels": a, "total_pixels": b, "identical_images": c, "n_images": i} for k, (a, b, c) in diff.items()}


if __name__ == "__main__":
    which = sys.argv[1]
    assert which in ("check", "fetreg", "tttsnet")
    # 선택 인자(2026-12-06 추가, 시드 흔들림 측정용). 주지 않으면 기존 동작과 같다.
    #   --run 모델=실행이름   RUNS의 체크포인트를 바꾼다(예: --run unet_r34=unet_r34_s1). 채점 방식은 그대로.
    #   --out-root 경로       출력 위치(기본 test_out). 기존 test_out을 덮어쓰지 않으려고 쓴다.
    out_root, rest = f"{ROOT}/test_out", sys.argv[2:]
    while rest:
        flag, val, rest = rest[0], rest[1], rest[2:]
        if flag == "--run":
            k, r = val.split("=")
            assert k in RUNS and os.path.isfile(f"{ROOT}/runs/{r}/last.pt"), val
            RUNS[k] = r
        elif flag == "--out-root":
            out_root = val
        else:
            raise SystemExit(f"unknown argument {flag}")
    out = f"{out_root}/{which}"
    print("RUNS", RUNS, "out", out, flush=True)
    os.makedirs(out, exist_ok=True)
    items = list_items(which)
    expect = {"check": 310, "fetreg": 658, "tttsnet": 1690}[which]
    assert len(items) == expect, len(items)
    ds = EvalSet(items, which)
    t0 = time.strftime("%Y-%m-%d %H:%M:%S")
    ms = load_models()
    picks = [] if which == "check" else pick_examples(items, which)
    keep = set(range(len(items))) if which == "check" else set(picks)
    st, timing, preds = run(ms, ds, keep=keep, save_dir=None if which == "check" else f"{out}/preds")
    res = {"started": t0, "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "timing": timing,
           "n_videos": len(dict.fromkeys((it[0], it[1]) for it in items)), "runs": dict(RUNS), "metrics": summarize(st, items, which)}
    if which == "check":
        res["equivalence"] = check_against_valset(ms, preds)
        res["val_log_last_epoch"] = {}
        for k, r in RUNS.items():
            last = json.loads(open(f"{ROOT}/runs/{r}/log.jsonl").read().strip().splitlines()[-1])
            res["val_log_last_epoch"][k] = {"epoch": last["epoch"], "miou_fg": last["miou_fg"], "per_class": last["iou_mean_per_class"],
                                            "per_video": last["iou_per_video"]}
    else:
        save_figs(ds, preds, picks, f"{out}/fig")
        res["fig_picks"] = [list(items[i][:3]) for i in picks]
    np.savez_compressed(f"{out}/stats.npz", **st)
    json.dump([list(it[:3]) for it in items], open(f"{out}/items.json", "w"))
    json.dump(res, open(f"{out}/metrics.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in res if k != "metrics"}, indent=1))
    print("done", which)
