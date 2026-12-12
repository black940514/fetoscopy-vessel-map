import argparse, json, math, os, random, time
import numpy as np
import torch, torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
import data
from models import build_model, param_groups

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, choices=["unet_r34", "dinov2_b", "dinov3_b"])
p.add_argument("--seed", type=int, default=0)
p.add_argument("--epochs", type=int, default=80)
p.add_argument("--bs", type=int, default=16)
p.add_argument("--warmup", type=int, default=3)
p.add_argument("--workers", type=int, default=8)
p.add_argument("--train-videos", default=None)
p.add_argument("--run-name", default=None)
p.add_argument("--val-every", type=int, default=1)  # N 에포크마다 검증. 마지막 에포크는 항상 검증
p.add_argument("--blur-p", type=float, default=0.3)  # 흐림 증강 확률(2026-12-06 추가, 기본 0.3 = 기존 동작)
args = p.parse_args()
assert args.workers <= 8

random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
torch.cuda.set_per_process_memory_fraction(13 / 97.9)
dev = "cuda"
run = f"{data.ROOT}/runs/{args.run_name or f'{args.model}_s{args.seed}'}"
os.makedirs(run, exist_ok=True)
json.dump(vars(args), open(f"{run}/args.json", "w"), indent=1)

all_train, val_videos, _, _ = data.get_splits()
train_videos = args.train_videos.split(",") if args.train_videos else all_train
assert set(train_videos) <= set(all_train), "학습 영상에 검증 영상이나 없는 영상이 있음"
train_set, val_set = data.TrainSet(train_videos, blur_p=args.blur_p), data.ValSet(val_videos)
seed_worker = lambda i: np.random.seed(args.seed * 1000 + i)
train_dl = DataLoader(train_set, args.bs, shuffle=True, drop_last=True, num_workers=args.workers, pin_memory=True,
                      persistent_workers=True, worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(args.seed))
val_dl = DataLoader(val_set, 16, num_workers=4, collate_fn=data.val_collate)

model = build_model(args.model).to(dev)
n_params = sum(q.numel() for q in model.parameters())
opt = torch.optim.AdamW(param_groups(model, args.model), weight_decay=0.01)
base_lrs = [g["lr"] for g in opt.param_groups]
total, warm = args.epochs * len(train_dl), args.warmup * len(train_dl)


def set_lr(step):
    f = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
    for g, b in zip(opt.param_groups, base_lrs):
        g["lr"] = b * f


def loss_fn(logits, y):
    ce = F.cross_entropy(logits, y, ignore_index=data.IGNORE)
    valid = (y != data.IGNORE)
    prob = logits.softmax(1) * valid[:, None]
    onehot = F.one_hot(y.clamp(max=3), 4).permute(0, 3, 1, 2) * valid[:, None]
    inter = (prob * onehot).sum((0, 2, 3))[1:]
    dice = 1 - (2 * inter + 1) / (prob.sum((0, 2, 3))[1:] + onehot.sum((0, 2, 3))[1:] + 1)
    return ce + dice.mean()


@torch.no_grad()
def predict(x, sizes):
    with torch.autocast("cuda", torch.bfloat16):
        lg = model(x.to(dev))
    return [F.interpolate(l[None].float(), size=s, mode="bilinear", align_corners=False).argmax(1)[0]
            for l, s in zip(lg, sizes)]


@torch.no_grad()
def validate():
    model.eval()
    nv = len(val_videos)
    inter, union = np.zeros((nv, 4)), np.zeros((nv, 4))
    for x, labs, vids in val_dl:
        preds = predict(x, [l.shape for l in labs])
        for pr, lb, v in zip(preds, labs, vids):
            lb = lb.to(dev)
            for c in range(4):
                a, b = pr == c, lb == c
                inter[v, c] += (a & b).sum().item(); union[v, c] += (a | b).sum().item()
    iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
    cls = np.nanmean(iou, 0)
    return {"iou_per_video": {v: iou[i].tolist() for i, v in enumerate(val_videos)}, "iou_mean_per_class": cls.tolist(),
            "miou_fg": float(np.nanmean(cls[1:])), "miou_all": float(np.nanmean(cls))}


best, best_rec, step, t_start = -1.0, None, 0, time.time()
for ep in range(1, args.epochs + 1):
    model.train(); t0 = time.time(); tl = 0.0
    for x, y in train_dl:
        set_lr(step); step += 1
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast("cuda", torch.bfloat16):
            lg = model(x)
        loss = loss_fn(lg.float(), y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        tl += loss.item()
    do_val = ep % args.val_every == 0 or ep == args.epochs
    rec = {"epoch": ep, "train_loss": tl / len(train_dl), "lr": [g["lr"] for g in opt.param_groups],
           **(validate() if do_val else {}),
           "epoch_time_s": time.time() - t0, "gpu_max_mem_mb": torch.cuda.max_memory_allocated() / 2**20,
           "gpu_max_reserved_mb": torch.cuda.max_memory_reserved() / 2**20}
    open(f"{run}/log.jsonl", "a").write(json.dumps(rec) + "\n")
    print(f"ep {ep} loss {rec['train_loss']:.4f} miou_fg {rec.get('miou_fg', float('nan')):.4f} t {rec['epoch_time_s']:.1f}s mem {rec['gpu_max_mem_mb']:.0f}MB", flush=True)
    torch.save({"model": model.state_dict(), "epoch": ep}, f"{run}/last.pt")
    if do_val and rec["miou_fg"] > best:
        best, best_rec = rec["miou_fg"], rec
        torch.save({"model": model.state_dict(), "epoch": ep, "metrics": rec}, f"{run}/best.pt")
train_time = time.time() - t_start

model.load_state_dict(torch.load(f"{run}/best.pt")["model"]); model.eval()
os.makedirs(f"{run}/val_preds", exist_ok=True)
for v in val_videos:
    idx = [i for i, it in enumerate(val_set.items) if it[0] == v]
    for k in np.linspace(0, len(idx) - 1, 8).round().astype(int):
        v_, name, img, lab = val_set.items[idx[k]]
        x, lb, _ = val_set[idx[k]]
        pred = predict(x[None], [lb.shape])[0].cpu().numpy()
        row = np.concatenate([np.asarray(img), data.colorize(lb.numpy()), data.colorize(pred)], 1)
        Image.fromarray(row).save(f"{run}/val_preds/{v_}_{name}")
json.dump({"best_epoch": best_rec["epoch"], "best_metrics": best_rec, "last_epoch": rec["epoch"], "last_metrics": rec,
           "total_steps": step, "steps_per_epoch": len(train_dl), "n_train": len(train_set), "train_time_s": train_time,
           "gpu_max_mem_mb": torch.cuda.max_memory_allocated() / 2**20, "n_params": n_params},
          open(f"{run}/summary.json", "w"), indent=1)
