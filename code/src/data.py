import json, os, random, sys
import numpy as np
from PIL import Image, ImageFilter
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T

ROOT = "/path/to/fetreg"
SEG = f"{ROOT}/raw/fetreg2021/FetReg2021_dataset/Train/Train_FetReg2021_Task1_Segmentation"
FORBIDDEN = ("/Test/", "tttsnet", "placenta2020")
VAL_VIDEOS = ["Video014", "Video018", "Video023"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SIZE = 448
IGNORE = 255
CLASS_COLORS = np.array([[0, 0, 0], [220, 40, 40], [40, 200, 40], [60, 90, 240]], dtype=np.uint8)


def check_path(p):
    for s in FORBIDDEN:
        assert s not in p, f"forbidden path: {p}"
    return p


def get_splits():
    videos = sorted(v for v in os.listdir(check_path(SEG)) if v.startswith("Video"))
    assert len(videos) == 18, videos
    assert all(v in videos for v in VAL_VIDEOS)
    train = [v for v in videos if v not in VAL_VIDEOS]
    count = lambda vs: {v: len(os.listdir(check_path(f"{SEG}/{v}/images"))) for v in vs}
    tc, vc = count(train), count(VAL_VIDEOS)
    assert len(train) == 15 and sum(tc.values()) == 1750, sum(tc.values())
    assert sum(vc.values()) == 310, sum(vc.values())
    assert not set(train) & set(VAL_VIDEOS)
    return train, VAL_VIDEOS, tc, vc


def load_pairs(videos):
    items = []
    for v in videos:
        names = sorted(os.listdir(check_path(f"{SEG}/{v}/images")))
        assert names == sorted(os.listdir(check_path(f"{SEG}/{v}/labels"))), v
        for n in names:
            img = Image.open(check_path(f"{SEG}/{v}/images/{n}")).convert("RGB")
            lab = np.asarray(Image.open(check_path(f"{SEG}/{v}/labels/{n}")))
            if lab.ndim == 3:  # 라벨이 RGB로 저장된 경우를 대비해 첫 채널 사용(inspect_data.py와 동일)
                lab = lab[..., 0]
            if lab.max() > 3:
                raise ValueError(f"label value outside 0..3 in {v}/{n}: {np.unique(lab)}")
            assert lab.shape == img.size[::-1], (v, n)
            items.append((v, n, img, Image.fromarray(lab.astype(np.uint8), mode="L")))
    return items


def to_tensor_norm(img):
    return T.functional.normalize(T.functional.to_tensor(img), MEAN, STD)


class TrainSet(Dataset):
    def __init__(self, videos, blur_p=0.3):  # blur_p: 흐림 증강 확률(2026-12-06 추가, 기본 0.3 = 기존 동작)
        self.items = load_pairs(videos)
        self.jitter = T.ColorJitter(0.3, 0.3, 0.3, 0.05)
        self.blur_p = blur_p

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        _, _, img, lab = self.items[i]
        w, h = img.size
        area = random.uniform(0.5, 1.0) * w * h
        ratio = np.exp(random.uniform(np.log(3 / 4), np.log(4 / 3)))
        cw = min(w, int(round((area * ratio) ** 0.5)))
        ch = min(h, int(round((area / ratio) ** 0.5)))
        x, y = random.randint(0, w - cw), random.randint(0, h - ch)
        box = (x, y, x + cw, y + ch)
        img = img.crop(box).resize((SIZE, SIZE), Image.BILINEAR)
        lab = lab.crop(box).resize((SIZE, SIZE), Image.NEAREST)
        img = self.jitter(img)
        if random.random() < self.blur_p:
            img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 2.0)))
        if random.random() < 0.5:  # 회전 확률은 명세에 없어 0.5로 둠
            a = random.uniform(0, 360)
            img = img.rotate(a, Image.BILINEAR, fillcolor=(0, 0, 0))
            lab = lab.rotate(a, Image.NEAREST, fillcolor=IGNORE)
        if random.random() < 0.5:
            img, lab = img.transpose(Image.FLIP_LEFT_RIGHT), lab.transpose(Image.FLIP_LEFT_RIGHT)
        if random.random() < 0.5:
            img, lab = img.transpose(Image.FLIP_TOP_BOTTOM), lab.transpose(Image.FLIP_TOP_BOTTOM)
        return to_tensor_norm(img), torch.from_numpy(np.array(lab)).long()


class ValSet(Dataset):
    def __init__(self, videos):
        self.items = load_pairs(videos)
        self.videos = list(videos)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        v, _, img, lab = self.items[i]
        x = to_tensor_norm(img.resize((SIZE, SIZE), Image.BILINEAR))
        return x, torch.from_numpy(np.array(lab)).long(), self.videos.index(v)


def val_collate(b):
    return torch.stack([x[0] for x in b]), [x[1] for x in b], [x[2] for x in b]


def denorm(x):
    m, s = torch.tensor(MEAN)[:, None, None], torch.tensor(STD)[:, None, None]
    return ((x * s + m).clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()


def colorize(lab):
    out = np.zeros(lab.shape + (3,), np.uint8)
    for c in range(4):
        out[lab == c] = CLASS_COLORS[c]
    out[lab == IGNORE] = (128, 128, 128)
    return out


if __name__ == "__main__":
    train, val, tc, vc = get_splits()
    print("train", sum(tc.values()), tc)
    print("val", sum(vc.values()), vc)
    json.dump({"train_videos": tc, "val_videos": vc, "n_train": sum(tc.values()), "n_val": sum(vc.values())},
              open(f"{ROOT}/meta/splits.json", "w"), indent=1)
    for bad in ("/x/Test/y", "/a/tttsnet/b", "/a/placenta2020/b"):
        try:
            check_path(bad)
        except AssertionError:
            continue
        raise SystemExit("forbidden-path assert not working")
    ds = TrainSet(train)
    vals = np.concatenate([np.unique(np.asarray(it[3])) for it in ds.items])
    print("train label values:", np.unique(vals).tolist())
    vs = ValSet(val)
    print("val label values:", np.unique(np.concatenate([np.unique(np.asarray(it[3])) for it in vs.items])).tolist())
    os.makedirs(f"{ROOT}/meta/aug_check", exist_ok=True)
    random.seed(1); torch.manual_seed(1)
    for k, i in enumerate([0, 500, 1000, 1500]):
        x, y = ds[i]
        im, lb = denorm(x), colorize(y.numpy())
        ov = (0.5 * im + 0.5 * lb).astype(np.uint8)
        Image.fromarray(np.concatenate([im, lb, ov], 1)).save(f"{ROOT}/meta/aug_check/aug_{k}.png")
    print("ok")
