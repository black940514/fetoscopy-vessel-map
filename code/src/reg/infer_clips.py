# 클립의 모든 프레임에 분할 모델(last.pt)을 돌려 혈관(클래스 1) 확률 지도를 클립 원본 크기 uint8 PNG로 저장한다. 학습 없음.
#   python src/reg/infer_clips.py unet_r34_s0 dinov2_b_s0              # 검증 클립 3개 → preds/val_clips (1차)
#   python src/reg/infer_clips.py --split test unet_r34_s0 dinov2_b_s0 # 시험 클립 6개 → preds/test_clips (2차. 규칙 문서 승인 전에는 돌리지 않는다)
# 두 모델을 주면 끝에 평균(<OUT>/mean)도 만든다.
# 시험 클립은 순서가 "점 찍기 확정 → 코드 동결 → 추론 → 채점"이라, 답 파일이 없거나 결과 폴더가 이미 있으면 멈춘다.
import sys, os, glob, json, numpy as np, torch, torch.nn.functional as F
from PIL import Image
sys.path.insert(0, "/path/to/fetreg/src")
from data import to_tensor_norm, SIZE
from models import build_model

ROOT = "/path/to/fetreg"
RAW = ROOT + "/raw/fetreg2021/FetReg2021_dataset"
SPLITS = dict(
    val=dict(clip=RAW + "/Train/Train_FetReg2021_Task2_Registration/{v}_CLIP/images", videos=["Video014", "Video018", "Video023"], out=ROOT + "/preds/val_clips"),
    test=dict(clip=RAW + "/Test/Test_FetReg2021_Task2_Registration/{v}/images",
              videos=["Video010", "Video012", "Video015", "Video020", "Video024", "Video025"], out=ROOT + "/preds/test_clips"))


def main(argv):
    split = "val"
    if argv[:1] == ["--split"]: split, argv = argv[1], argv[2:]
    s, runs = SPLITS[split], argv
    CLIPS, VIDEOS, OUT = s["clip"], s["videos"], s["out"]
    for v in VIDEOS:
        if not glob.glob(CLIPS.format(v=v) + "/*.png"): raise SystemExit(f"클립 프레임이 없다: {CLIPS.format(v=v)}")
    for run in runs:
        for f in ("args.json", "last.pt"):
            if not os.path.isfile(f"{ROOT}/runs/{run}/{f}"): raise SystemExit(f"모델 파일이 없다: {ROOT}/runs/{run}/{f}")
    if split == "test":
        if not os.path.isfile(ROOT + "/review/pairs2/test/answers.json"): raise SystemExit("시험 답 파일이 없다. 점 찍기를 확정한 뒤에 돌린다(규칙 문서 5절)")
        if os.path.exists(OUT): raise SystemExit(f"{OUT}가 이미 있다. 덮어쓰지 않는다")
    torch.cuda.set_per_process_memory_fraction(3.0 / (torch.cuda.get_device_properties(0).total_memory / 2**30))
    for run in runs:
        name = json.load(open(f"{ROOT}/runs/{run}/args.json"))["model"]
        model = build_model(name)
        model.load_state_dict(torch.load(f"{ROOT}/runs/{run}/last.pt", map_location="cpu")["model"])
        model.cuda().eval()
        for v in VIDEOS:
            files = sorted(glob.glob(CLIPS.format(v=v) + "/*.png"))
            os.makedirs(f"{OUT}/{run}/{v}", exist_ok=True)
            for i in range(0, len(files), 8):
                imgs = [Image.open(f).convert("RGB") for f in files[i:i + 8]]
                x = torch.stack([to_tensor_norm(im.resize((SIZE, SIZE), Image.BILINEAR)) for im in imgs]).cuda()
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    p = model(x).float().softmax(1)[:, 1:2]
                for im, f, pi in zip(imgs, files[i:i + 8], p):
                    q = F.interpolate(pi[None], size=im.size[::-1], mode="bilinear", align_corners=False)[0, 0]
                    Image.fromarray((q.clamp(0, 1) * 255).round().byte().cpu().numpy()).save(f"{OUT}/{run}/{v}/{os.path.basename(f)}")
            print(run, v, len(files), f"peak {torch.cuda.max_memory_allocated() / 2**20:.0f}MB", flush=True)
        del model; torch.cuda.empty_cache()

    if len(runs) == 2:
        for v in VIDEOS:
            os.makedirs(f"{OUT}/mean/{v}", exist_ok=True)
            for f in sorted(os.listdir(f"{OUT}/{runs[0]}/{v}")):
                a = [np.array(Image.open(f"{OUT}/{r}/{v}/{f}")).astype(np.float32) for r in runs]
                Image.fromarray(((a[0] + a[1]) / 2).round().astype(np.uint8)).save(f"{OUT}/mean/{v}/{f}")
        print("mean done")


if __name__ == "__main__":
    main(sys.argv[1:])
