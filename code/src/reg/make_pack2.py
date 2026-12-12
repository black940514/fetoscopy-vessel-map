# 이어 붙이기 2차 평가의 점 찍기 묶음. 규칙은 작업 문서: 화면 번호만으로 고르고 원본 화면만 쓴다.
#   python make_pack2.py dev    # 예전 영상 2개, 40·60장 간격 12쌍 (값 고르기용)
#   python make_pack2.py test   # 시험용 클립 6개, 20·40·60장 간격 54쌍 (한 번 채점용)
# 출력: /path/to/fetreg/review/pairs2/{dev,test}/pack.json 과 그림. 점 찍기 화면(공개하지 않음)이 여는 형식.
import sys, os, glob, json, shutil

ROOT = "/path/to/fetreg"
RAW = ROOT + "/raw/fetreg2021/FetReg2021_dataset"
SPLITS = dict(
    dev=dict(clip=RAW + "/Train/Train_FetReg2021_Task2_Registration/{v}_CLIP/images", videos=["Video014", "Video018"], gaps=[40, 60], n=12),
    test=dict(clip=RAW + "/Test/Test_FetReg2021_Task2_Registration/{v}/images",
              videos=["Video010", "Video012", "Video015", "Video020", "Video024", "Video025"], gaps=[20, 40, 60], n=54))
FRACS = [0.10, 0.35, 0.60]
QUESTION = ("두 사진에서 같은 지점을 4~6개 찍어 주세요. 왼쪽을 먼저 찍고 오른쪽에서 같은 곳을 찍습니다.\n"
            "혈관이 갈라지는 곳, 혈관이 꺾이는 곳처럼 위치가 분명한 곳이 좋고, 한쪽에 몰리지 않게 퍼뜨려 주세요.\n"
            "같은 곳을 찾을 수 없으면 점을 찍지 말고 아래에서 이유를 고르세요.")
OPTIONS = ["맞출 수 없음: 혈관이 안 보임", "맞출 수 없음: 흐림·빠른 움직임", "맞출 수 없음: 겹치는 곳이 없음"]


def pairs(split):
    """[(video, a, b, gap, frame_a, frame_b)]. 기준 화면 = floor(frac * n), 뒤 화면 = 기준 + gap."""
    s, out = SPLITS[split], []
    for v in s["videos"]:
        fs = sorted(glob.glob(s["clip"].format(v=v) + "/*.png"))
        for frac in FRACS:
            a = int(frac * len(fs))
            for g in s["gaps"]:
                assert a + g < len(fs), (v, a, g, len(fs))
                out.append((v, a, a + g, g, fs[a], fs[a + g]))
    return out


def main(split):
    out = f"{ROOT}/review/pairs2/{split}"
    os.makedirs(out, exist_ok=True)
    ps, tasks = pairs(split), []
    for k, (v, a, b, g, fa, fb) in enumerate(ps, 1):
        for f in (fa, fb):
            if not os.path.isfile(out + "/" + os.path.basename(f)): shutil.copyfile(f, out + "/" + os.path.basename(f))   # 원본이 읽기 전용이라 권한은 복사하지 않는다
        na, nb = os.path.basename(fa), os.path.basename(fb)
        tasks.append(dict(id=f"{v}_{a:05d}_g{g}", type="pairs", title=f"{v} 클립, {g}프레임 차이 ({k}/{len(ps)})", question=QUESTION,
                          images=[na, nb], options=OPTIONS, meta=dict(video=v, frame_a=na, frame_b=nb, gap=g, index_a=a, index_b=b)))
    json.dump(dict(name=f"fetreg_pairs2_{split}", tasks=tasks), open(f"{out}/pack.json", "w"), ensure_ascii=False, indent=1)
    want = SPLITS[split]["n"]
    assert len(tasks) == want and len({t["id"] for t in tasks}) == want
    assert all(os.path.isfile(out + "/" + i) for t in tasks for i in t["images"])
    for v in SPLITS[split]["videos"]:
        print(v, "기준 화면", sorted({t["meta"]["index_a"] for t in tasks if t["meta"]["video"] == v}), "간격", SPLITS[split]["gaps"])
    print(split, len(tasks), "쌍, 그림", len(glob.glob(out + "/*.png")), "장 ->", out)


if __name__ == "__main__":
    main(sys.argv[1])
