"""본 장 나머지 그림: 쪽 3·5·6·8·9·10·11·12·14와 정합 사진 예시 p13b(포트폴리오 쪽 11) (쪽 15는 표라서 그림이 없다).

색·표식·글꼴·저장은 style, 숫자는 ledger에서만 가져온다. 새 계산·새 실행 없음.
재료: results/fm/fm_out/fig_Video014_073.jpg, results/reg3/cmp_Video01{4,8}_vessel.jpg,
      results/reg/Video023_v1_seg01_vessel.jpg, 프레임 쌍과 직접 찍은 점(공개하지 않음),
      results/reg_examples/(정합 사진 예시, code/src/reg/fig_examples.py).
"""
import json

import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

import ledger as L
import style as S

PURPLE = S.MODELS["mean"]["color"]
PAIR_ID = "Video014_00057_g20"  # 대응점 예시로 쓰는 쌍(점 6개)


# ---------------------------------------------------------------- 사진 재료
def _fm_cell(row, col):
    """FM 비교 그림(360픽셀 칸이 4 x 3)의 한 칸. 위쪽 영문 글자 줄(26픽셀)은 잘라 낸다."""
    a = np.asarray(Image.open(S.ROOT / "results" / "fm" / "fm_out" / "fig_Video014_073.jpg").convert("RGB"))
    return a[row * 360 + 26:(row + 1) * 360, col * 360:(col + 1) * 360]


def _panels(path):
    """흰 줄로 나뉜 지도 그림을 칸별로 자른다. 흰 머리띠(영문 글자)는 잘라 낸다."""
    a = np.asarray(Image.open(path).convert("RGB"))
    g = a.mean(axis=2)
    dark = g[g.shape[0] // 2:].mean(axis=0) < 128
    e = np.flatnonzero(np.diff(np.r_[0, dark.astype(int), 0]))
    out = []
    for x0, x1 in zip(e[::2], e[1::2]):
        if x1 - x0 < 100:
            continue
        head = np.flatnonzero(g[:80, x0:x1].mean(axis=1) >= 128)
        out.append(a[(int(head.max()) + 3 if len(head) else 0):, x0 + 2:x1 - 2])
    return out


def _pair(fig, x, y, size, gap, small=False):
    """프레임 쌍 하나와 사람이 직접 찍은 대응점(같은 번호 = 같은 곳). 점 좌표는 답안 파일 그대로."""
    pack = S.ROOT / "tools" / "packs"
    task = next(t for t in json.loads((pack / "pairs" / "pack.json").read_text())["tasks"] if t["id"] == PAIR_ID)
    pts = json.loads((pack / "answers" / "pairs_v1_answers.json").read_text())["answers"][PAIR_ID]["points"]
    for i, name in enumerate(task["images"]):
        a = S.inset_mm(fig, x + i * (size + gap), y, size, size)
        im = Image.open(pack / "pairs" / name).convert("RGB")
        a.imshow(im, interpolation="antialiased")
        for j, p in enumerate(pts):
            px, py = p[2 * i], p[2 * i + 1]
            a.scatter(px, py, s=22 if small else 150, color=S.ACCENT, edgecolor="white",
                      linewidth=0.6 if small else 1.3, zorder=3)
            if not small:
                a.text(px, py - 2, str(j + 1), ha="center", va="center", fontsize=S.FS_MIN, color="white",
                       zorder=4, **S.BOLD)
        a.set_xlim(0, im.size[0])
        a.set_ylim(im.size[1], 0)
        a.axis("off")
    return task["meta"]["gap"], len(pts)


def _source(ax, lines, y0=2.2):
    for i, t in enumerate(reversed(lines)):
        ax.text(0.4, y0 + i * 3.1, t, fontsize=S.FS_SRC, va="center", color=S.SUB)


# ---------------------------------------------------------------- 쪽 5 검증 점 그림
def p05_val_models():
    """네 모델이 검증에서 0.65~0.68에 모여 있다. 가로축 0.50~0.95(쪽 7과 같은 범위)."""
    fig, ax = S.canvas(S.FULL_W, 80.0)
    a = S.inset_mm(fig, 40.0, 25.0, 58.0, 43.0)
    vals = L.VESSEL["val"]
    lo, hi = min(vals.values()), max(vals.values())
    a.axvspan(lo, hi, color="#ECECEC", zorder=1)
    for i, k in enumerate(S.MODEL_ORDER):
        y = len(S.MODEL_ORDER) - 1 - i
        S.model_scatter(a, vals[k], y, k, size=70)
        a.text(vals[k] + 0.022, y, f"{L.half_up(vals[k])}", va="center", fontsize=S.FS_LABEL)
    a.text((lo + hi) / 2, 3.62, L.rng(vals.values()), ha="center", va="bottom", fontsize=S.FS_STRONG, **S.BOLD)
    a.set_yticks(range(4))
    a.set_yticklabels([S.MODELS[k]["name"].replace("(", "\n(") for k in reversed(S.MODEL_ORDER)], linespacing=1.15)
    a.set_ylim(-0.6, 4.25)
    a.set_xlim(0.50, 0.95)
    a.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
    a.set_xticklabels(["0.50", "0.60", "0.70", "0.80", "0.90"])
    a.set_xlabel("검증에서의 혈관 겹침(IoU)")
    S.clean_axes(a, grid="x")
    a.tick_params(axis="y", length=0)
    S.mark_axis_break(a, axis="x")
    ax.text(40.0, 9.2, "가로축은 0.50부터  ·  모두 한 번 학습한 값(다시 학습한 범위는 뒤에서)", fontsize=S.FS_MIN,
            color=S.SUB, va="center")
    cells = [("원본", (0, 0)), ("정답", (0, 1)), ("우리 예측", (0, 2))]
    cw = 24.0
    ch = cw * 334 / 360
    for i, (name, rc) in enumerate(cells):
        x = 104.0 + i * (cw + 2.0)
        c = S.inset_mm(fig, x, 40.0, cw, ch)
        c.imshow(_fm_cell(*rc), interpolation="antialiased")
        c.axis("off")
        ax.text(x + 0.2, 40.0 + ch + 1.4, name, fontsize=S.FS_LABEL, va="bottom", **S.BOLD)
    ax.text(104.0, 35.6, "검증 영상의 한 장 · 초록 = 혈관으로 칠한 곳", fontsize=S.FS_MIN, color=S.SUB, va="center")
    ax.text(104.0, 31.0, "우리 예측 = 두 모델 평균", fontsize=S.FS_MIN, color=S.SUB, va="center")
    _source(ax, [f"사진: {S.SRC_FETREG}"])
    S.save(fig, "p05_val_models")


# ---------------------------------------------------------------- 쪽 6 천장 막대
def p06_ceiling():
    """경계만 빼도 오르고, 사람(두 기관)끼리도 1이 아니다. 막대는 0부터, 세로축 0~1."""
    fig, ax = S.canvas(S.FULL_W, 84.0)
    a = S.inset_mm(fig, 22.0, 22.0, 150.0, 54.0)
    B = L.BOUNDARY
    bars = [  # 높이, 범위(없으면 None), 값 글자, 범위 이름, 막대 이름, 강조
        (L.mid(B["plain"].values()), tuple(B["plain"].values()), f"{L.half_up(L.mid(B['plain'].values()))}",
         "모델 둘", "그대로 채점", False),
        (L.mid(B["no_edge"].values()), tuple(B["no_edge"].values()), L.rng(B["no_edge"].values()),
         "모델 둘", "경계 2픽셀을 빼면", True),
        (L.LABEL_AGREEMENT, L.LABEL_AGREEMENT_PER_VIDEO, f"{L.half_up(L.LABEL_AGREEMENT)}",
         f"영상별 {L.rng(L.LABEL_AGREEMENT_PER_VIDEO)}", "두 기관이 따로 그린\n정답끼리", False),
    ]
    for i, (h, r, txt, rname, name, strong) in enumerate(bars):
        a.bar(i, h, 0.5, fc=S.ACCENT if strong else S.GRAY_FILL, ec="none", zorder=3)
        a.plot([i, i], r, color=S.INK if not strong else "black", lw=1.4, zorder=5)
        for v in r:
            a.plot([i - 0.05, i + 0.05], [v, v], color=S.INK, lw=1.4, zorder=5)
        a.text(i + 0.09 if i == 2 else i + 0.29, max(r) + 0.012 if i == 2 else (r[0] + r[1]) / 2, rname, fontsize=S.FS_MIN, color=S.SUB,  # 막대 밖에 둔다
               va="bottom" if i == 2 else "center", ha="left", zorder=6,
               bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.85))
        a.text(i - 0.31, h, txt, ha="right", va="center", fontsize=S.FS_STRONG, **S.BOLD)
        a.text(i, -0.045, name, ha="center", va="top", fontsize=S.FS_LABEL, linespacing=1.2,
               **(S.BOLD if strong else {}))
    a.set_xlim(-0.75, 2.75)
    a.set_ylim(0, 1)
    a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a.set_yticklabels(["0", "0.20", "0.40", "0.60", "0.80", "1.00"])
    a.set_xticks([])
    a.set_ylabel("혈관 겹침(IoU)")
    S.clean_axes(a)
    ax.text(22.0, 3.6, "세로 선 = 범위(최솟값~최댓값)  ·  앞의 두 막대는 검증 세트, 셋째는 병원 A·B의 같은 사진",
            fontsize=S.FS_MIN, color=S.SUB, va="center")
    S.save(fig, "p06_ceiling")


# ---------------------------------------------------------------- 쪽 8 예상 대 결과
def p08_forecast():
    """결과(점)가 예상(옅은 막대) 밖에 있다. 줄마다 눈금이 다른 세 묶음."""
    fig, ax = S.canvas(S.FULL_W, 90.0)
    F = L.FORECAST
    XL, XA, WA, XV = 62.0, 66.0, 84.0, 157.0
    blocks = [  # 축 아래 y, 높이, 가로 범위, 눈금, 줄(장부 키, 이름, 모델 키)
        (74.5, 7.0, (-0.10, 0.10), [(-0.1, "0.10 낮음"), (0, "같음"), (0.1, "0.10 높음")],
         [("gap", "새 수술 점수와 검증 점수의 차이", None)]),
        (41.0, 25.0, (0.40, 0.85), [(v, f"{v:.2f}") for v in (0.4, 0.5, 0.6, 0.7, 0.8)],
         [("unet", "U-Net의 새 수술 점수", "unet"), ("dinov2", "DINOv2의 새 수술 점수", "dinov2"),
          ("dinov3", "DINOv3의 새 수술 점수", "dinov3"), ("t2", "새 병원의 혈관 겹침(IoU)", None)]),
        (24.5, 7.0, (0.93, 1.00), [(v, f"{v:.2f}") for v in (0.94, 0.96, 0.98, 1.0)],
         [("ssim", "'안 움직임'의 대회 점수", None)]),
    ]
    verdict_y = {}
    for y0, h, xlim, ticks, rows in blocks:
        a = S.inset_mm(fig, XA, y0, WA, h)
        n = len(rows)
        for i, (key, name, model) in enumerate(rows):
            y = n - 1 - i
            f = F[key]
            a.barh(y, f["hi"] - f["lo"], 0.56, left=f["lo"], fc="#D4D4D4", ec="none", zorder=2)
            res = f["res"]
            right = key == "ssim"
            if isinstance(res, tuple):
                a.plot(res, [y, y], color=S.INK, lw=3.2, solid_capstyle="round", zorder=4)
                a.scatter([sum(res) / 2], [y], s=58, zorder=5, linewidth=1.5,
                          **(dict(facecolor="white", edgecolor=S.INK) if right else dict(color=S.INK)))
            elif model:
                S.model_scatter(a, res, y, model, size=70)
            y_mm = y0 + h * (y + 0.5) / n
            ax.text(XL, y_mm, name, ha="right", va="center", fontsize=S.FS)
            verdict_y[key] = y_mm
        a.set_xlim(*xlim)
        a.set_ylim(-0.5, n - 0.5)
        a.set_yticks([])
        a.set_xticks([t for t, _ in ticks])
        a.set_xticklabels([s for _, s in ticks], fontsize=S.FS_MIN)
        S.clean_axes(a, grid="x")
        a.spines["left"].set_visible(False)
        a.tick_params(axis="x", pad=1.5)
    for key, word in [("gap", "틀림"), ("dinov2", "틀림"), ("t2", "틀림"), ("ssim", "맞음")]:
        ax.text(XV, verdict_y[key], word, va="center", fontsize=S.FS_LABEL,
                color=S.INK if word == "틀림" else S.SUB, **(S.BOLD if word == "틀림" else {}))
    ax.plot([XV - 3.0, XV - 3.0], [verdict_y["dinov3"] - 2.4, verdict_y["unet"] + 2.4], color="#888888", lw=0.9)
    for y, a_txt, b_txt in [(13.4, "기구 점수가 가장 덜 떨어진다", "기구는 오히려 올랐다"),
                           (6.6, "병원 F가 가장 낮다", "가장 낮은 병원은 E였다")]:
        ax.text(XL, y, a_txt, ha="right", va="center", fontsize=S.FS)
        ax.plot([XA, XA + 5.0], [y, y], color="#888888", lw=0.9)
        ax.text(XA + 7.0, y, b_txt, va="center", fontsize=S.FS)
        ax.text(XV, y, "틀림", va="center", fontsize=S.FS_LABEL, **S.BOLD)
    # 머리: 읽는 법과 합계
    ax.add_patch(Rectangle((XA, 85.4), 8.0, 2.6, fc="#D4D4D4", ec="none"))
    ax.text(XA + 9.6, 86.7, "열기 전 예상", va="center", fontsize=S.FS)
    ax.plot([XA + 33.0, XA + 39.0], [86.7, 86.7], color=S.INK, lw=3.2, solid_capstyle="round")
    ax.scatter([XA + 36.0], [86.7], s=58, color=S.INK, zorder=5)
    ax.text(XA + 41.0, 86.7, "결과(선 = 모델 넷의 범위)", va="center", fontsize=S.FS)
    ax.text(XL, 86.7, "점수 = 혈관·기구·태아의 평균", ha="right", va="center", fontsize=S.FS_MIN, color=S.SUB)
    ax.text(XV, 86.7, f"틀림 {L.FORECAST_WRONG} · 맞음 {L.FORECAST_RIGHT}", va="center", fontsize=S.FS_LABEL,
            **S.BOLD)
    S.save(fig, "p08_forecast")


# ---------------------------------------------------------------- 쪽 9 다시 학습한 범위와 판정 띠
def p09_seeds():
    """판정 띠 밖에 있는 것은 두 모델 평균뿐이다(세 번 모두). 세로축은 확대(0.70~0.80)."""
    fig, ax = S.canvas(S.FULL_W, 88.0)
    a = S.inset_mm(fig, 22.0, 20.0, 152.0, 60.0)
    lo, hi = L.VERDICT_BAND
    a.axhspan(lo, hi, color="#E9E9E9", zorder=1)
    a.text(3.52, lo + 0.0012, f"판정 띠 {lo:.3f}~{hi:.3f}\nU-Net 세 번 평균 {L.UNET_T2_MEAN:.3f} ± 흔들림의 약 {round(L.VERDICT_K)}배",
           fontsize=S.FS_MIN, color=S.SUB, va="bottom", ha="right", linespacing=1.25)
    seeds = L.UNET_SEEDS["t2"]["혈관"]
    a.plot([-0.26, -0.26], [min(seeds), max(seeds)], color=S.MODELS["unet"]["color"], lw=2.6, alpha=0.5, zorder=2)
    for v, mk, dx in zip(seeds, S.UNET_SEED_MARKERS, (-0.1, 0.04, 0.18)):
        S.model_scatter(a, dx, v, "unet", marker=mk, size=70)
    a.text(-0.40, (min(seeds) + max(seeds)) / 2, f"범위\n{min(seeds):.3f}~{max(seeds):.3f}", ha="right", va="center",
           fontsize=S.FS_LABEL, linespacing=1.2)
    for i, k in enumerate(S.MODEL_ORDER[1:], start=1):
        vs = L.OTHER_SEEDS["t2"][k]["혈관"]  # 세 번 학습한 값(2026-12-11 추가)
        for v, dx in zip(vs, (-0.1, 0.04, 0.18)):
            S.model_scatter(a, i + dx, v, k, size=70)
        out = all(not lo <= v <= hi for v in vs)
        assert out or all(lo <= v <= hi for v in vs), k  # 띠에 걸친 모델이 생기면 그림을 다시 생각한다
        a.text(i - 0.24 if out else i + 0.04, sum(vs) / 3 if out else min(vs) - 0.005,
               ("띠 밖  " if out else "") + f"{min(vs):.3f}~{max(vs):.3f}", va="center" if out else "top",
               ha="right" if out else "center", fontsize=S.FS_STRONG if out else S.FS_LABEL,
               **(S.BOLD if out else {}))
    a.set_xticks(range(4))
    a.set_xticklabels([f"{S.MODELS[k]['name']}\n세 번 학습"
                       for k in S.MODEL_ORDER], linespacing=1.25)
    a.set_xlim(-1.2, 3.6)
    a.set_ylim(0.70, 0.80)
    a.set_yticks([0.70, 0.72, 0.74, 0.76, 0.78, 0.80])
    a.set_yticklabels([f"{v:.2f}" for v in (0.70, 0.72, 0.74, 0.76, 0.78, 0.80)])
    a.set_ylabel("새 병원 4곳의 혈관 겹침(IoU)")
    S.clean_axes(a)
    a.tick_params(axis="x", length=0, pad=4)
    S.mark_axis_break(a)
    ax.text(22.0, 3.4, "확대한 축: 세로축은 0.70~0.80만 보인다  ·  세로 선 = 세 번 학습한 값의 범위(최솟값~최댓값)",
            fontsize=S.FS_MIN, color=S.SUB, va="center")
    S.save(fig, "p09_seeds")


# ---------------------------------------------------------------- 쪽 10 판정 표(쉬운 판)
def p10_verdict():
    """왼쪽 위 칸(둘 다 넘음)에 하나만 있다. 테두리는 검정·회색, 색은 모델 점에만."""
    fig, ax = S.canvas(S.FULL_W, 88.0)
    x0, y0, cw, ch, gap = 36.0, 15.0, 69.0, 27.5, 2.0

    def cell(r, c, lines, strong=False, empty=False):
        x, y = x0 + c * (cw + gap), y0 + (1 - r) * (ch + gap)
        ax.add_patch(FancyBboxPatch((x, y), cw, ch, boxstyle="round,pad=0,rounding_size=1.8",
                                    fc="#F4F4F4" if empty else "white", ec="black" if strong else "#9A9A9A",
                                    lw=2.4 if strong else 0.9, ls=(0, (4, 3)) if empty else "-"))
        for i, (keys, text) in enumerate(lines):
            yy = y + ch / 2 + (len(lines) - 1) * 4.6 - i * 9.2
            for j, k in enumerate(keys):
                S.model_scatter(ax, x + 5.0 + j * 4.2, yy, k, size=48)
            ax.text(x + 5.0 + max(len(keys), 0) * 4.2 + (0.5 if keys else -2.0), yy - 0.1, text, va="center",
                    fontsize=S.FS_STRONG if strong else S.FS, color=S.SUB if empty else S.INK,
                    linespacing=1.2, **(S.BOLD if strong else {}))

    cell(0, 0, [(["mean"], f"두 모델 평균 > U-Net\n새 병원 수술 {L.SPLIT['t2']['surgeries']}건의 혈관")], strong=True)
    cell(0, 1, [(["dinov2", "dinov3", "mean"], f"새 수술 {L.SPLIT['t1']['surgeries']}건에서 셋 다 > U-Net"),
                (["dinov3", "mean"], "검증의 혈관에서 > U-Net")])
    cell(1, 0, [([], "U-Net과 견준 것 가운데 없음")], empty=True)
    cell(1, 1, [(["dinov2", "dinov3"], "새 병원의 혈관에서 > U-Net"),
                ([], "DINOv3 > DINOv2, 흐림 끄기 같은 설정 실험")])
    xm = x0 + cw + gap / 2
    ax.text(xm, 83.6, "다른 수술에서도 남는가", ha="center", va="center", fontsize=S.FS_STRONG, **S.BOLD)
    for c, lab in enumerate(["남음", "안 남음"]):
        ax.text(x0 + c * (cw + gap) + cw / 2, 76.4, lab, ha="center", va="center", fontsize=S.FS_LABEL)
    ax.text(2.0, y0 + ch + gap / 2, "다시\n학습해도\n남는가", va="center", fontsize=S.FS_STRONG, linespacing=1.25, **S.BOLD)
    for r, lab in enumerate(["남음", "안 남음"]):
        ax.text(x0 - 2.0, y0 + (1 - r) * (ch + gap) + ch / 2, lab, ha="right", va="center", fontsize=S.FS_LABEL)
    ax.text(x0, 9.8, f"기준: 차이가 흔들림(다시 학습할 때마다 달라지는 폭)의 약 {round(L.VERDICT_K)}배보다 클 것", fontsize=S.FS,
            va="center")
    ax.text(x0, 4.2, "띠는 U-Net의 흔들림으로 잡았다. 다른 모델도 나중에 세 번씩 학습했고 칸은 그대로다\n(검증의 DINOv2만 세 번 중 한 번 띠를 넘었다)",
            fontsize=S.FS_MIN, va="center", color=S.SUB, linespacing=1.25)
    S.save(fig, "p10_verdict")


# ---------------------------------------------------------------- 쪽 11 의료 특화 모델
def p11_fm():
    """보라 막대(우리 모델)가 가장 길다. 가로축 0~1, 막대는 0부터."""
    fig, ax = S.canvas(S.FULL_W, 88.0)
    a = S.inset_mm(fig, 50.0, 26.0, 66.0, 54.0)
    rows = [  # 장부 키, 이름, 색, 빗금
        ("first", "첫 비교: SAM 2\n(힌트 방식 실패)", "#E6E6E6", "////"),
        ("sam2", "SAM 2\n(힌트 방식을 고침)", "#BDBDBD", None),
        ("medsam", "MedSAM", "#BDBDBD", None),
        ("medsam2", "MedSAM2", "#BDBDBD", None),
        ("ours", "우리 모델\n(두 모델 평균)", PURPLE, None),
    ]
    for i, (key, name, col, hatch) in enumerate(rows):
        y = len(rows) - 1 - i
        f = L.FM[key]
        ours = key == "ours"
        a.barh(y, f["mean"], 0.62, fc=col, ec=PURPLE if ours else "#8A8A8A", lw=0.9, hatch=hatch, zorder=3)
        a.scatter(f["v"], [y] * 3, s=16, color="white", edgecolor="#333333", linewidth=0.8, zorder=5)
        a.text(max(f["mean"], max(f["v"])) + 0.025, y, f"{L.half_up(f['mean'])}", va="center",
               fontsize=S.FS_STRONG if ours else S.FS_LABEL, **(S.BOLD if ours else {}))
        ax.text(48.0, 26.0 + 54.0 * (y + 0.5) / len(rows), name, ha="right", va="center", fontsize=S.FS,
                linespacing=1.2, **(S.BOLD if ours else {}))
        ax.text(136.0, 26.0 + 54.0 * (y + 0.5) / len(rows), f"{f['ms']:,} ms", ha="right", va="center",
                fontsize=S.FS)
    ax.text(136.0, 82.4, "한 장에 걸린 시간", ha="right", va="center", fontsize=S.FS_MIN, color=S.SUB)
    a.set_xlim(0, 1)
    a.set_ylim(-0.5, len(rows) - 0.5)
    a.set_yticks([])
    a.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a.set_xticklabels(["0", "0.20", "0.40", "0.60", "0.80", "1.00"])
    a.set_xlabel("검증에서의 혈관 겹침(IoU)")
    S.clean_axes(a, grid="x")
    cw = 30.0
    ch = cw * 334 / 360
    for (name, rc), y in zip([("우리 모델", (0, 2)), ("MedSAM2", (1, 1))], (50.5, 15.5)):
        c = S.inset_mm(fig, 147.0, y, cw, ch)
        c.imshow(_fm_cell(*rc), interpolation="antialiased")
        c.axis("off")
        ax.text(147.2, y + ch + 1.3, name, fontsize=S.FS_LABEL, va="bottom", **S.BOLD)
    ax.text(2.0, 12.6, f"검증 {L.SPLIT['val']['surgeries']}영상에서 한 번 잰 값 · 작은 점 = 영상 하나하나 · 큰 모델에 준 힌트는 우리 모델의 예측에서 뽑았다",
            fontsize=S.FS_MIN, color=S.SUB, va="center")
    ax.text(2.0, 8.6, "시간은 큰 모델이 조각을 하나씩 처리한 조건 · 사진의 초록 = 혈관으로 칠한 곳",
            fontsize=S.FS_MIN, color=S.SUB, va="center")
    _source(ax, [S.SRC_FM, f"사진: {S.SRC_FETREG}"], y0=1.8)
    S.save(fig, "p11_fm")


# ---------------------------------------------------------------- 쪽 12 대응점과 대회 점수
def p12_pairs():
    """두 화면의 같은 곳에 직접 점을 찍었다 + 삽입: '아무것도 안 움직임'의 대회 점수."""
    fig, ax = S.canvas(S.FULL_W, 86.0)
    size, y = 50.0, 23.0
    gap, npts = _pair(fig, 0.0, y, size, 2.5)
    ax.text(0.3, y + size + 1.6, "앞 화면", fontsize=S.FS_STRONG, va="bottom", **S.BOLD)
    ax.text(size + 2.8, y + size + 1.6, f"{gap}프레임 뒤의 화면", fontsize=S.FS_STRONG, va="bottom", **S.BOLD)
    ax.text(0.3, 17.4, f"번호가 같은 점 = 같은 곳. 사람이 직접 찍은 점 {npts}개", fontsize=S.FS, va="center")
    ax.text(0.3, 12.4, f"이렇게 본 프레임 쌍 {L.PAIRS_TOTAL}개 = 점을 찍은 {L.N_PAIRS}쌍 + '맞출 수 없음' {L.PAIRS_UNMATCHABLE}쌍",
            fontsize=S.FS_MIN, va="center", color=S.SUB)
    # 삽입 그림: 값이 0.93~0.98이라 막대가 아니라 점으로
    a = S.inset_mm(fig, 111.0, 34.0, 64.0, 32.0)
    ov, cl = L.SSIM_STILL_OVERALL, L.SSIM_STILL_CLIP
    a.plot(cl, [1, 1], color="#B5B5B5", lw=2.0, solid_capstyle="butt", zorder=2)
    a.plot([min(ov), max(ov)], [1, 1], color=S.INK, lw=4.0, solid_capstyle="butt", zorder=3)
    a.scatter([sum(ov) / len(ov)], [1], s=52, color=S.INK, edgecolor="white", linewidth=0.8, zorder=4)
    a.scatter([L.SSIM_BASELINE], [0], s=62, facecolor="white", edgecolor=S.INK, linewidth=1.6, zorder=4)
    a.text(0.902, 1.28, f"아무것도 안 움직임: 전체 평균 {min(ov):.3f}~{max(ov):.3f}", fontsize=S.FS, va="bottom")
    a.text(0.902, 0.28, f"대회 기준 모델: {L.SSIM_BASELINE}", fontsize=S.FS, va="bottom")
    a.set_xlim(0.90, 1.00)
    a.set_ylim(-0.45, 1.95)
    a.set_yticks([])
    a.set_xticks([0.90, 0.92, 0.94, 0.96, 0.98, 1.00])
    a.set_xticklabels([f"{v:.2f}" for v in (0.90, 0.92, 0.94, 0.96, 0.98, 1.00)], fontsize=S.FS_MIN)
    S.clean_axes(a, grid="x")
    a.spines["left"].set_visible(False)
    S.mark_axis_break(a, axis="x")
    ax.text(111.0, 71.4, "대회 점수로 재면 (높을수록 좋음)", fontsize=S.FS_LABEL, va="center", **S.BOLD)
    ax.text(111.0, 25.4, "가로축은 0.90부터 · 굵은 선 = 자르는 방식 셋의 범위", fontsize=S.FS_MIN, color=S.SUB,
            va="center")
    ax.text(111.0, 20.8, f"옅은 선 = 클립별 평균의 범위(가장 낮은 클립 {min(cl):.3f})", fontsize=S.FS_MIN,
            color=S.SUB, va="center")
    _source(ax, [f"사진: {S.SRC_FETREG}"])
    S.save(fig, "p12_pairs")


# ---------------------------------------------------------------- 쪽 14 지도 세 칸(영상 2는 고치기 전 → 고친 뒤)
def p14_maps():
    """왼쪽은 나무 모양으로 이어지고, 오른쪽은 얼룩이다. 영상 2는 고치기 전과 고친 뒤를 같은 크기로 나란히. 판정은 기호와 글자로(색 없음)."""
    fig, ax = S.canvas(S.FULL_W, 86.0)
    reg3, reg = S.ROOT / "results" / "reg3", S.ROOT / "results" / "reg"
    p14, p18 = _panels(reg3 / "cmp_Video014_vessel.jpg"), _panels(reg3 / "cmp_Video018_vessel.jpg")
    bw, bh, y0, g, ga = 41.0, 46.0, 28.0, 5.5, 5.0
    xs = [0.0, bw + g, 2 * bw + g + ga, 3 * bw + 2 * g + ga]
    cells = [(p14[2], "영상 1", "o", "이어짐"), (p18[0], "영상 2 · 고치기 전", None, None), (p18[2], "영상 2 · 고친 뒤", "^", "겹침 줄임"),
             (_panels(reg / "Video023_v1_seg01_vessel.jpg")[0], "영상 3", "x", "안 됨")]
    for x, (m, name, mk, word) in zip(xs, cells):
        ax.add_patch(Rectangle((x, y0), bw, bh, fc="black", ec="none"))
        h, w = m.shape[:2]
        s = min(bw / w, bh / h)
        a = S.inset_mm(fig, x + (bw - w * s) / 2, y0 + (bh - h * s) / 2, w * s, h * s)
        a.imshow(m, interpolation="antialiased")
        a.axis("off")
        two = name.startswith("영상 2")
        ax.text(x + 0.3, y0 + bh + 1.5, name, fontsize=S.FS_LABEL, va="bottom",
                color=S.INK if two else S.SUB, **(S.BOLD if name.endswith("고친 뒤") else {}))
        if mk:
            ax.scatter([x + 3.0], [21.2], marker=mk, s=70, zorder=3, linewidth=1.8,
                       **(dict(color=S.INK) if mk == "x" else dict(facecolor="white", edgecolor=S.INK)))
            ax.text(x + 7.0, 21.0, word, fontsize=S.FS_STRONG + 1, va="center", **S.BOLD)
    # 영상 2의 두 칸 사이 화살표(고치기 전 → 고친 뒤)
    ax.annotate("", xy=(xs[2] - 0.3, y0 + bh / 2), xytext=(xs[1] + bw + 0.3, y0 + bh / 2),
                arrowprops=dict(arrowstyle="-|>", color=S.INK, lw=1.8, mutation_scale=15))
    ax.text(xs[1] + 0.3, 21.0, "프레임이 엇갈려 겹침", fontsize=S.FS_MIN, color=S.SUB, va="center")
    ax.text(0.3, 11.6, "정답이 없어 그림을 보고 한 판단 · 흰 줄 = 모델이 찾은 혈관을 프레임마다 이어 붙인 것",
            fontsize=S.FS_MIN, color=S.SUB, va="center")
    _source(ax, [f"지도의 바탕 영상: {S.SRC_FETREG}"])
    S.save(fig, "p14_maps")


# ---------------------------------------------------------------- 쪽 11(새) 정합 사진 예시
EX_W, EX_H = 234.0, 104.0  # 이 쪽만 그림을 쪽 폭 가득(0.92 x 254 mm) 놓는다


def p13b_reg_examples():
    """사진으로 본 전처리: ① 붙은 무늬 ② 한 쌍의 LoFTR 대응과 겹침(어긋남 %는 pairs_results.json에 저장된 값) ③ 이어지는 10프레임.
    재료: results/reg_examples/ (code/src/reg/fig_examples.py가 만든 작은 jpg와 examples.json)."""
    D = S.ROOT / "results" / "reg_examples"
    J = json.loads((D / "examples.json").read_text())
    im = lambda n: np.asarray(Image.open(D / f"{n}.jpg").convert("RGB"))
    fig, ax = S.canvas(EX_W, EX_H)

    def pic(name, x, y, w, h=None, lab=None, lab2=None, bold=False):
        a_ = im(name)
        h = h or w * a_.shape[0] / a_.shape[1]
        c = S.inset_mm(fig, x, y, w, h)
        c.imshow(a_, interpolation="antialiased")
        c.axis("off")
        if lab:
            ax.text(x + w / 2, y - 1.4, lab, ha="center", va="top", fontsize=S.FS, **(S.BOLD if bold else {}))
        if lab2:
            ax.text(x + w / 2, y - 5.4, lab2, ha="center", va="top", fontsize=S.FS_MIN, color=S.SUB, linespacing=1.2)
        return c

    def head(x, y, t):
        ax.text(x, y, t, fontsize=S.FS_STRONG, va="center", **S.BOLD)

    # ① 왜 무늬를 지우나 (왼쪽 위)
    head(0.3, 100.5, "① 왜 무늬를 지우나")
    sz, yy = 25.0, 67.0
    pic("frame", 0.0, yy, sz, lab="화면 한 장")
    pic("clip_mean", 27.5, yy, sz, lab="영상 전체 평균", lab2="화면이 움직여도\n남는 얼룩")
    pic("clip_mean_zoom", 55.0, yy, sz, lab="평균 가운데 확대", lab2="광섬유 격자 무늬\n(카메라에 붙음)")
    pic("flat", 82.5, yy, sz, lab="평균으로 나눈 화면", lab2="혈관이 남음", bold=True)
    ax.text(0.3, 94.6, "붙은 무늬는 두 화면에서 같은 자리에 있어, 정합기가 무늬끼리 맞추고 '안 움직였다'고 답한다",
            fontsize=S.FS_MIN, color=S.SUB, va="center")
    # ③ 이어지는 10프레임 (오른쪽 위)
    R3 = J["row3"]
    x3 = 124.0
    head(x3, 100.5, f"③ 이어지는 {len(R3['frames'])}프레임 맞추기")
    ax.text(x3, 94.6, "정답이 없는 구간이라 그림으로만 본다(숫자 없음)", fontsize=S.FS_MIN, color=S.SUB, va="center")
    pic("stack_naive", x3, 64.0, 27.0, lab="그대로 쌓은 평균", lab2="흐릿함")
    hs = 33.0
    pic("stack_aligned", x3 + 41.0, 59.5, None or hs * im("stack_aligned").shape[1] / im("stack_aligned").shape[0], hs,
        lab="맞춘 뒤 쌓은 것", lab2="또렷하고 넓어짐", bold=True)
    ax.annotate("", xy=(x3 + 39.5, 77.5), xytext=(x3 + 28.5, 77.5),
                arrowprops=dict(arrowstyle="-|>", color=S.INK, lw=1.4, mutation_scale=10))
    ax.text(x3 + 72.0, 86.0, "이웃한 두 프레임끼리\n차례로 맞춘 변환을\n이어 곱해 한 화면에\n포갬",
            fontsize=S.FS_MIN, color=S.SUB, va="top", linespacing=1.3)
    # ② 한 쌍 (아래 전체)
    P = J["pair"]
    head(0.3, 47.5, f"② 한 쌍에서 본 정합({P['gap']}프레임 간격, 영상 1)")
    ax.text(EX_W, 47.5, "밝기 정합 = 학습 없이 밝기만으로 맞추는 고전 방법, 견줄 기준", ha="right",
            fontsize=S.FS_MIN, color=S.SUB, va="center")
    m, y2 = 25.0, 14.0
    for i, (key, x, lab) in enumerate([("raw", 0.0, "LoFTR 그대로"), ("flat", 2 * m + 4.0, "LoFTR, 무늬 제거 + 시야 마스크")]):
        names = ("pair_A", "pair_B") if key == "raw" else ("pair_A_flat", "pair_B_flat")
        a_ = np.hstack([im(n) for n in names])
        c = S.inset_mm(fig, x, y2, 2 * m, m)
        c.imshow(a_, interpolation="antialiased")
        L_ = J["loftr"][key]
        w0 = a_.shape[1] / 2
        for (xa_, ya_), (xb_, yb_) in zip(L_["a"], L_["b"]):
            c.plot([xa_, xb_ + w0], [ya_, yb_], color="#FFD23F", lw=0.45, alpha=0.8)
        c.set_xlim(0, a_.shape[1]); c.set_ylim(a_.shape[0], 0)
        c.axis("off")
        ax.text(x + m, y2 - 1.4, lab, ha="center", va="top", fontsize=S.FS, **(S.BOLD if key == "flat" else {}))
        ax.text(x + m, y2 - 5.4, "선이 모두 수평 = 같은 자리끼리\n(붙은 무늬끼리 맞춤)" if key == "raw" else "선이 한 방향으로 기울어짐\n= 움직임을 따라감",
                ha="center", va="top", fontsize=S.FS_MIN, color=S.SUB, linespacing=1.2)
    ax.text(0.3, y2 + m + 1.6, "앞 화면 | 뒤 화면 · 노란 선 = LoFTR가 찾은 대응(골라 낸 것 가운데 일부)", fontsize=S.FS_MIN,
            color=S.SUB, va="bottom")
    ov = [("identity", "안 움직임", "still"), ("ncc_wide_flat", "밝기 정합\n무늬 제거 + 넓은 탐색", "intensity"),
          ("loftr_raw", "LoFTR 그대로", "loftr"), ("loftr_flat_mask", "LoFTR\n무늬 제거 + 시야 마스크", "loftr")]
    xo = 4 * m + 10.0
    for j, (key, lab, mk) in enumerate(ov):
        x = xo + j * (m + 3.2)
        pic(f"ov_{key}", x, y2, m)
        good = key in ("ncc_wide_flat", "loftr_flat_mask")
        ax.plot([x, x + m], [y2 + m + 0.9, y2 + m + 0.9], color=S.METHODS[mk]["color"], lw=2.2, solid_capstyle="butt")
        ax.text(x + m / 2, y2 - 1.2, f"{P['err'][key]:.1f}%", ha="center", va="top", fontsize=S.FS_STRONG,
                **(S.BOLD if good else {}))
        ax.text(x + m / 2, y2 - 6.0, lab, ha="center", va="top", fontsize=S.FS_MIN, linespacing=1.15,
                color=S.INK if good else S.SUB)
    ax.text(xo, y2 + m + 3.0, "자홍 = 앞 화면을 옮긴 것, 초록 = 뒤 화면, 맞으면 회색 · % = 직접 찍은 대응점의 어긋남(화면 폭 대비)",
            fontsize=S.FS_MIN, color=S.SUB, va="bottom")
    S.save(fig, "p13b_reg_examples")


# ---------------------------------------------------------------- 쪽 3 답 먼저
def p03_answers():
    """답은 두 줄이다. 축소 그림은 쪽 7(병원별 점)과 쪽 12(대응점)를 글자 없이 줄인 것."""
    fig, ax = S.canvas(S.FULL_W, 80.0)
    rows = [
        (43.0, "처음 보는 병원에서도 혈관을 찾는가",
         f"처음 보는 병원 {len(L.HOSPITAL)}곳에서 혈관 겹침(IoU) {L.rng(L.VESSEL['t2'].values())}", f"가장 낮은 병원은 {L.hospital_rng("E")} · 자세히는 쪽 11~12"),
        (5.0, "혈관 지도 그리기는 무엇으로 재는가", "정답이 없어, 두 화면에 직접 점을 찍어 쟀다", "자세히는 쪽 16"),
    ]
    for y, q, ans, more in rows:
        ax.add_patch(FancyBboxPatch((0.4, y), S.FULL_W - 0.8, 33.0, boxstyle="round,pad=0,rounding_size=2.2",
                                    fc=S.PAPER, ec="none"))
        ax.text(5.5, y + 26.2, q, fontsize=S.FS_LABEL, va="center", color=S.SUB)
        ax.text(5.5, y + 16.8, ans, fontsize=15, va="center", **S.BOLD)
        ax.text(5.5, y + 7.0, more, fontsize=S.FS, va="center", color=S.SUB)
    a = S.inset_mm(fig, 121.0, 46.5, 53.0, 26.0)
    for i, h in enumerate("CDEF"):
        for k, dx in zip(S.MODEL_ORDER, (-0.27, -0.09, 0.09, 0.27)):
            S.model_scatter(a, i + dx, L.HOSPITAL[h][k], k, size=30)
    a.set_xlim(-0.6, 3.6)
    a.set_ylim(0.50, 0.95)
    a.set_xticks([])
    a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
    a.set_facecolor("white")
    _pair(fig, 121.0, 8.5, 25.5, 2.0, small=True)
    S.save(fig, "p03_answers")


FIGURES = [p10_verdict, p09_seeds, p05_val_models, p06_ceiling, p08_forecast, p11_fm, p12_pairs, p13b_reg_examples, p14_maps,
           p03_answers]  # 계획 12-5의 순서
