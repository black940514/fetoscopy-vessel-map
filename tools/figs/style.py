"""그림 체계(공통 스타일). 모든 그림 함수는 색·표식·글꼴·크기·저장을 여기서만 가져온다.

기준: 작업 문서.
쪽은 가로 16:9(254 x 142.9 mm)이고, 그림은 전폭 180 mm 또는 반폭 88 mm로 만들어 배율 1로 놓는다.
그래서 여기 적힌 글자 크기(pt)가 쪽 위의 실제 크기다.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "figs"
SRC = OUT / "src"  # 서버에서 복사해 온 재료
MM = 1 / 25.4

# ------------------------------------------------------------------ 크기
PAGE_MM = (254.0, 142.875)  # 가로 16:9 쪽
FULL_W = 180.0  # 전폭 그림(mm)
HALF_W = 88.0  # 반폭 그림(mm)

# ------------------------------------------------------------------ 글자 크기(pt, 쪽 위 실제 크기)
FS_SRC = 7.0  # 출처 줄·바닥 줄(7 pt 이상)
FS_MIN = 9.0  # 그림 안에서 가장 작은 글자(9 pt 이상)
FS = 9.5  # 기본
FS_LABEL = 10.5  # 이름표
FS_STRONG = 12.5  # 강조 숫자·칸 이름
FS_HERO = 30.0  # 표지 숫자 띠

# ------------------------------------------------------------------ 색 (Okabe-Ito)
OI = {
    "blue": "#0072B2", "verm": "#D55E00", "green": "#009E73",
    "purple": "#CC79A7", "black": "#000000", "orange": "#E69F00",
    "sky": "#56B4E9", "yellow": "#F0E442",
}
INK = "#1A1A1A"  # 본문 글자
SUB = "#555555"  # 보조 글자(흰 바탕에서 대비 7:1 이상)
GRID = "#E3E3E3"
GRAY = "#777777"  # 참고선, '안 움직임'
GRAY_FILL = "#C9C9C9"  # 강조하지 않는 것(학습 세트 등)
PAPER = "#F3F3F3"  # 띠 바탕

# 모델의 색과 표식: 쪽이 바뀌어도 같다(쪽 5·7·9·10·11). 순서도 언제나 이 순서.
MODELS = {
    "unet": dict(name="U-Net", color=OI["blue"], marker="o"),
    "dinov2": dict(name="DINOv2", color=OI["verm"], marker="D"),
    "dinov3": dict(name="DINOv3", color=OI["green"], marker="P"),
    "mean": dict(name="두 모델 평균(우리 모델)", color=OI["purple"], marker="X"),
}
MODEL_ORDER = ["unet", "dinov2", "dinov3", "mean"]
UNET_SEED_MARKERS = ["o", "s", "^"]  # U-Net 첫 학습 ●, 다시 학습한 둘 ■ ▲ (쪽 9부터)
MARKER_SCALE = {"o": 1.0, "D": 0.78, "P": 1.15, "X": 1.15, "s": 0.9, "^": 1.0}  # 눈에 같은 크기로

# 정합 방법의 색: 쪽 13에만 쓴다. 무늬 제거 없음 = 옅게 + 빗금, 있음 = 진하게.
METHODS = {
    "still": dict(name="안 움직임", color=GRAY),
    "intensity": dict(name="밝기 정합", color=OI["sky"]),
    "loftr": dict(name="LoFTR", color=OI["orange"]),
    "vessel": dict(name="혈관 그림 포개기", color=OI["black"]),
}

# 강조 = 짙은 회색(한 판에 하나). 나머지는 옅은 회색. 흰 글자와의 대비 11:1.
# 모델 색 넷(파랑·주홍·초록·보라)은 모델에만, 방법 색 셋(하늘·주황·검정)은 쪽 13의 방법에만 쓴다.
ACCENT = "#3A3A3A"

# ------------------------------------------------------------------ 출처 줄 (출처 문구)
SRC_TTTSNET = ("TTTSNet (Płotka et al., Medical Image Analysis 99, 2025, 103330), "
               "Zenodo 10.5281/zenodo.16309259, CC BY 4.0")
SRC_FM = ("MedSAM2 (Ma et al., 2025), 가중치 wanglab/MedSAM2, CC BY-SA 4.0 / "
          "MedSAM (Ma et al., Nature Communications 2024), Apache-2.0 / SAM 2.1 (Meta), Apache-2.0")
SRC_FETREG = ("FetReg (Bano et al., arXiv 2106.05923 / 2206.12512), "
              "UCL Research Data Repository, CC BY-NC-SA 4.0")

# ------------------------------------------------------------------ 글꼴
_APPLE = Path("/System/Library/Fonts/AppleSDGothicNeo.ttc")
# AppleGothic은 < > 를 꺾쇠로 그리므로 쓰지 않는다. 맥이 아니면(서버) Noto Sans CJK KR로 그린다.
FONT = "Apple SD Gothic Neo" if _APPLE.exists() else "Noto Sans CJK KR"


def _register_bold():
    """matplotlib은 .ttc의 첫 글꼴(Regular)만 읽는다. Bold를 꺼내 캐시에 두고 등록한다(없으면 Regular로 그린다)."""
    ttc = _APPLE
    if not ttc.exists():  # Noto는 굵기별 파일이 따로 있어 matplotlib이 그대로 찾는다
        return True
    cache = Path(matplotlib.get_cachedir()) / "fetreg_fonts" / "AppleSDGothicNeo-Bold.otf"
    try:
        if not cache.exists():
            from fontTools.ttLib import TTCollection
            for f in TTCollection(str(ttc)).fonts:
                name = f["name"]
                if name.getDebugName(1) == FONT and name.getDebugName(2) == "Bold":
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    f.save(str(cache))
                    break
        fm.fontManager.addfont(str(cache))
        return True
    except Exception as e:  # 굵은 글꼴이 없어도 그림은 만들어진다
        print("굵은 글꼴을 등록하지 못해 보통 굵기로 그린다:", e)
        return False


if FONT != "Apple SD Gothic Neo":  # Noto는 같은 크기에서 글자가 더 넓다. 같은 자리에 들어가도록 조금 줄인다
    FS_SRC, FS_MIN, FS, FS_LABEL, FS_STRONG, FS_HERO = (round(v * 0.93, 2) for v in (FS_SRC, FS_MIN, FS, FS_LABEL, FS_STRONG, FS_HERO))

HAS_BOLD = _register_bold()
BOLD = dict(fontweight="bold")

RC = {
    "font.family": [FONT, "DejaVu Sans"],  # Noto CJK에 없는 글자(ł 등)는 DejaVu로
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": FS,
    "axes.titlesize": FS_LABEL,
    "axes.labelsize": FS_LABEL,
    "xtick.labelsize": FS,
    "ytick.labelsize": FS,
    "legend.fontsize": FS,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#444444",
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "axes.linewidth": 0.7,
    "hatch.linewidth": 0.6,
    "figure.dpi": 100,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}
# 예비 장용 자세한 판(fig_seed_variation, fig_verdict_2x2)이 쓰던 값. 본 장 그림에는 쓰지 않는다.
RC_LEGACY = {**RC, "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 8,
             "xtick.labelsize": 8, "ytick.labelsize": 8, "text.color": "black", "axes.labelcolor": "black",
             "axes.edgecolor": "black", "xtick.color": "black", "ytick.color": "black",
             "axes.linewidth": 0.8, "hatch.linewidth": 1.0}
plt.rcParams.update(RC)


# ------------------------------------------------------------------ 도우미
def tint(color, amount):
    """색을 흰색 쪽으로 amount(0~1)만큼 옅게."""
    r, g, b = matplotlib.colors.to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def canvas(w_mm, h_mm):
    """mm 좌표로 그리는 빈 판. (fig, ax) — ax의 x는 0~w_mm, y는 0~h_mm."""
    fig = plt.figure(figsize=(w_mm * MM, h_mm * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w_mm)
    ax.set_ylim(0, h_mm)
    ax.axis("off")
    return fig, ax


def inset_mm(fig, x, y, w, h, **kw):
    """판 위에 mm 좌표로 축을 얹는다."""
    W, H = fig.get_size_inches() / MM
    return fig.add_axes([x / W, y / H, w / W, h / H], **kw)


def clean_axes(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.7)


def mark_axis_break(ax, at=0.035, size=0.012, axis="y"):
    """축이 0에서 시작하지 않을 때 축의 시작 쪽에 끊김 표시(//)를 그린다. 글로도 따로 적는다."""
    def xy(u, v):  # u = 축을 따라, v = 축을 가로질러
        return ([v[0], v[1]], [u[0], u[1]]) if axis == "y" else ([u[0], u[1]], [v[0], v[1]])
    for d in (-0.011, 0.011):
        ax.plot(*xy((at + d - size * 0.9, at + d + size * 0.9), (-size, size)), transform=ax.transAxes,
                color="#444444", lw=0.9, clip_on=False, zorder=6, solid_capstyle="butt")
    ax.plot(*xy((at - 0.009, at + 0.009), (0, 0)), transform=ax.transAxes, color="white", lw=2.0,
            clip_on=False, zorder=5)


def model_scatter(ax, x, y, key, size=62, marker=None, **kw):
    """모델 점 하나. 색·표식은 MODELS에서만 온다."""
    m = MODELS[key]
    mk = marker or m["marker"]
    return ax.scatter(x, y, marker=mk, s=size * MARKER_SCALE[mk], color=m["color"], edgecolor="white",
                      linewidth=0.7, zorder=kw.pop("zorder", 4), **kw)


def save(fig, name):
    """PDF(글꼴 포함, 벡터)와 PNG 300 dpi. 쪽에 놓을 크기를 지키려고 bbox를 자르지 않는다.
    PDF의 dpi는 사진 칸에만 듣는다(주지 않으면 사진이 100 dpi로 줄어 들어간다)."""
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", dpi=300)
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
