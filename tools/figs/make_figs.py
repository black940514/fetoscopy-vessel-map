#!/usr/bin/env python3
"""포트폴리오 그림을 한 번에 다시 만든다.

실행: python3 tools/figs/make_figs.py   (프로젝트 루트 기준. 서버 접속 없음, 새 계산 없음)
출력: results/figs/
  본 장(쉬운 판)  p01_cover, p02_problem, p04_split, p07_hospitals, p13_preprocess (이 파일)
                 p03_answers, p05_val_models, p06_ceiling, p08_forecast, p09_seeds, p10_verdict, p11_fm,
                 p12_pairs, p14_maps (more_figs.py)   모두 .pdf와 .png 300 dpi
  예비 장(자세한 판) fig_seed_variation, fig_verdict_2x2
규칙: 색·표식·글꼴·크기·저장은 style.py, 숫자는 ledger.py에서만 가져온다(작업 문서).
재료: results/figs/src/ (서버에서 복사한 표지 사진의 원본·정답·저장된 예측), results/reg3/cmp_Video014_vessel.jpg
"""
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

import ledger as L
import style as S
from legacy_figs import fig_seed_variation, fig_verdict_2x2
from more_figs import FIGURES as MORE_FIGURES

PURPLE = S.MODELS["mean"]["color"]  # 예측은 언제나 두 모델 평균(우리 모델)의 색


def _after(ax, artist, text, dx=3.5, **kw):
    """앞 글자 바로 뒤에 이어 쓴다(굵기·색이 다른 글을 한 줄에)."""
    return ax.annotate(text, xy=(1, 0), xycoords=artist, xytext=(dx, 0), textcoords="offset points",
                       va="bottom", ha="left", annotation_clip=False, **kw)


# ---------------------------------------------------------------- 사진 재료
def _cover_material():
    """병원 C 수술 사진 한 장(시험 2, C/Video004 1190번 프레임)의 원본, 정답, 저장된 예측(두 모델 평균).
    1024 x 1024 원본 크기. 예측은 시험 때 저장된 마스크 그대로이고 모델을 다시 돌리지 않았다. 값 1 = 혈관."""
    stem = S.SRC / "cover_C_Video004_frame_1190"
    img = np.asarray(Image.open(f"{stem}_image.png").convert("RGB"))
    gt = np.asarray(Image.open(f"{stem}_label.png")) == 1
    pred = np.asarray(Image.open(f"{stem}_pred_mean.png")) == 1
    lit = img.max(axis=2) > 24  # 둥근 시야
    ys, xs = np.nonzero(lit)
    fov = (xs.mean(), ys.mean(), float(np.sqrt(lit.sum() / np.pi)))
    return img, gt, pred, fov


def _mask_image(mask, fov, color):
    """마스크 칸: 검은 바탕, 시야는 짙은 회색, 혈관은 color. 사진의 밝기·대비는 건드리지 않는다."""
    h, w = mask.shape
    yy, xx = np.mgrid[:h, :w]
    out = np.zeros((h, w, 3))
    out[(xx - fov[0]) ** 2 + (yy - fov[1]) ** 2 <= fov[2] ** 2] = to_rgb("#2B2B2B")
    out[mask] = to_rgb(color)
    return out


def _map_crop():
    """이어 붙인 지도: cmp_Video014_vessel.jpg의 셋째 칸. 흰 머리띠(영문 글자)와 칸 사이 흰 줄을 잘라 낸다."""
    a = np.asarray(Image.open(S.ROOT / "results" / "reg3" / "cmp_Video014_vessel.jpg").convert("RGB"))
    g = a.mean(axis=2)
    dark_cols = g[g.shape[0] // 2:].mean(axis=0) < 128
    edges = np.flatnonzero(np.diff(np.r_[0, dark_cols.astype(int), 0]))
    panels = [(s, e) for s, e in zip(edges[::2], edges[1::2]) if e - s > 100]
    assert len(panels) == 4, panels
    x0, x1 = panels[2]
    rows_dark = g[:, x0:x1].mean(axis=1) < 60
    y0 = int(np.flatnonzero(~rows_dark[: g.shape[0] // 2]).max()) + 1
    return a[y0 + 2:, x0 + 2:x1 - 2]


# ---------------------------------------------------------------- 쪽 1 표지
def p01_cover():
    """처음 보는 병원의 사진 한 장에서 예측이 정답과 거의 같은 모양이다 + 숫자 띠 하나."""
    img, gt, pred, fov = _cover_material()
    W, H, P, GAP = S.FULL_W, 86.0, 54.0, 9.0
    fig, ax = S.canvas(W, H)
    y_img = 26.0
    panels = [
        ("원본", "처음 보는 병원 C의 수술 화면", img),
        ("정답", "다른 기관이 그린 혈관", _mask_image(gt, fov, "#FFFFFF")),
        ("예측", "두 모델 평균(우리 모델)", _mask_image(pred, fov, PURPLE)),
    ]
    for i, (name, sub, im) in enumerate(panels):
        x = i * (P + GAP)
        a = S.inset_mm(fig, x, y_img, P, P)
        a.imshow(im, interpolation="antialiased")
        a.axis("off")
        t = ax.text(x + 0.3, y_img + P + 1.6, name, fontsize=S.FS_STRONG, va="bottom", **S.BOLD)
        _after(ax, t, sub, dx=5, fontsize=S.FS, color=S.SUB)
    # 숫자 띠(하나): 범위는 모델 넷의 값
    ax.add_patch(FancyBboxPatch((0.4, 6.6), W - 0.8, 15.6, boxstyle="round,pad=0,rounding_size=2.2",
                                fc=S.PAPER, ec="none"))
    ax.text(5.5, 16.0, f"학습에 없던 병원 {len(L.HOSPITAL)}곳 · 수술 {L.SPLIT['t2']['surgeries']}건에서 혈관 겹침(IoU)",
            fontsize=S.FS_STRONG, va="center", **S.BOLD)
    ax.text(5.5, 10.4, "겹침(IoU) = 예측과 정답이 겹치는 정도. 1이면 똑같음  ·  범위는 모델 넷의 값",
            fontsize=S.FS, va="center", color=S.SUB)
    ax.text(W - 5.5, 14.2, L.rng(L.VESSEL["t2"].values()), fontsize=S.FS_HERO, va="center", ha="right",
            **S.BOLD)
    ax.text(0.4, 2.2, f"잘 된 한 장(병원 C)  ·  사진과 정답: {S.SRC_TTTSNET}", fontsize=S.FS_SRC,
            va="center", color=S.SUB)
    S.save(fig, "p01_cover")


# ---------------------------------------------------------------- 쪽 2 문제 도식
def p02_problem():
    """좁은 화면에서 혈관을 찾고, 이어 붙인다(도식. 숫자 없음)."""
    img, _, pred, (cx, cy, r) = _cover_material()
    W, H, P, GAP = S.FULL_W, 80.0, 46.0, 17.0
    fig, ax = S.canvas(W, H)
    x0, y0 = 4.0, 25.5
    xs = [x0 + i * (P + GAP) for i in range(3)]
    overlay = np.zeros(pred.shape + (4,))
    overlay[pred] = (*to_rgb(PURPLE), 0.78)
    for i in (0, 1):  # 둥근 시야만 보이게 자른다(사진의 픽셀은 그대로)
        a = S.inset_mm(fig, xs[i], y0, P, P)
        clip = Circle((cx, cy), r - 2, transform=a.transData)
        a.imshow(img, interpolation="antialiased").set_clip_path(clip)
        if i == 1:
            a.imshow(overlay, interpolation="antialiased").set_clip_path(clip)
            edge = a.contour(pred, levels=[0.5], colors="white", linewidths=0.9)  # 색 없이도 보이게 흰 테두리
            edge.set_clip_path(clip)
        a.add_patch(Circle((cx, cy), r - 2, fc="none", ec="#222222", lw=1.3))
        a.set_xlim(cx - r - 4, cx + r + 4)
        a.set_ylim(cy + r + 4, cy - r - 4)
        a.axis("off")
    m = _map_crop()
    mh, mw = m.shape[:2]
    w3 = P * mw / mh
    a = S.inset_mm(fig, xs[2] + (P - w3) / 2, y0, w3, P)
    a.imshow(m, interpolation="antialiased")
    a.axis("off")
    ax.add_patch(Rectangle((xs[2] - 2.2, y0 - 2.2), P + 4.4, P + 4.4, fc="none", ec="#444444", lw=1.2,
                           ls=(0, (4, 3))))
    ax.text(xs[2] + P / 2, y0 + P + 3.6, "해 본 데까지", fontsize=S.FS, ha="center", va="bottom",
            color=S.SUB)
    for i in (0, 1):
        ax.add_patch(FancyArrowPatch((xs[i] + P + 3.6, y0 + P / 2), (xs[i + 1] - 3.6, y0 + P / 2),
                                     arrowstyle="simple,head_length=0.55,head_width=1.0,tail_width=0.36",
                                     mutation_scale=11, fc="#8A8A8A", ec="none"))
    words = [("좁은 화면", "수술 카메라에 보이는 것은 이만큼"),
             ("혈관 찾기", "칠한 곳 = 모델이 찾은 혈관"),
             ("혈관 지도 그리기", "화면을 이어 넓은 지도로")]
    for x, (word, sub) in zip(xs, words):
        ax.text(x + P / 2, 17.6, word, fontsize=15, ha="center", va="center", **S.BOLD)
        ax.text(x + P / 2, 11.6, sub, fontsize=S.FS, ha="center", va="center", color=S.SUB)
    ax.text(0.4, 5.4, f"첫째·둘째 칸: 병원 C의 사진, {S.SRC_TTTSNET}", fontsize=S.FS_SRC, va="center",
            color=S.SUB)
    ax.text(0.4, 2.2, f"셋째 칸: 다른 수술의 영상으로 만든 지도, {S.SRC_FETREG}", fontsize=S.FS_SRC,
            va="center", color=S.SUB)
    S.save(fig, "p02_problem")


# ---------------------------------------------------------------- 쪽 4 데이터 나누기
def p04_split():
    """오른쪽 병원 4곳은 통째로 시험용이다. 네모 하나 = 수술 한 건."""
    W, H, SQ, PITCH = S.FULL_W, 80.0, 8.6, 10.0
    fig, ax = S.canvas(W, H)
    y_rows = [53.0, 43.0, 33.0]  # 위에서 아래로
    dark = S.INK
    looks = {
        "train": dict(fc=S.GRAY_FILL, ec=S.GRAY_FILL, tc="#333333"),
        "val": dict(fc="white", ec="#7A7A7A", tc="#333333"),
        "t1": dict(fc=S.tint(S.ACCENT, 0.80), ec=S.ACCENT, tc="#333333", hatch="////"),
        "t2": dict(fc=S.ACCENT, ec=S.ACCENT, tc="white"),
    }
    blocks = [  # 세트, 왼쪽 x, 이름, 풀이
        ("train", 4.0, "학습", None),
        ("val", 63.0, "검증", "학습 중 확인용"),
        ("t1", 85.0, "시험 1: 새 수술", "끝까지 남겨 둠"),
        ("t2", 119.0, "시험 2: 새 병원", None),
    ]
    span = {}
    for key, bx, name, note in blocks:
        s = L.SPLIT[key]
        letters = [h for h, n in s["hospitals"].items() for _ in range(n)]
        look = looks[key]
        ncol = -(-len(letters) // 3)
        for j, h in enumerate(letters):  # 세로로 먼저 채운다: 한 줄(세로)이 한 병원에 가깝게
            x, y = bx + (j // 3) * PITCH, y_rows[j % 3]
            ax.add_patch(Rectangle((x, y), SQ, SQ, fc=look["fc"], ec=look["ec"], lw=1.0,
                                   hatch=look.get("hatch")))
            ax.text(x + SQ / 2, y + SQ / 2 - 0.15, h, fontsize=S.FS, ha="center", va="center",
                    color=look["tc"], **(S.BOLD if key == "t2" else {}),
                    bbox=dict(fc=look["fc"], ec="none", pad=0.6) if key == "t1" else None)
        x_mid = bx + ((ncol - 1) * PITCH + SQ) / 2
        span[key] = (bx, bx + (ncol - 1) * PITCH + SQ)
        strong = key in ("t1", "t2")
        ax.text(x_mid, 70.2, name, fontsize=S.FS_LABEL + (1 if key == "t2" else 0), ha="center",
                va="center", color=dark if strong else S.INK, **(S.BOLD if strong else {}))
        ax.text(x_mid, 65.4, f"{s['surgeries']}건 · {s['images']:,}장", fontsize=S.FS, ha="center",
                va="center", color=S.INK)
        if note:
            ax.text(x_mid, 28.6, note, fontsize=S.FS_MIN, ha="center", va="center", color=S.SUB)
    # 병원 묶음 머리
    n_ab = sum(L.SPLIT[k]["surgeries"] for k in ("train", "val", "t1"))  # 15 + 3 + 6 = 24건
    for (xa, xb), text, strong in [((span["train"][0], span["t1"][1]), f"병원 A·B  ·  수술 {n_ab}건", False),
                                   (span["t2"], f"병원 C~F  ·  수술 {L.SPLIT['t2']['surgeries']}건", True)]:
        ax.plot([xa, xb], [74.4, 74.4], color=S.ACCENT if strong else "#9A9A9A", lw=1.6 if strong else 0.9,
                solid_capstyle="butt")
        ax.text((xa + xb) / 2, 77.2, text, fontsize=S.FS_LABEL, ha="center", va="center",
                color=dark if strong else S.INK, **(S.BOLD if strong else {}))
    ax.plot([111.5, 111.5], [24.5, 78.5], color="#BBBBBB", lw=0.8, ls=(0, (3, 3)))
    xa, xb = span["t2"]
    ax.text((xa + xb) / 2, 27.6, "통째로 시험용: 한 건도 학습에 넣지 않음", fontsize=S.FS_LABEL,
            ha="center", va="center", color=dark, **S.BOLD)
    # 보조 데이터: 시험 수술과 겹쳐서 통째로 뺌
    q, qp, qx, qy = 5.6, 6.8, 4.0, 9.4
    for j in range(L.AUX["surgeries"]):
        ax.add_patch(Rectangle((qx + j * qp, qy), q, q, fc="white", ec="#8A8A8A", lw=0.9, ls=(0, (2, 2))))
    xr = qx + (L.AUX["surgeries"] - 1) * qp + q
    for ya, yb in ((qy - 1.4, qy + q + 1.4), (qy + q + 1.4, qy - 1.4)):
        ax.plot([qx - 1.4, xr + 1.4], [ya, yb], color="#333333", lw=1.3, solid_capstyle="round")
    ax.text(xr + 5.0, qy + q / 2 + 2.3, f"보조 데이터 {L.AUX['surgeries']}건", fontsize=S.FS_LABEL,
            va="center", **S.BOLD)
    ax.text(xr + 5.0, qy + q / 2 - 2.5, f"새 수술이 없고, {L.AUX['same_as_test']}건이 시험 수술과 같아서 뺌", fontsize=S.FS,
            va="center", color=S.SUB)
    ax.text(W - 2.4, 3.2, "네모 하나 = 수술 한 건  ·  네모 안 글자 = 병원", fontsize=S.FS_MIN, ha="right",
            va="center", color=S.SUB)
    S.save(fig, "p04_split")


# ---------------------------------------------------------------- 쪽 7 병원과 사다리
def p07_hospitals(ref=True, name="p07_hospitals"):
    """새 병원 4곳에서 0.75~0.78이고, 병원 E만 낮다. 세로축은 두 칸 모두 0.50~0.95.
    ref=False: 포트폴리오용. 0.91 참고선과 그 설명을 빼고 세로축을 0.50~0.92로 줄인다(가장 높은 수술 점 0.893)(세미나는 ref=True 그대로)."""
    W, H = S.FULL_W, 88.0
    fig, ax = S.canvas(W, H)
    YLIM = (0.50, 0.95) if ref else (0.50, 0.92)
    axl = S.inset_mm(fig, 17.0, 21.0, 53.0, 52.5)
    axr = S.inset_mm(fig, 73.5, 21.0, 103.0, 52.5)
    hatch = dict(facecolor="none", edgecolor="#DCDCDC", hatch="////", lw=0, zorder=0)

    def group(a, x, vals, offs, label, strong=False, below=False, gap=0.022):
        lo, hi = min(vals.values()), max(vals.values())
        a.add_patch(FancyBboxPatch((x + offs[0] - 0.11, lo - 0.008), offs[-1] - offs[0] + 0.22, hi - lo + 0.016,
                                   boxstyle="round,pad=0,rounding_size=0.008", fc="#ECECEC", ec="none",
                                   zorder=1, mutation_aspect=1))
        for k, dx in zip(S.MODEL_ORDER, offs):
            S.model_scatter(a, x + dx, vals[k], k)
        xm = x + (offs[0] + offs[-1]) / 2
        a.text(xm, lo - gap if below else hi + gap, label, ha="center", va="top" if below else "bottom",
               fontsize=S.FS_STRONG if strong else S.FS_LABEL, color=S.INK if strong else S.SUB,
               zorder=5, **(S.BOLD if strong else {}),
               bbox=dict(fc="white", ec="none", pad=0.6))  # 불투명: 이어 주는 선이 글자 위로 비치지 않게

    # 왼쪽: 사다리(검증 -> 새 수술 -> 새 병원)
    offs = [-0.27, -0.09, 0.09, 0.27]
    ns = {k: L.SPLIT[k]["surgeries"] for k in ("val", "t1", "t2")}
    steps = [("val", f"검증\n수술 {ns['val']}건"), ("t1", f"새 수술\n{ns['t1']}건"),
             ("t2", f"새 병원 {len(L.HOSPITAL)}곳\n수술 {ns['t2']}건")]
    axl.axvspan(1.5, 2.56, **hatch)
    for k, dx in zip(S.MODEL_ORDER, offs):  # 같은 정답 기준인 앞의 둘만 잇는다
        axl.plot([0 + dx, 1 + dx], [L.VESSEL["val"][k], L.VESSEL["t1"][k]], color=S.MODELS[k]["color"],
                 lw=0.9, alpha=0.35, zorder=2)
    for i, (key, _) in enumerate(steps):
        group(axl, i, L.VESSEL[key], offs, L.rng(L.VESSEL[key].values()), strong=(key == "t2"),
              gap=0.045 if key == "t1" else 0.022)  # 새 수술 글자는 이어 주는 선 위로 띄운다
    axl.set_xticks(range(3))
    axl.set_xticklabels([s[1] for s in steps], linespacing=1.25)
    axl.set_xlim(-0.56, 2.56)
    axl.set_ylabel("혈관 겹침(IoU)")
    axl.text(0.035, 0.035, f"세로축은 {YLIM[0]:.2f}부터", transform=axl.transAxes, fontsize=S.FS_MIN, color=S.SUB,
             va="bottom")
    S.mark_axis_break(axl)

    # 오른쪽: 병원별. 옅은 점 = 수술 낱낱(두 모델 평균만)
    offs_r = [-0.30, -0.16, -0.02, 0.12]
    lane = 0.31
    per = L.surgery_vessel_iou("mean")
    axr.axvspan(-0.56, 3.56, **hatch)
    for i, h in enumerate("CDEF"):
        vals = sorted(per[h])
        axr.scatter([i + lane + (0.035 if j % 2 else -0.035) for j in range(len(vals))], vals, s=15,
                    color=PURPLE, alpha=0.55, edgecolor="none", zorder=2)
        group(axr, i, L.HOSPITAL[h], offs_r, L.hospital_rng(h), strong=(h == "E"), below=True)
    axr.set_xticks(range(4))
    axr.set_xticklabels([f"병원 {h}\n수술 {L.HOSPITAL_SURGERIES[h]}건" for h in "CDEF"], linespacing=1.25)
    axr.set_xlim(-0.56, 3.56)
    axr.tick_params(left=False, labelleft=False)
    axr.spines["left"].set_visible(False)
    if ref:
        axr.text(-0.50, L.LABEL_AGREEMENT + 0.006,
                 f"참고선 {L.half_up(L.LABEL_AGREEMENT)}: 두 기관의 정답끼리 겹침(병원 A·B의 같은 사진에서 잰 값)",
                 fontsize=S.FS_MIN, color=S.SUB, va="bottom", zorder=5)
    else:  # 줄인 세로축 밖으로 나가는 점이 없어야 한다
        assert max(max(v) for v in per.values()) < YLIM[1] - 0.01
    for a in (axl, axr):
        a.set_ylim(*YLIM)
        a.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
        a.set_yticklabels(["0.50", "0.60", "0.70", "0.80", "0.90"])
        if ref:
            a.axhline(L.LABEL_AGREEMENT, color=S.GRAY, lw=1.0, ls=(0, (4, 3)), zorder=2)
        S.clean_axes(a)
        a.tick_params(axis="x", length=0, pad=4)

    # 머리: 모델 이름표, 정답 기준 표시
    x = 17.0
    for k in S.MODEL_ORDER:
        S.model_scatter(ax, x + 1.6, 84.1, k, size=58)
        t = ax.text(x + 4.4, 84.0, S.MODELS[k]["name"], fontsize=S.FS_LABEL, va="center")
        fig.canvas.draw()
        x = ax.transData.inverted().transform(t.get_window_extent().corners())[:, 0].max() + 6.0
    ax.plot([17.0, 17.0 + 53.0 * 2.06 / 3.12 - 1.2], [75.6, 75.6], color="#9A9A9A", lw=0.9)
    ax.text(17.0, 76.6, "병원 A·B의 수술", fontsize=S.FS_MIN, color=S.SUB, va="bottom")
    xh = 17.0 + 53.0 * 2.06 / 3.12 + 1.2
    ax.add_patch(Rectangle((xh, 74.9), W - 3.5 - xh, 1.4, fc="none", ec="#BDBDBD", hatch="////////", lw=0))
    ax.text(xh, 76.6, "정답 기준 다름: 새 병원의 정답은 다른 기관이 다른 기준으로 그림", fontsize=S.FS_MIN,
            color=S.INK, va="bottom")
    ax.text(17.0, 3.4, "모델마다 점 하나 = 한 번 학습한 값(다시 학습한 범위는 뒤에서)  ·  "
            f"옅은 점 = 수술 {ns['t2']}건 낱낱(두 모델 평균)", fontsize=S.FS_MIN, color=S.SUB, va="center")
    S.save(fig, name)


def p07_hospitals_pf():
    """포트폴리오 쪽 11: 0.91 참고선 없는 판(2026-12-12 결정)."""
    p07_hospitals(ref=False, name="p07_hospitals_pf")


# ---------------------------------------------------------------- 쪽 13 방법 x 전처리
def p13_preprocess():
    """진한 막대(무늬 제거 있음)는 다 짧고, 방법끼리는 비슷하다. 막대는 0부터, 축 0~15%."""
    W, H = S.FULL_W, 88.0
    fig, ax = S.canvas(W, H)
    a = S.inset_mm(fig, 19.0, 27.0, 157.0, 53.0)
    R, n = L.REG, L.N_PAIRS
    c_int, c_lof, c_ves = (S.METHODS[k]["color"] for k in ("intensity", "loftr", "vessel"))
    BW, TW = 0.86, 0.34
    bars = [  # x, 장부 키, 색, 종류(raw 없음 / on 있음 / thin 하나만), 막대 아래 이름
        (0.00, "int_raw", c_int, "raw", "그대로"),
        (0.86, "int_pattern_only", c_int, "thin", "무늬\n제거만"),
        (1.42, "int_wide_only", c_int, "thin", "넓은\n탐색만"),
        (2.28, "int_both", c_int, "on", "무늬 제거\n+ 넓은 탐색"),
        (4.00, "loftr_raw", c_lof, "raw", "그대로"),
        (5.10, "loftr_both", c_lof, "on", "무늬 제거\n+ 시야 마스크"),
        (6.80, "vessel", c_ves, "on", "사진 대신\n혈관 그림으로"),
    ]
    for x, key, col, kind, name in bars:
        v = R[key]["med"]
        if kind == "raw":
            a.bar(x, v, BW, fc=S.tint(col, 0.62), ec=col, hatch="////", lw=1.0, zorder=3)
        elif kind == "on":
            a.bar(x, v, BW, fc=col, ec=col, lw=1.0, zorder=3)
        else:
            a.bar(x, v, TW, fc=S.tint(col, 0.86), ec=col, lw=0.9, zorder=3)
        if kind == "thin":
            a.text(x, v + 0.25, f"{v:.1f}", ha="center", va="bottom", fontsize=S.FS_MIN, color=S.SUB, zorder=6,
                   bbox=dict(fc="white", ec="none", pad=0.5))
        else:
            box = dict(fc="white", ec="none", pad=0.7)
            a.text(x, v + 1.55, f"{v:.1f}%", ha="center", va="bottom", fontsize=S.FS_STRONG, zorder=6,
                   bbox=box, **S.BOLD)
            a.text(x, v + 0.3, f"{L.REG_LE_PCT}% 이하 {R[key]['le5']}/{n}쌍", ha="center", va="bottom", fontsize=S.FS_MIN,
                   color=S.SUB, zorder=6, bbox=box)
        a.text(x, -0.55, name, ha="center", va="top", fontsize=S.FS_MIN if kind == "thin" else S.FS,
               color=S.SUB if kind == "thin" else S.INK, linespacing=1.2)
    # '안 움직임' 참고선
    a.axhline(R["still"]["med"], color=S.METHODS["still"]["color"], lw=1.1, ls=(0, (2, 2)), zorder=2)
    a.text(7.42, R["still"]["med"] + 0.3, f"'안 움직임' {R['still']['med']:.1f}%\n(아무것도 옮기지 않은 답)",
           ha="right", va="bottom", fontsize=S.FS_MIN, color=S.SUB, linespacing=1.25)
    a.set_xlim(-0.68, 7.48)
    a.set_ylim(0, 15)
    a.set_yticks([0, 5, 10, 15])
    a.set_yticklabels(["0", "5", "10", "15%"])
    a.set_xticks([])
    a.set_ylabel(f"어긋난 정도\n(화면 폭 대비, {n}쌍의 중앙값)", linespacing=1.3)
    S.clean_axes(a)
    # 방법 이름(막대 묶음 아래)
    xpm = 157.0 / (7.48 + 0.68)
    for xa, xb, key, sub in [(0.00, 2.28, "intensity", "사진의 밝기를 맞춤"),
                             (4.00, 5.10, "loftr", "같은 곳을 찾는 공개 모델"),
                             (6.80, 6.80, "vessel", "")]:
        x0, x1 = (19.0 + (v + 0.68) * xpm for v in (xa - BW / 2, xb + BW / 2))
        ax.plot([x0, x1], [14.4, 14.4], color=S.METHODS[key]["color"], lw=2.2, solid_capstyle="butt")
        ax.text((x0 + x1) / 2, 10.6, S.METHODS[key]["name"], ha="center", va="center", fontsize=S.FS_STRONG,
                **S.BOLD)
        if sub:
            ax.text((x0 + x1) / 2, 5.6, sub, ha="center", va="center", fontsize=S.FS_MIN, color=S.SUB)
    # 낮을수록 좋음
    a.annotate("", xy=(3.14, 3.6), xytext=(3.14, 7.6), arrowprops=dict(arrowstyle="-|>", color=S.SUB, lw=1.2))
    a.text(3.14, 7.9, "낮을수록\n좋음", fontsize=S.FS_MIN, color=S.SUB, va="bottom", ha="center", linespacing=1.2)
    S.save(fig, "p13_preprocess")


FIGURES = [p01_cover, p07_hospitals, p07_hospitals_pf, p02_problem, p04_split, p13_preprocess,  # 계획 12-5의 순서
           *MORE_FIGURES, fig_seed_variation, fig_verdict_2x2]

if __name__ == "__main__":
    L.verify()
    for f in FIGURES:
        f()
        print("만듦:", f.__name__)
    print("done", S.OUT)
