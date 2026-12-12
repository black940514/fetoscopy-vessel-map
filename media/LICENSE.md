# 영상·사진·그림의 라이선스

코드에 붙인 MIT 라이선스(저장소 맨 위의 `LICENSE`)는 이 파일들에 적용되지 않습니다. 영상·사진·그림의 조건은 어느 데이터에서 나왔는지에 따라 다릅니다.

## 출처와 조건

사진과 영상의 원자료(원본 화면과 정답)는 아래 두 공개 데이터에서 왔고, 원자료의 조건을 따릅니다.

- **FetReg** (FetReg2021): S. Bano et al., arXiv 2106.05923 / 2206.12512. UCL Research Data Repository, DOI [10.5522/04/30417166.v1](https://doi.org/10.5522/04/30417166.v1).
  조건: **[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)** (출처 표시, 비영리, 같은 조건으로 공유). FetReg에서 나온 부분과 그것을 편집한 것에는 이 조건이 그대로 적용됩니다.
- **TTTSNet**: Płotka et al., Medical Image Analysis 99, 2025, 103330. Zenodo DOI [10.5281/zenodo.16309259](https://doi.org/10.5281/zenodo.16309259).
  조건: **[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)** (출처 표시). 이 저장소에 실렸다고 해서 바뀌지 않습니다.

제작자가 더한 것(모델 예측과 그 겹치기, 자르기·줄이기, 화면 이어 붙이기, 나란히 붙이기, 글자 넣기, 도표)은 CC BY-NC-SA 4.0으로 둡니다.

## 파일별 사진 출처

`tools/figs/make_figs.py`, `tools/figs/more_figs.py`의 그림 함수와 실제 그림을 하나씩 보고 나눴습니다.

| 파일 | 들어 있는 사진 | 제작자가 더한 것 |
|---|---|---|
| `media/`의 영상과 움직이는 그림 전부 | FetReg (아래 표) | 아래 표 |
| `results/figs/p01_cover.*` | TTTSNet만: 시험용으로 남겨 둔 병원 C의 사진 한 장과 그 정답 | 모델 예측, 배치, 숫자 띠 |
| `results/figs/p02_problem.*` | **섞임**: 첫째·둘째 칸은 TTTSNet 병원 C의 사진, 셋째 칸은 FetReg 영상 1로 만든 지도 | 모델 예측 겹치기, 지도, 화살표·글자 |
| `results/figs/p03_answers.*` | FetReg: 영상 1의 두 화면(작게) | 직접 찍은 같은 곳 점, 병원별 점수 축소 그림, 글자 |
| `results/figs/p05_val_models.*` | FetReg: 검증 영상 1의 한 장과 그 정답 | 모델 예측, 점 그림 |
| `results/figs/p11_fm.*` | FetReg: 검증 영상 1의 한 장 | 우리 모델의 예측, MedSAM2의 예측(그림 아래에 MedSAM2의 출처를 적음), 막대 그림 |
| `results/figs/p13b_reg_examples.*` | FetReg: 영상 1의 화면들 | 평균·확대·무늬 제거 화면, 대응선, 겹치기, 어긋남 % |
| `results/figs/p04_split.*`, `p07_hospitals_pf.*`, `p09_seeds.*`, `p10_verdict.*`, `p13_preprocess.*` | 없음(도표) | 도표 전체 |
| `portfolio/fetreg_portfolio.pdf` | **섞임**: 쪽마다 다르며, 각 쪽 아래에 그 쪽 사진의 출처를 적음 | 글, 그림, 배치 |

**섞인 파일**(`p02_problem`, 포트폴리오 PDF)에서도 FetReg에서 나온 부분에는 CC BY-NC-SA 4.0의 조건이 그대로 적용됩니다. 파일을 통째로 쓰려면 그 조건(출처 표시, 비영리, 같은 조건)을 따라야 합니다. 그 안의 TTTSNet 사진만 원 출처에서 따로 가져다 쓴다면 CC BY 4.0을 따르면 됩니다. PDF의 각 쪽 아래에 출처가 적혀 있어, PDF만 따로 돌려도 출처가 따라갑니다.

## 파일별로 어디서 나왔고 무엇을 바꿨나

모두 FetReg 영상입니다. 영상 1 = Video014, 영상 2 = Video018, 영상 3 = Video023.

| 파일 | 원 영상 | 바꾼 것 |
|---|---|---|
| `01_surgery_view.mp4` | 영상 1 | 원본 프레임 300장을 영상으로 묶음 |
| `01_surgery_view.webp` | 영상 1 | 위 영상에서 10초를 잘라 줄임 |
| `02_vessel_overlay.mp4` | 영상 1 | 원본과 모델 예측을 겹친 화면을 나란히 붙이고, 위에 글자(원본 화면 / 모델이 찾은 혈관)를 넣음 |
| `02_vessel_overlay.webp` | 영상 1 | 위 영상에서 10초를 잘라 줄임 |
| `03_vessel_map_good.mp4` | 영상 1 | 모델 예측 겹치기, 화면 이어 붙이기, 혈관 지도의 세 칸을 나란히 붙이고 위에 영어 진행 표시 줄(글자)을 넣음 |
| `03_vessel_map_good.webp` | 영상 1 | 위 영상에서 10초를 잘라 줄이고 진행 표시 줄을 잘라 냄 |
| `04_before.mp4` | 영상 2 | 03과 같은 세 칸 꼴(고치기 전 방식) |
| `04_after.mp4` | 영상 2 | 03과 같은 세 칸 꼴(고친 뒤 방식) |
| `04_before_after.webp` | 영상 2 | 위 두 영상의 같은 10초를 잘라 줄이고 진행 표시 줄을 잘라 낸 뒤 위아래로 붙이고 글자(고치기 전 / 고친 뒤)를 넣음 |
| `05_glow_mask.mp4` | 영상 2 | 03과 같은 세 칸 꼴(붉은 빛 가리기만) |
| `05_glow_mask.webp` | 영상 2 | 위 영상에서 10초를 잘라 줄이고 진행 표시 줄을 잘라 냄 |
| `05_glow_mask_both.mp4` | 영상 2 | 03과 같은 세 칸 꼴(붉은 빛 가리기 + 기준 화면 방식) |
| `06_failed_video.mp4` | 영상 3 | 03과 같은 세 칸 꼴 |
| `06_failed_video.webp` | 영상 3 | 위 영상에서 10초를 잘라 줄이고 진행 표시 줄을 잘라 냄 |

## PDF에 적힌 영상 이름 → 이 폴더의 파일

포트폴리오 PDF에는 작업 때의 영상 이름과 "주소 미정"이 적혀 있습니다. 같은 영상이 이 폴더에서는 아래 이름입니다.

| PDF 쪽 | PDF에 적힌 이름 | 이 폴더의 파일 |
|---|---|---|
| 2 | `s02_raw_view.mp4` | `01_surgery_view.mp4` |
| 6 | `s04_vessel_overlay.mp4` | `02_vessel_overlay.mp4` |
| 14 | `Video014_key.mp4` | `03_vessel_map_good.mp4` |
| 18 | `Video018_v1.mp4` (고치기 전) | `04_before.mp4` |
| 18 | `Video018_key.mp4` (고친 뒤) | `04_after.mp4` |
| 19 | `Video018_mask.mp4` (가리기만) | `05_glow_mask.mp4` |
| 19 | `Video018_both.mp4` (둘 다) | `05_glow_mask_both.mp4` |
| 20 | `Video023_v1.mp4` (안 되는 영상) | `06_failed_video.mp4` |

이 결과는 의료 기기가 아니며 진단이나 수술에 쓰도록 만든 것이 아닙니다.
