# fetoscopy-vessel-map

> Placental vessel segmentation and vessel-map mosaicking on fetoscopic surgery video (public FetReg and TTTSNet data).<br>
> Segmentation: on 18 surgeries from 4 hospitals never used in training, vessel IoU was 0.75–0.78; the weakest hospital scored 0.61–0.66.<br>
> Mosaicking has no ground truth: frame-to-frame alignment was measured on hand-marked matching points (3 videos, 24 pairs), while the maps were judged by eye — one held, one improved, one failed.

태아경 수술 영상에서 태반 혈관을 찾고(혈관 찾기), 찾은 혈관으로 좁은 화면들을 이어 넓은 지도를 그려 본(혈관 지도 그리기) 개인 사이드 프로젝트입니다. 표와 자세한 설명은 [포트폴리오 PDF](portfolio/fetreg_portfolio.pdf)(23쪽)에 있습니다.

[문제](#문제) · [1. 혈관 찾기](#1-혈관-찾기) · [2. 혈관 지도 그리기](#2-혈관-지도-그리기) · [한계](#한계) · [데이터 출처와 라이선스](#데이터-출처와-라이선스)

## 문제

![실제 수술 화면](media/01_surgery_view.webp)

쌍둥이 수혈 증후군 수술에서 의사는 태아경으로 태반의 혈관을 찾아 레이저로 막습니다. 보이는 범위는 이 동전만 한 둥근 화면뿐이라, 카메라가 움직이면 방금 본 곳이 밖으로 나가고 의사는 어느 혈관을 이미 봤는지 기억하며 훑어야 합니다.
화면은 흐리고, 붉은 빛이 번지고, 카메라의 격자 무늬가 깔리고, 혈관은 가늡니다. ([원본 mp4](media/01_surgery_view.mp4))

## 1. 혈관 찾기

![원본과 모델이 찾은 혈관](media/02_vessel_overlay.webp)

사진의 점마다 혈관인지 가려 칠하는 모델 세 종류(U-Net, DINOv2, DINOv3)를 병원 두 곳(A·B)의 수술 15건으로 학습했고, 그 가운데 U-Net과 DINOv2의 예측을 평균한 것을 하나 더 썼습니다. 점수는 정답과 모델의 칠이 겹치는 비율인 혈관 겹침(IoU) 하나로 적었습니다. ([원본 mp4](media/02_vessel_overlay.mp4))

- **처음 보는 병원 4곳**: 학습에 넣지 않고 남겨 둔 병원 4곳의 수술 18건에서 혈관 겹침 0.75~0.78(모델 셋과 평균, 네 가지의 범위). 새 병원의 정답은 다른 기관이 다른 기준으로 그려서, 같은 병원 안의 점수와 바로 견줄 수는 없습니다.
- **가장 낮은 병원 E는 0.61~0.66**: 화면 전체에 격자 무늬가 깔린 영상입니다. 무늬 때문이라고 짐작하지만 따로 확인하지는 않았습니다.
- **의료용 큰 모델**: MedSAM, MedSAM2, SAM 2.1을 학습 없이 붙여 봤지만, 검증 영상 3건에서는 직접 학습한 모델이 더 높았습니다(두 모델 평균 0.68, 그 예측을 힌트로 MedSAM2가 다듬으면 0.60).

## 2. 혈관 지도 그리기

![잘 되는 영상의 혈관 지도: 지금 화면과 찾은 혈관, 이어 붙인 화면, 혈관 지도](media/03_vessel_map_good.webp)

왼쪽부터 지금 화면과 모델이 찾은 혈관(초록), 이어 붙인 화면(노란 선 = 지금 위치), 혈관 지도입니다(영상 1). 미리 계산한 결과를 재생한 것이고 실시간이 아닙니다. ([원본 mp4](media/03_vessel_map_good.mp4))

지도에는 정답이 없어서, 두 화면에서 같은 혈관 지점을 직접 찍고 맞춘 뒤 얼마나 어긋나는지로 쟀습니다(영상 3개, 24쌍). 방법을 바꾸는 것보다 카메라에 붙은 무늬를 지우는 전처리가 컸습니다. 밝기로 맞추는 정합기에 무늬 제거와 넓은 탐색을 함께 넣자 중앙 어긋남이 화면 폭의 12.0%에서 2.4%로 줄었습니다(방법을 고른 바로 그 24쌍에서 잰 값).

### 고치기 전과 고친 뒤 (영상 2)

![같은 구간, 위: 고치기 전, 아래: 고친 뒤](media/04_before_after.webp)

새 화면을 바로 앞 화면에만 맞춰 붙이면 작은 어긋남이 쌓여 같은 혈관이 부채꼴로 겹쳤습니다. ([고치기 전 mp4](media/04_before.mp4), [고친 뒤 mp4](media/04_after.mp4))

- **본 것**: 기준 화면에 직접 맞추고 크기 변화는 없다고 두자 겹침이 줄어 보였고, 20프레임 떨어진 쌍의 어긋남은 중앙 10.5%에서 4.0%로 줄었습니다.
- **한계**: 지도의 정답이 없어 그림을 보고 한 판단이고, 견줄 쌍이 9개뿐이라 통계로 확인되지 않았습니다. 섞은 화면 수가 349장에서 28장으로 준 것도 보탰을 수 있고, 위쪽 가지는 아직 겹칩니다.

### 효과가 없었던 실험: 붉은 빛 가리기 (영상 2)

![붉은 빛을 가린 정합](media/05_glow_mask.webp)

번지는 붉은 빛에 정합기가 맞추느라 '안 움직였다'고 답하는 것은 아닐까 싶어 빛을 가려 봤습니다. ([가리기만 mp4](media/05_glow_mask.mp4), [가리기 + 기준 화면 방식 mp4](media/05_glow_mask_both.mp4))

- **본 것**: 지지되지 않았습니다. 새 가리개가 빛 안으로 비치는 혈관까지 지워, 혈관이 적다며 건너뛴 화면이 3장에서 69장으로 늘었고, 가리기만으로는 나아진 것이 보이지 않았습니다.
- **한계**: 겹침이 줄어 보인 것은 앞의 기준 화면 방식을 함께 쓴 쪽이고, 둘 가운데 무엇이 얼마나 보탰는지 따로 떼어 재지는 않았습니다.

### 안 되는 영상 (영상 3)

![지도가 되지 않은 영상](media/06_failed_video.webp)

둥근 화면이 작고(폭 271픽셀) 흐렸으며, 가운데에 붉은 빛이 떠 있습니다. 화면은 계속 붙었지만 혈관 지도는 줄이 아니라 뿌연 얼룩입니다. 붙였다는 것과 지도가 맞는다는 것은 다릅니다. 실패의 원인은 확인하지 못했습니다. ([원본 mp4](media/06_failed_video.mp4))

## 한계

- 모든 병원에서 된다고 말할 수 없습니다. 처음 보는 병원은 4곳에서 시험했을 뿐입니다.
- 어느 모델이 더 낫다는 순위는 말하지 않습니다.
- 수술 중에 쓸 수 있다고 말할 수 없습니다. 모두 미리 계산한 결과이고, 환자에게 도움이 되는지는 재지 않았습니다.
- 무늬 지우기가 다른 영상에서도 듣는지는 모릅니다. 영상 3개, 24쌍이고 점은 혼자 찍었습니다.

## 누가 무엇을 했나

개인 사이드 프로젝트입니다. 설계와 결정은 본인, 구현과 통계 감사는 AI 도구가 했습니다. 지도 채점에 쓴 같은 곳 점은 본인이 화면을 직접 보고 찍었습니다.

## 폴더 안내

| 폴더 | 내용 |
|---|---|
| [`media/`](media/) | 위의 움직이는 그림과 원본 mp4 |
| [`portfolio/`](portfolio/) | 포트폴리오 PDF |
| [`docs/OVERVIEW.md`](docs/OVERVIEW.md) | 해설: 데이터, 모델, 점수, 지도를 잰 방법 |
| [`code/src/`](code/src/) | 학습·평가(`train.py`, `eval_test.py`), 정합(`reg/`), 의료용 큰 모델 비교(`fm/`) |
| [`tools/figs/`](tools/figs/) | 그림 만드는 코드. 그림에 찍힌 숫자는 [`ledger.py`](tools/figs/ledger.py)에 모았습니다 |
| [`results/`](results/) | 지표 JSON과 그림 |

숫자를 직접 확인하려면: 혈관 겹침은 [`results/test/`](results/test/)의 지표 JSON(검증 `check_val_metrics.json`, 새 수술 `fetreg_metrics.json`, 새 병원과 병원별 `tttsnet_metrics.json`), 의료용 큰 모델 비교는 [`results/fm/fm_out/`](results/fm/fm_out/), 망막 사진 확인은 [`results/coph100/`](results/coph100/)에 있습니다. 혈관 지도 그리기의 숫자(어긋남 %, 24쌍, 349장→28장, 3장→69장)는 공개하지 않은 작업 기록에서 옮긴 값입니다.

코드는 읽을 수 있게 두었고, 돌아간다고 약속하지는 않습니다. 데이터와 모델 가중치가 없고, 경로는 `/path/to/fetreg`로 바꿔 두었습니다. 파이썬 3.12 문법입니다(`tools/figs/more_figs.py`는 f-string 안에 같은 따옴표를 써서 3.11 이하에서는 읽히지 않습니다).

## 데이터 출처와 라이선스

- **코드**: MIT ([LICENSE](LICENSE)). 아래의 영상·사진·그림에는 적용되지 않습니다.
- **사진과 영상의 원자료**는 두 공개 데이터에서 왔고, 원자료의 조건을 따릅니다.
  - FetReg: Bano et al., arXiv 2106.05923 / 2206.12512, UCL Research Data Repository, DOI [10.5522/04/30417166.v1](https://doi.org/10.5522/04/30417166.v1). [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (출처 표시, 비영리, 같은 조건).
  - TTTSNet: Płotka et al., Medical Image Analysis 99, 2025, 103330, Zenodo DOI [10.5281/zenodo.16309259](https://doi.org/10.5281/zenodo.16309259). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (출처 표시).
- **제작자가 더한 것**(모델 예측과 겹치기, 자르기·줄이기, 화면 이어 붙이기, 글자, 도표): CC BY-NC-SA 4.0. FetReg에서 나온 부분은 원자료의 조건과 같은 CC BY-NC-SA 4.0이 그대로 적용됩니다.
- **파일별 사진 출처**:
  - FetReg만: `media/`의 영상과 움직이는 그림 전부, `results/figs/`의 `p03_answers`, `p05_val_models`, `p11_fm`, `p13b_reg_examples`
  - TTTSNet만: `results/figs/p01_cover` (시험용으로 남겨 둔 병원 C의 사진·정답 + 제작자의 모델 예측)
  - 두 데이터가 섞임: `results/figs/p02_problem` (병원 C 사진 = TTTSNet, 지도 = FetReg 영상), 포트폴리오 PDF. 섞인 파일 안에서도 FetReg에서 나온 부분에는 CC BY-NC-SA 4.0의 조건이 그대로 적용되므로, 파일을 통째로 쓰려면 그 조건을 따라야 합니다. TTTSNet 사진만 원 출처에서 따로 가져다 쓴다면 CC BY 4.0을 따르면 됩니다.
  - 사진 없음(도표): `p04_split`, `p07_hospitals_pf`, `p09_seeds`, `p10_verdict`, `p13_preprocess`
- PDF의 각 쪽 아래에 그 쪽 사진의 출처가 적혀 있어, PDF만 따로 돌려도 출처가 따라갑니다. 파일별로 무엇을 바꿨는지와 PDF에 적힌 영상 이름의 대응은 [media/LICENSE.md](media/LICENSE.md)에 있습니다.
- **망막 사진 데이터**: 정합기를 정답이 있는 망막 사진 440쌍에 한 번 더 돌려 봤습니다(포트폴리오 PDF 쪽 16). COph100: Hu et al., Scientific Data 12, 99, 2025, doi:10.1038/s41597-025-04426-w, CC BY 4.0. 사진은 이 저장소에 없고 `results/coph100/`에 숫자만 있습니다.
- **다른 사람의 모델**: 가중치는 이 저장소에 없습니다.
  - U-Net 인코더 ResNet-34(ImageNet 사전학습): segmentation_models_pytorch
  - DINOv2: Oquab et al., 2023 (timm `vit_base_patch14_dinov2.lvd142m`)
  - DINOv3: Siméoni et al., 2025 (timm `vit_base_patch16_dinov3.lvd1689m`)
  - LoFTR: Sun et al., CVPR 2021 (kornia 구현)
  - DISK: Tyszkiewicz et al., NeurIPS 2020, LightGlue: Lindenberger et al., ICCV 2023 (kornia 구현, 정합 방법 비교에 씀)
  - SAM 2.1: Ravi et al., 2024
  - MedSAM: Ma et al., Nature Communications 2024
  - MedSAM2: Ma et al., 2025
