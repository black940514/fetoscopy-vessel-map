# 태아경 수술 영상에서 혈관 segmentation과 혈관 지도 그리기

뱃속 태아를 수술할 때 쓰는 내시경은 동전만 한 둥근 화면만 보여 줍니다. 그 영상에서 컴퓨터가 태반의 혈관을 찾게 하고("혈관 segmentation"), 찾은 혈관을 이어 붙여 넓은 지도로 그려 본("혈관 지도 그리기") 개인 사이드 프로젝트입니다.

![좁은 수술 화면에서 혈관을 찾고, 화면을 이어 붙여 혈관 지도를 그린다](results/figs/p02_problem.png)

| 한 일 | 결과 |
|---|---|
| 혈관 segmentation | 한 번도 본 적 없는 병원 4곳의 수술 18건에서 정답과 75~78% 겹쳤습니다. 가장 안 된 병원은 61~66%였습니다. |
| 혈관 지도 그리기 | 영상 세 개로 해 봤습니다. 하나는 지도가 이어졌고, 하나는 고쳐서 나아졌고, 하나는 끝내 안 됐습니다. |

[포트폴리오 PDF (23쪽)](portfolio/fetreg_portfolio.pdf) · [해설 문서](docs/OVERVIEW.md) · [영상 원본](media/) · [코드](code/src/)

<details>
<summary>English summary</summary>

A personal side project on fetoscopic surgery video, using the public FetReg and TTTSNet data. It does two things: it segments placental vessels, and it stitches the frames into a wider vessel map.

Segmentation was tested on 18 surgeries from 4 hospitals that were never used in training. Vessel IoU was 0.75 to 0.78, and 0.61 to 0.66 at the weakest hospital.

Stitching has no ground truth. Frame-to-frame alignment was measured on matching points marked by hand (3 videos, 24 pairs), and the maps were judged by eye. Of the three videos, one map held together, one improved after a fix, and one failed.

</details>

## 문제

쌍둥이 수혈 증후군은 두 태아가 태반의 혈관으로 이어져 피가 한쪽으로 쏠리는 병입니다. 치료하려면 가는 내시경(태아경)을 넣어 이어진 혈관을 찾고 레이저로 막아야 합니다.

의사가 볼 수 있는 것은 아래 영상의 동전만 한 둥근 화면이 전부입니다. 카메라를 움직이면 방금 본 곳은 화면 밖으로 나가므로, 의사는 어느 혈관을 이미 봤는지 기억하면서 태반을 훑어야 합니다. 게다가 화면은 흐리고, 붉은 빛이 번지고, 카메라의 격자 무늬가 깔리고, 혈관은 가늡니다. 움직이는 그림을 누르면 원본 mp4가 열립니다.

[![실제 수술 화면](media/01_surgery_view.webp)](media/01_surgery_view.mp4)

## 1. 혈관 segmentation

사람이 혈관을 칠해 둔 사진을 많이 보여 주고 따라 칠하게 하는 방식으로 가르쳤습니다. 가르치는 데 쓴 것은 병원 두 곳(A·B)의 수술 15건입니다. 아래 영상의 왼쪽이 원본, 오른쪽이 컴퓨터가 혈관이라고 칠한 결과입니다.

[![원본과 모델이 찾은 혈관](media/02_vessel_overlay.webp)](media/02_vessel_overlay.mp4)

점수는 "혈관 겹침"(IoU) 하나로 적었습니다. 사람이 칠한 정답과 컴퓨터가 칠한 곳이 겹치는 비율이고, 1이면 똑같고 0이면 하나도 겹치지 않습니다. 가는 혈관은 조금만 비껴 칠해도 이 점수가 크게 깎입니다.

### 처음 보는 병원에서도 찾는가

병원이 바뀌면 장비와 화질이 달라져서, 한 병원에서 잘 되던 것이 다른 병원에서는 틀리는 일이 흔합니다. 그래서 병원 4곳의 수술 18건은 가르칠 때 한 번도 쓰지 않고 시험용으로 남겨 두었습니다.

| 시험한 곳 | 혈관 겹침(IoU) |
|---|---|
| 처음 보는 병원 4곳, 수술 18건 | 0.75~0.78 |
| 그중 가장 낮은 병원 E | 0.61~0.66 |

범위로 적은 것은 칠하는 방식을 네 가지로 해 봤기 때문입니다. 가르친 모델이 세 종류(U-Net, DINOv2, DINOv3)이고, 그중 둘(U-Net과 DINOv2)의 답을 평균한 것이 하나 더 있습니다. 새 병원의 정답은 다른 기관이 다른 기준으로 칠한 것이라, 가르친 병원 안에서 잰 점수와 바로 견줄 수는 없습니다.

병원 E의 영상은 화면 전체에 격자 무늬가 깔려 있습니다. 점수가 낮은 것이 무늬 때문이라고 짐작하지만 따로 확인하지는 않았습니다.

### 이미 만들어진 의료용 큰 모델을 쓰면

MedSAM과 MedSAM2는 의료 사진으로, SAM 2.1은 일반 사진으로 미리 가르쳐 둔 공개 모델입니다. 이 모델들을 추가로 가르치지 않고 그대로 써 봤는데, 확인용 영상 3건에서는 직접 가르친 쪽이 더 높았습니다. 두 모델 평균이 0.68이었고, 그 결과를 힌트로 주어 MedSAM2가 다듬게 하면 0.60이었습니다.

## 2. 혈관 지도 그리기

화면을 이어 붙이려면 카메라가 얼마나 움직였는지를 알아내 두 화면을 포개야 합니다. 아래 세 칸 가운데 왼쪽은 지금 카메라에 보이는 화면과 찾은 혈관(초록), 가운데는 지금까지의 화면을 이어 붙인 것(노란 선이 지금 화면의 자리), 오른쪽은 찾은 혈관만 이어 붙인 혈관 지도입니다(영상 1). 미리 계산해 둔 결과를 재생한 것이고 수술 중에 바로 그려지는 것은 아닙니다.

[![잘 되는 영상의 혈관 지도: 지금 화면과 찾은 혈관, 이어 붙인 화면, 혈관 지도](media/03_vessel_map_good.webp)](media/03_vessel_map_good.mp4)

이 일은 정답이 따로 없습니다. 그래서 두 화면에서 같은 혈관 지점을 직접 찍어 두고, 컴퓨터가 포갠 뒤 그 점들이 얼마나 떨어져 있는지를 쟀습니다(영상 3개, 24쌍). 떨어진 거리는 화면 폭에 대한 비율로 적었습니다.

포개는 방법을 바꾸는 것보다 카메라에 붙은 무늬를 먼저 지우는 일이 훨씬 컸습니다. 이 무늬는 화면이 움직여도 같은 자리에 있어서, 컴퓨터가 무늬끼리 맞추고는 "안 움직였다"고 답합니다. 안경에 묻은 얼룩과 비슷합니다. 밝기로 포개는 방법에 무늬 지우기와 넓게 찾기를 함께 넣자, 어긋난 거리의 중앙값이 화면 폭의 12.0%에서 2.4%로 줄었습니다. 방법을 고를 때 쓴 바로 그 24쌍에서 잰 값입니다.

### 고치기 전과 고친 뒤 (영상 2)

새 화면을 바로 앞 화면에만 맞춰 붙였더니, 한 번의 어긋남은 작아도 수백 번 쌓여서 같은 혈관이 부채꼴로 여러 겹 그려졌습니다. 아래 그림의 위가 고치기 전, 아래가 고친 뒤입니다([고치기 전 mp4](media/04_before.mp4) · [고친 뒤 mp4](media/04_after.mp4)).

![같은 구간, 위: 고치기 전, 아래: 고친 뒤](media/04_before_after.webp)

기준이 되는 화면을 정해 거기에 직접 맞추고 크기 변화는 없다고 두자 겹침이 줄어 보였습니다. 20프레임 떨어진 쌍의 어긋남도 중앙 10.5%에서 4.0%로 줄었습니다.

다만 지도에는 정답이 없어서 그림을 보고 한 판단이고, 견줄 쌍이 9개뿐이라 통계로 확인되지는 않았습니다. 섞은 화면 수가 349장에서 28장으로 준 것도 겹침이 줄어 보이는 데 보탰을 수 있습니다. 위쪽 가지는 아직 겹칩니다.

### 효과가 없었던 실험: 붉은 빛 가리기 (영상 2)

영상 2의 뒤쪽에는 붉은 빛이 크게 번집니다. 컴퓨터가 이 빛에 맞추느라 "안 움직였다"고 답하는 것은 아닐까 싶어서, 빛이 있는 곳을 가리고 포개 봤습니다([가리기 + 기준 화면 방식 mp4](media/05_glow_mask_both.mp4)).

[![붉은 빛을 가린 정합](media/05_glow_mask.webp)](media/05_glow_mask.mp4)

이 짐작은 맞지 않았습니다. 가리개가 빛 안으로 비쳐 보이는 혈관까지 지웠고, 혈관이 적다는 이유로 건너뛴 화면이 3장에서 69장으로 늘었습니다. 가리기만으로는 나아진 것이 보이지 않았습니다.

겹침이 줄어 보인 것은 앞의 기준 화면 방식을 함께 쓴 쪽입니다. 둘 가운데 무엇이 얼마나 보탰는지는 따로 떼어 재지 않았습니다.

### 안 되는 영상 (영상 3)

이 영상은 둥근 화면이 작고(폭 271픽셀) 흐리며, 가운데에 붉은 빛이 떠 있습니다. 화면은 계속 이어 붙었지만 혈관 지도에는 줄이 보이지 않고 뿌연 얼룩만 남았습니다. 화면이 붙었다고 해서 지도가 맞는 것은 아니었습니다. 왜 안 됐는지는 확인하지 못했습니다.

[![지도가 되지 않은 영상](media/06_failed_video.webp)](media/06_failed_video.mp4)

## 한계

- 모든 병원에서 된다고 말할 수 없습니다. 처음 보는 병원은 4곳에서 시험했을 뿐입니다.
- 어느 모델이 더 낫다는 순위는 말하지 않습니다.
- 수술 중에 쓸 수 있다고 말할 수 없습니다. 모두 미리 계산한 결과이고, 환자에게 도움이 되는지는 재지 않았습니다.
- 무늬 지우기가 다른 영상에서도 듣는지는 모릅니다. 영상 3개, 24쌍이고 점은 혼자 찍었습니다.

## 누가 무엇을 했나

개인 사이드 프로젝트입니다. 설계와 결정은 본인, 구현과 통계 감사는 AI 도구가 했습니다. 지도 채점에 쓴 같은 곳 점은 본인이 화면을 직접 보고 찍었습니다.

## 낱말 풀이

| 낱말 | 뜻 |
|---|---|
| 태아경 | 임신부의 배에 넣는 가는 내시경 |
| segmentation | 사진의 점(픽셀)마다 혈관인지 아닌지 가려 칠하는 일 |
| 모델 | 사진을 넣으면 답(여기서는 혈관을 칠한 그림)을 내는 프로그램 |
| 학습 | 사람이 정답을 칠해 둔 사진을 보여 주며 따라 칠하게 하는 일. 위에서는 "가르친다"고 썼습니다 |
| 혈관 겹침(IoU) | 정답과 모델의 칠이 겹친 넓이를 둘을 합친 넓이로 나눈 값. 1이면 똑같음 |
| 정합 | 두 화면에서 같은 곳이 겹치도록 한쪽을 옮겨 포개는 일 |
| 프레임 | 영상을 이루는 사진 한 장 |
| 중앙값 | 값들을 크기 순으로 세웠을 때 가운데 값 |

## 폴더 안내

| 폴더 | 내용 |
|---|---|
| [`media/`](media/) | 위의 움직이는 그림과 원본 mp4 |
| [`portfolio/`](portfolio/) | 포트폴리오 PDF |
| [`docs/OVERVIEW.md`](docs/OVERVIEW.md) | 해설: 데이터, 모델, 점수, 지도를 잰 방법 |
| [`code/src/`](code/src/) | 학습·평가(`train.py`, `eval_test.py`), 정합(`reg/`), 의료용 큰 모델 비교(`fm/`) |
| [`tools/figs/`](tools/figs/) | 그림 만드는 코드. 그림에 찍힌 숫자는 [`ledger.py`](tools/figs/ledger.py)에 모았습니다 |
| [`results/`](results/) | 지표 JSON과 그림 |

<details>
<summary>숫자를 직접 확인하려면, 코드를 돌리려면</summary>

혈관 겹침은 [`results/test/`](results/test/)의 지표 JSON(검증 `check_val_metrics.json`, 새 수술 `fetreg_metrics.json`, 새 병원과 병원별 `tttsnet_metrics.json`), 의료용 큰 모델 비교는 [`results/fm/fm_out/`](results/fm/fm_out/), 망막 사진 확인은 [`results/coph100/`](results/coph100/)에 있습니다. 혈관 지도 그리기의 숫자(어긋남 %, 24쌍, 349장→28장, 3장→69장)는 공개하지 않은 작업 기록에서 옮긴 값입니다.

코드는 읽을 수 있게 두었고, 돌아간다고 약속하지는 않습니다. 데이터와 모델 가중치가 없고, 경로는 `/path/to/fetreg`로 바꿔 두었습니다. 파이썬 3.12 문법입니다(`tools/figs/more_figs.py`는 f-string 안에 같은 따옴표를 써서 3.11 이하에서는 읽히지 않습니다).

</details>

## 데이터 출처와 라이선스

코드는 MIT입니다([LICENSE](LICENSE)). 영상·사진·그림에는 적용되지 않고, 원자료의 조건을 따릅니다. FetReg에서 나온 것은 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)(출처 표시, 비영리, 같은 조건), TTTSNet에서 나온 것은 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)(출처 표시)입니다.

<details>
<summary>출처, 파일별 조건, 쓴 모델</summary>

- FetReg: Bano et al., arXiv 2106.05923 / 2206.12512, UCL Research Data Repository, DOI [10.5522/04/30417166.v1](https://doi.org/10.5522/04/30417166.v1). CC BY-NC-SA 4.0.
- TTTSNet: Płotka et al., Medical Image Analysis 99, 2025, 103330, Zenodo DOI [10.5281/zenodo.16309259](https://doi.org/10.5281/zenodo.16309259). CC BY 4.0.

제작자가 더한 것(모델 예측과 겹치기, 자르기·줄이기, 화면 이어 붙이기, 글자, 도표)은 CC BY-NC-SA 4.0입니다. FetReg에서 나온 부분에는 원자료의 조건과 같은 CC BY-NC-SA 4.0이 그대로 적용됩니다.

파일별 사진 출처는 다음과 같습니다.

- FetReg만: `media/`의 영상과 움직이는 그림 전부, `results/figs/`의 `p03_answers`, `p05_val_models`, `p11_fm`, `p13b_reg_examples`
- TTTSNet만: `results/figs/p01_cover` (시험용으로 남겨 둔 병원 C의 사진·정답 + 제작자의 모델 예측)
- 두 데이터가 섞임: `results/figs/p02_problem` (병원 C 사진 = TTTSNet, 지도 = FetReg 영상), 포트폴리오 PDF. 섞인 파일 안에서도 FetReg에서 나온 부분에는 CC BY-NC-SA 4.0의 조건이 그대로 적용되므로, 파일을 통째로 쓰려면 그 조건을 따라야 합니다. TTTSNet 사진만 원 출처에서 따로 가져다 쓴다면 CC BY 4.0을 따르면 됩니다.
- 사진 없음(도표): `p04_split`, `p07_hospitals_pf`, `p09_seeds`, `p10_verdict`, `p13_preprocess`

PDF의 각 쪽 아래에 그 쪽 사진의 출처가 적혀 있어, PDF만 따로 돌려도 출처가 따라갑니다. 파일별로 무엇을 바꿨는지는 [media/LICENSE.md](media/LICENSE.md)에 있습니다.

망막 사진 데이터도 한 번 썼습니다. 포개는 방법을 정답이 있는 망막 사진 440쌍에 한 번 더 돌려 본 것입니다(포트폴리오 PDF 쪽 16). COph100: Hu et al., Scientific Data 12, 99, 2025, doi:10.1038/s41597-025-04426-w, CC BY 4.0. 사진은 이 저장소에 없고 `results/coph100/`에 숫자만 있습니다.

다른 사람이 만든 모델을 썼고, 그 가중치는 이 저장소에 없습니다.

- U-Net 인코더 ResNet-34(ImageNet 사전학습): segmentation_models_pytorch
- DINOv2: Oquab et al., 2023 (timm `vit_base_patch14_dinov2.lvd142m`)
- DINOv3: Siméoni et al., 2025 (timm `vit_base_patch16_dinov3.lvd1689m`)
- LoFTR: Sun et al., CVPR 2021 (kornia 구현)
- DISK: Tyszkiewicz et al., NeurIPS 2020, LightGlue: Lindenberger et al., ICCV 2023 (kornia 구현, 정합 방법 비교에 씀)
- SAM 2.1: Ravi et al., 2024
- MedSAM: Ma et al., Nature Communications 2024
- MedSAM2: Ma et al., 2025

</details>
