# SRCNN-Improvement
Improved SRCNN for image super-resolution using multi-scale feature extraction, attention, and Sobel-based edge-aware reconstruction.

## 프로젝트 소개

SRCNN을 바탕으로 이미지의 밝기(Y) 채널을 3배 확대해 복원하는 기말 프로젝트입니다. 다중 스케일 합성곱, 채널 어텐션, 잔차 학습, Sobel 기반 보정과 에지 손실의 효과를 실험합니다.

## 현재 진행 상황

Colab에서 원본과 개선 모델을 학습하고 PSNR·SSIM과 복원 이미지를 비교했습니다. 같은 조건으로 30회 학습한 비교에서는 E 모델이 원본 구조보다 높았습니다. 이후 잔차 블록을 늘리고 데이터 증강을 적용한 모델은 Set5 평균에서 사전 학습 원본을 소폭 넘었습니다. 원본 사전 학습의 조건은 다르며, Set5를 반복 확인하고 한 시드로 진행한 탐색 결과입니다. 학습 조건과 모델별 결과는 [실험 기록](EXPERIMENT_NOTES_KO.md), 구조는 [모델 설명](MODEL_DESIGN_KO.md)에 정리했습니다.

## 이미지 복원 시연

[`SRCNN_이미지_복원_시연.ipynb`](SRCNN_이미지_복원_시연.ipynb)을 Google Colab에서 열고 셀을 위에서부터 실행합니다. 모델 준비가 끝나면 이미지를 선택하거나 예제를 사용해 아래 방법을 시험할 수 있습니다.

- 일반 Bicubic 3배 확대
- 원본 SRCNN
- 직접 학습한 SRCNN 개선 모델
- 사전 학습된 SwinIR-M

복원 결과는 일반 확대한 이미지와 나란히 표시합니다. 선택한 모델에 8방향 회전·뒤집기 앙상블을 적용할 수 있으며 복원 시간이 더 걸립니다. 긴 쪽이 512픽셀 이하인 입력을 사용하세요. 정답 이미지가 없는 사진에는 PSNR·SSIM을 표시하지 않습니다.

처음 실행할 때 원본 SRCNN 및 SwinIR 공식 가중치를 내려받습니다. 우리 모델 가중치는 `weights/augmentation_inference.pth`에서 불러오며 자동 다운로드가 되지 않으면 파일을 직접 선택할 수 있습니다. 런타임이 새로 시작되면 준비 셀을 다시 실행해야 합니다. SwinIR은 외부 사전 학습 모델이며 직접 학습한 SRCNN 개선 모델과 구분해 표시합니다.

## 주요 파일

- `improved_srcnn.py`, `deeper_srcnn.py`: 다중 스케일, Attention, 잔차 블록 및 Sobel 보정 모델.
- `sr_demo.py`, `colab_ui.py`: 복원과 시연 화면 코드.
- `weights/augmentation_inference.pth`: 데이터 증강을 사용해 직접 학습한 모델의 추론용 가중치.
- `results/synthetic_check.csv`: 새로 만든 합성 이미지 5장의 비교 결과. 자연 사진 결과를 대표하지 않습니다.
- `demo_own_model.py`: 초기 C 모델 시연 코드. 최종 증강 모델은 위 Colab 노트북에서 실행합니다.

원본 구현과 사용 방법은 [yjn870/SRCNN-pytorch](https://github.com/yjn870/SRCNN-pytorch), 원본 코드를 보관한 상태와 출처는 [UPSTREAM_SOURCE.md](UPSTREAM_SOURCE.md)를 참고하세요. SwinIR은 [공식 저장소](https://github.com/JingyunLiang/SwinIR)의 코드와 가중치를 사용합니다.
