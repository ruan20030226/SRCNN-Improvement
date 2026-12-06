# SRCNN-Improvement
Improved SRCNN for image super-resolution using multi-scale feature extraction, attention, and Sobel-based edge-aware reconstruction.

## 프로젝트 소개

SRCNN을 바탕으로 이미지의 밝기(Y) 채널을 3배 확대해 복원하는 기말 프로젝트입니다. 다중 스케일 합성곱, 채널 어텐션, 잔차 학습, Sobel 기반 보정과 에지 손실의 효과를 실험합니다.

## 현재 진행 상황

원본 구조와 여러 개선 모델을 Colab에서 학습하고 PSNR·SSIM 및 복원 이미지를 비교했습니다. 동일한 조건으로 30회 학습한 원본보다 개선 모델 E의 평균 지표가 높았지만, 원본의 사전 학습 가중치보다는 낮았습니다. 반복 확인한 평가 데이터와 단일 시드라는 한계가 있어 결과는 탐색 단계입니다. 자세한 조건과 결과는 [실험 기록](EXPERIMENT_NOTES_KO.md), 모델 설명은 [모델 설계](MODEL_DESIGN_KO.md)를 참고하세요.

## 코드와 시연

- `improved_srcnn.py`: 실험한 개선 모델과 Sobel/Edge Loss 구현.
- `demo_own_model.py`: 학습된 C 모델 가중치로 저해상도 이미지를 3배 복원하는 시연 코드.
- 원본 구현 및 실행 방법: [yjn870/SRCNN-pytorch](https://github.com/yjn870/SRCNN-pytorch), [원본 README](UPSTREAM_README.md), [출처와 사용 상태](UPSTREAM_SOURCE.md).

시연 코드에는 Python, PyTorch, NumPy, Pillow와 별도의 C 모델 가중치가 필요합니다. 학습 가중치와 평가 이미지는 아직 이 저장소에 포함하지 않았습니다. 가중치를 준비한 뒤 다음과 같이 실행합니다.

```bash
python demo_own_model.py input.png --weights path/to/srcnn_C_30epochs.pth --output demo_output
```

현재 시연 코드는 실험용 C 모델에 해당하며, 최근 화질 중심 E/통합 모델의 시연은 아직 준비 중입니다. 실험 이미지·데이터·원본 사전 학습 가중치의 공개 사용 범위는 별도로 확인해야 합니다.
