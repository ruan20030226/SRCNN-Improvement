# SRCNN 이미지 초해상도 개선

작은 이미지를 3배 확대할 때 흐려지는 윤곽선과 세부 표현을 개선하기 위해 SRCNN을 수정하고 결과를 비교한 기말 프로젝트입니다. 직접 학습한 개선 모델과 원본 SRCNN, 외부 사전 학습 모델인 SwinIR을 함께 시험할 수 있습니다.

## 어떻게 개선했나

원본 SRCNN은 확대된 이미지의 밝기 정보를 세 개의 합성곱 계층으로 처리합니다. 이번 프로젝트에서는 다음 방법을 적용하고 단계별로 실험했습니다.

- **다중 스케일:** 3×3과 5×5 필터로 서로 다른 범위의 특징을 살펴봅니다.
- **채널 어텐션:** 추출된 특징 중 복원에 필요한 특징에 더 비중을 둡니다.
- **잔차 학습:** 확대 이미지 전체를 다시 만드는 대신 필요한 보정값을 학습합니다.
- **Sobel 에지 보정과 에지 손실:** 윤곽선의 강도로 보정량을 조절하고, 학습할 때 정답과 윤곽선 차이도 고려합니다.
- **데이터 증강과 8방향 앙상블:** 학습 이미지를 회전·뒤집어 사용하고, 추론 시 여러 방향의 결과를 평균하는 방법을 비교했습니다.

모델마다 적용한 방법과 학습 조건이 다릅니다. 구조를 바꾼 효과와 학습량의 효과를 모든 실험에서 따로 구분할 수는 없습니다. 자세한 내용은 [모델 구조](MODEL_DESIGN_KO.md)와 [실험 기록](EXPERIMENT_NOTES_KO.md)을 참고하세요.

## 주요 결과

동일한 Set5 3배 저해상도 입력을 사용하고 밝기(Y) 채널 전체 영역에서 이미지별 결과를 구한 뒤 평균했습니다.

| 방법 | 평균 PSNR (dB) | 평균 SSIM |
| --- | ---: | ---: |
| 사전 학습 원본 SRCNN | 32.6668 | 0.9188 |
| 직접 학습한 개선 모델 | 32.7244 | 0.9194 |
| 개선 모델 + 8방향 앙상블 | 32.8240 | 0.9207 |
| 외부 사전 학습 SwinIR-M + 앙상블 | 34.9282 | 0.9403 |

개선 모델은 이 조건에서 원본보다 평균 PSNR이 약 0.06 dB 높았고, 앙상블을 사용하면 개선 모델 단독보다 약 0.10 dB 높았습니다. 원본의 사전 학습 조건은 다르며, Set5는 개발 중 반복 확인한 데이터이므로 독립적인 최종 검증 결과는 아닙니다. SwinIR-M은 가져온 외부 사전 학습 모델로, 직접 개선한 SRCNN의 성과와 구분해야 합니다.

학습 후 새로 만든 도형·선·글자 합성 이미지 5장에서도 확인했습니다. 원본과 개선 모델의 평균 PSNR은 각각 25.9563 dB, 26.2820 dB였습니다. 이 결과는 합성 이미지에 한정되며 자연 사진의 성능을 대표하지 않습니다. 자세한 조건은 [보고서 초안](REPORT_DRAFT_KO.md)에 정리했습니다.

![합성 이미지 복원 비교](results/synthetic_comparison.png)

## Colab에서 시연하기

[Colab에서 이미지 복원 시연 열기](https://colab.research.google.com/github/ruan20030226/SRCNN-Improvement/blob/main/SRCNN_%EC%9D%B4%EB%AF%B8%EC%A7%80_%EB%B3%B5%EC%9B%90_%EC%8B%9C%EC%97%B0.ipynb)

1. 노트북을 열고 **모두 실행**을 누릅니다. 처음에는 모델 코드와 가중치를 내려받습니다.
2. 준비가 끝나면 이미지를 선택하거나 **예제 이미지 사용**을 누릅니다. 입력 이미지의 긴 쪽은 512픽셀 이하여야 합니다.
3. 복원 방식을 선택하고 **복원하기**를 누릅니다. 일반 확대 결과와 선택한 방법의 결과가 나란히 표시됩니다.
4. **결과 다운로드**를 누르면 복원 이미지를 저장할 수 있습니다.

일반 Bicubic 확대, 원본 SRCNN, 직접 학습한 개선 모델, 사전 학습 SwinIR-M을 선택할 수 있습니다. 8방향 앙상블은 복원 시간이 더 걸립니다. GPU가 없어도 CPU로 실행할 수 있지만, 이미지와 모델에 따라 시간이 오래 걸릴 수 있습니다. 정답 이미지가 없는 사진에는 PSNR·SSIM을 표시하지 않습니다. 런타임이 새로 시작되면 준비 셀을 다시 실행해야 합니다.

## 주요 파일

- [SRCNN_이미지_복원_시연.ipynb](SRCNN_이미지_복원_시연.ipynb): 이미지 복원 시연 노트북
- [improved_srcnn.py](improved_srcnn.py), [deeper_srcnn.py](deeper_srcnn.py): 개선 모델과 실험 구조
- [sr_demo.py](sr_demo.py), [colab_ui.py](colab_ui.py): 복원 처리와 시연 화면
- [weights/augmentation_inference.pth](weights/augmentation_inference.pth): 직접 학습한 개선 모델 가중치
- [REPORT_DRAFT_KO.md](REPORT_DRAFT_KO.md), [EXPERIMENT_NOTES_KO.md](EXPERIMENT_NOTES_KO.md): 보고서 초안과 실험 기록
- [results/synthetic_check.csv](results/synthetic_check.csv): 합성 이미지별 평가 결과

## 참고 자료

- SRCNN 참고 구현: [yjn870/SRCNN-pytorch](https://github.com/yjn870/SRCNN-pytorch). 원본 출처와 저장 상태는 [UPSTREAM_SOURCE.md](UPSTREAM_SOURCE.md)에 기록했습니다.
- SwinIR 코드와 사전 학습 모델: [JingyunLiang/SwinIR](https://github.com/JingyunLiang/SwinIR). 시연에서 사용하는 SwinIR-M은 외부 공식 가중치입니다.
