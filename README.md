# Computer Vision Labs — OpenCV로 직접 구현하는 영상처리 7단계

색 공간 변환부터 Hough 변환, Mean Shift 추적까지 고전 컴퓨터비전 알고리즘을 **라이브러리 블랙박스 없이 NumPy로 직접 구현**하고, 웹캠·실제 영상 데이터로 실시간 검증하는 4일 과정 실습 프로젝트입니다.

## 프로젝트 배경

- 컴퓨터비전 강의의 **조교로서 실습 7종과 학생용 가이드를 직접 설계·제작**했습니다.
- 이 실습 자료로 실제 4일 과정 수업을 진행했고, 이후 지도 교수님과 함께 **현대자동차그룹 청년 직무역량 강화 프로그램 HINT(HMG Incubation of New Talent) 2기 특강**(2026년 2학기, 대구무역회관)에서도 같은 실습을 운영했습니다.

> 핵심 원칙: `cv2.HoughLines`, `cv2.equalizeHist` 같은 함수를 바로 쓰는 대신 **accumulator, CDF, HSI 변환 공식을 직접 코딩**해 중간 결과(edge, 투표 공간, 히스토그램)를 화면에 띄우고, 마지막에 OpenCV 내장 함수와 결과를 비교합니다.

<p align="center">
  <img src="docs/images/lab06_hough_circles.gif" width="49%" alt="Hough circle detection on overlapping coins">
  <img src="docs/images/lab04_coin_count.gif" width="32%" alt="Coin counting pipeline">
</p>

---

## 결과 미리보기

| Lab | 결과 |
|---|---|
| **Lab 01** RGB 3D / H-S 특징 공간 (DAVIS `color-run`) | ![RGB/HS feature space](docs/images/lab01_rgb_hs_feature_space.gif) |
| **Lab 05** 직접 구현한 Hough accumulator로 차선 검출 | ![Hough lines](docs/images/lab05_hough_lines.gif) |
| **Lab 06** 반지름 후보별 원 Hough 투표 → 겹친 동전 검출 | ![Hough circles](docs/images/lab06_hough_circles.gif) |
| **Lab 04** YCrCb → Otsu → Morphology → CCL 동전 카운트 | <img src="docs/images/coin_count_result.png" width="420"> |

---

## 실습 구성

| 일차 | Lab | 주제 | 직접 구현한 부분 | 코드 |
|:-:|:-:|---|---|---|
| 1 | 01 | RGB 영상 입력 / BGR·RGB 채널 순서 / RGB 3D·H-S 특징 공간 시각화 | 프레임별 색 분포 산점도, 원형 H-S 색상환 맵 | [lab01_rgb_display.py](lab01_rgb_display.py) |
| 1 | 02 | RGB → HSI → I 조절 → RGB 복원 | `rgb_to_hsi` / `hsi_to_rgb` 공식 구현, 밝기가 다른 두 사진에 같은 I를 주입해 색-밝기 분리 검증 | [lab02_webcam_hsi_i_mean_fixed.py](lab02_webcam_hsi_i_mean_fixed.py) |
| 2 | 03 | Histogram Equalization / CLAHE | histogram → CDF → 매핑 테이블, 평균 밝기 보존 모드 | [lab03_webcam_histogram_equalization.py](lab03_webcam_histogram_equalization.py) |
| 2 | 04 | 동전 개수 세기 | YCrCb Y채널 Otsu 이진화 + Morphology + Connected Component Labeling | [lab04_coin_count.py](lab04_coin_count.py) |
| 3 | 05 | Hough 직선 검출 | (ρ, θ) accumulator와 peak 탐색을 NumPy로 구현, 수직/수평 필터, 실시간 accumulator 뷰 | [lab05_hough_lines.py](lab05_hough_lines.py) |
| 3 | 06 | Hough 원 검출 | 반지름 후보별 중심 투표 accumulator, HS histogram backprojection | [lab06_hough_circles.py](lab06_hough_circles.py) |
| 4 | 07 | Mean Shift 손 추적 / 공중 경로 그리기 | 드래그 ROI → HS 히스토그램 → backprojection → `meanShift`, 궤적 누적 | [lab07_hand_tracking.py](lab07_hand_tracking.py), [lab07_hand_path_drawing.py](lab07_hand_path_drawing.py) |

추가 데모: [extra_rgb_hsi_feature_monitor.py](extra_rgb_hsi_feature_monitor.py) (HSI 채널 히스토그램 모니터링), [extra_histogram_equalization_demo.py](extra_histogram_equalization_demo.py) (균등화 단계별 시각화)

---

## 기술 포인트

**1. "속이 보이는" Hough 변환**
각 edge 픽셀이 (ρ, θ) 공간에 그리는 사인 곡선을 직접 누적해 accumulator를 만들고, 밝은 peak 하나가 영상 속 직선 하나라는 것을 실시간 창(`Lab05 rho-theta`)으로 보여줍니다. 원 검출도 반지름 후보마다 중심 투표 공간을 따로 만들어, 겹친 동전처럼 어려운 경우에도 검출 과정을 추적할 수 있습니다.

**2. 색과 밝기의 분리 검증 (HSI)**
같은 물체를 밝기만 다르게 찍은 사진 두 장을 HSI로 분해한 뒤, H/S는 그대로 두고 동일한 I를 넣어 복원합니다. 복원 결과 픽셀을 클릭하면 반대쪽 사진의 같은 위치 BGR 값과 비교되어, "HSI는 색 정보와 밝기 정보가 분리된다"는 이론을 수치로 확인합니다.

**3. 실험 가능한 인터페이스**
모든 실습은 웹캠 / 이미지 / 동영상 / 합성 영상 입력을 CLI 옵션으로 전환할 수 있고, trackbar로 Canny·Hough 임계값, I 값 등을 실시간 조절합니다. 결과는 MP4로 저장할 수 있습니다.

**4. 강의용 문서화**
[student_guides/](student_guides/)에 랩별 `목표 / 구현 순서 / 확인 포인트` 가이드를 두어, 학생이 완성 코드를 따라 치지 않고 단계별 중간 결과를 확인하며 직접 구현할 수 있게 했습니다.

---

## 실행 방법

```bash
pip install -r requirements.txt

python lab01_rgb_display.py --color-blocks --feature-space
python lab02_webcam_hsi_i_mean_fixed.py          # 예제 사진 2장 HSI 비교
python lab03_webcam_histogram_equalization.py --mode clahe
python lab04_coin_count.py                       # 합성 동전 이미지
python lab05_hough_lines.py --synthetic          # 합성 직선 예제
python lab06_hough_circles.py
python lab07_hand_tracking.py                    # 웹캠 필요
```

- 웹캠 창에서는 `q` 또는 `ESC`로 종료합니다.
- 느리면 `--process-width 640`으로 처리 해상도를 낮춥니다.
- 일정별 전체 실행 옵션은 [COURSE_LABS.md](COURSE_LABS.md)에 정리되어 있습니다.
- DAVIS·동전·도로 영상 데이터셋은 용량 문제로 저장소에 포함하지 않았습니다. `--video`, `--image` 옵션으로 직접 데이터를 지정할 수 있으며, 데이터셋 없이도 웹캠·합성 영상·예제 사진으로 모든 실습을 실행할 수 있습니다.

## 프로젝트 구조

```text
.
├── lab01_rgb_display.py ~ lab07_hand_path_drawing.py   # 실습 코드
├── extra_*.py                                          # 추가 설명용 데모
├── student_guides/                                     # 학생용 랩별 구현 가이드
├── docs/images/                                        # README 결과 이미지
├── *.jpg                                               # 실습 예제 사진 (Lab 02/03, 동전)
├── COURSE_LABS.md                                      # 4일 커리큘럼별 실행 안내
└── requirements.txt
```

## Tech Stack

Python · OpenCV · NumPy · Matplotlib · scikit-image
