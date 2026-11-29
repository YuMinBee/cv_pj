# Computer Vision Practice Scripts

이 파일은 4일차 커리큘럼에 맞춘 실행 순서 안내입니다.
학생용 구현 안내는 [student_guides/README.md](student_guides/README.md)에서 랩별로 확인합니다.

## 1일차

### 실습 1. OpenCV 설치 확인, RGB 영상 입력/Display

```bash
python lab01_rgb_display.py
```

랩1 영상 데이터의 첫 프레임으로 BGR/RGB 순서 차이 확인:

```bash
python lab01_rgb_display.py --davis-sequence color-run --bgr-check
```

영상이 바뀔 때 RGB 특징 공간 투영 변화 보기:

```bash
python lab01_rgb_display.py --davis-sequence color-run
```

영상 데이터에서 RGB 3차원 특징 공간까지 같이 보기:

```bash
python lab01_rgb_display.py --davis-sequence color-run --rgb-3d
```

영상 데이터에서 Hue-Saturation 특징맵 같이 보기:

```bash
python lab01_rgb_display.py --davis-sequence color-run --hs-map
```

RGB 3차원 공간과 H-S 특징맵을 한 번에 보기:

```bash
python lab01_rgb_display.py --davis-sequence color-run --rgb-3d --hs-map
```

H-S 맵은 원형 색상환 형태입니다. 각도는 Hue, 중심에서의 거리는 Saturation입니다. 점의 색은 원래 픽셀 색으로 표시되므로, 영상이 바뀔 때 색 분포가 어떻게 움직이는지 관찰할 수 있습니다.

짧게 테스트:

```bash
python lab01_rgb_display.py --davis-sequence color-run --rgb-3d --hs-map --max-frames 20 --frame-step 5
```

DAVIS 시퀀스 목록 보기:

```bash
python lab01_rgb_display.py --list-davis
```

일반 동전 영상으로도 가능:

```bash
python lab01_rgb_display.py --video E:\cv_data\coin.mp4
```

정지 이미지의 RGB 특징 공간 산점도로 확인:

```bash
python lab01_rgb_display.py --color-blocks --feature-space
```

창 없이 결과 이미지만 저장:

```bash
python lab01_rgb_display.py --color-blocks --feature-space --no-cv-window
```

직접 이미지 지정:

```bash
python lab01_rgb_display.py --image path\to\image.jpg
```

### 실습 2. 두 이미지 RGB -> HSI 분리와 I 슬라이더 복원

```bash
python lab02_webcam_hsi_i_mean_fixed.py
```

기본 실행은 카카오톡 예제 이미지 두 장을 동시에 띄워 H/S를 비교하고 같은 I 값으로 복원합니다.
명시적으로 이미지 파일을 지정할 수도 있습니다.

```bash
python lab02_webcam_hsi_i_mean_fixed.py --compare-images KakaoTalk_20260628_154932235.jpg KakaoTalk_20260628_154932235_01.jpg
```

두 사진은 밝기가 다르지만 같은 물체이므로, H-S map은 비슷하게 보이는지 확인합니다.
비교 창의 `I x100` 슬라이더를 움직이면 두 사진의 H/S에 같은 I 값을 넣어 복원한 결과도 함께 바뀝니다.
3번째 행의 복원 결과 픽셀을 클릭하면 반대쪽 사진의 같은 위치 픽셀과 BGR 값이 같은지 확인할 수 있습니다.
`same tol` 슬라이더는 거의 같은 픽셀로 볼 허용 오차입니다.

초기 창 크기 지정:

```bash
python lab02_webcam_hsi_i_mean_fixed.py --display-width 640 --display-height 420
```

속도가 느리면 처리 해상도만 낮추기:

```bash
python lab02_webcam_hsi_i_mean_fixed.py --process-width 640
```

기본값은 예제 이미지를 폭 480으로 줄여 표시합니다. 더 크게 보고 싶으면 `--process-width 640`처럼 조절합니다.

## 2일차

### 실습 3. 정지 이미지 Histogram Equalization

```bash
python lab03_webcam_histogram_equalization.py
```

카카오톡 예제 이미지로 실행:

```bash
python lab03_webcam_histogram_equalization.py --image KakaoTalk_20260628_154932235.jpg
```

종료는 영상 창을 클릭한 뒤 `q` 또는 `ESC`입니다. `Ctrl+C`로 끊어도 정상 종료됩니다.
히스토그램 균등화는 영상을 무조건 밝게 만드는 처리가 아니라, 밝기 분포를 넓게 재배치해서 대비를 키우는 처리입니다. 장면에 따라 처리 후 평균 밝기가 낮아질 수 있으므로 화면 상단의 `Y mean` 값을 같이 확인합니다.

창 크기 지정:

```bash
python lab03_webcam_histogram_equalization.py --display-width 960 --display-height 360
```

속도가 느릴 때 처리 해상도 낮추기:

```bash
python lab03_webcam_histogram_equalization.py --process-width 640
```

평균 밝기는 유지하고 대비 변화만 보고 싶을 때:

```bash
python lab03_webcam_histogram_equalization.py --preserve-mean
```

정지 이미지에서 더 자연스러운 지역 히스토그램 균등화와 비교:

```bash
python lab03_webcam_histogram_equalization.py --mode clahe
```

### 실습 4. 동전 개수 카운트

```bash
python lab04_coin_count.py
```

동전 영상 데이터셋으로 테스트:

```bash
python lab04_coin_count.py --video E:\cv_data\coin.mp4
```

결과 저장:

```text
outputs/lab04_coins/coin_count_video.mp4
```

직접 동전 이미지 지정:

```bash
python lab04_coin_count.py --image path\to\coins.jpg
```

처리 흐름:

```text
RGB -> YCrCb -> Y channel -> Otsu threshold -> morphology -> connected components
```

## 3일차

### 실습 5. 직선 찾기

```bash
python lab05_hough_lines.py
```

웹캠 화면에서 실시간으로 직선 성분을 찾습니다.
`Lab05 Hough Controls` 창에서 Canny threshold, Hough vote threshold, 수직/수평 모드를 조절합니다.

```text
mode 0: 전체 직선
mode 1: 수직 성분
mode 2: 수평 성분
```

따로 뜨는 창:

```text
Lab05 Hough Lines: 원본 + 검출 직선
Lab05 Canny: edge 영상
Lab05 rho-theta: Hough accumulator
```

합성 직선 예제:

```bash
python lab05_hough_lines.py --synthetic
```

도로 데이터셋 영상으로 MP4 저장:

```bash
python lab05_hough_lines.py --video
```

### 실습 6. 원 찾기

```bash
python lab06_hough_circles.py
```

HS histogram backprojection을 같이 보고 싶을 때:

```bash
python lab06_hough_circles.py --hs-backprojection
```

사용법:

```text
원/동전 색 영역 드래그 -> s: HS histogram 생성
r: 초기화
q 또는 ESC: 종료
```

겹친 동전 영상 데이터셋으로 테스트:

```bash
python lab06_hough_circles.py --video E:\cv_data\coin_overlap.mp4
```

직접 이미지 지정:

```bash
python lab06_hough_circles.py --image path\to\circles_or_coins.jpg
```

## 4일차

### 실습 7. Webcam에서 손 추적하기

```bash
python lab07_hand_tracking.py
```

사용법:

```text
마우스로 손 영역 드래그 -> s: 추적 시작
b: HS backprojection 창 켜기/끄기
r: 초기화
q 또는 ESC: 종료
```

창 크기 지정:

```bash
python lab07_hand_tracking.py --display-width 960 --display-height 540
```

속도가 느릴 때 처리 해상도 낮추기:

```bash
python lab07_hand_tracking.py --process-width 640
```

추가 버전: 손 이동 경로 남기기

```bash
python lab07_hand_path_drawing.py
```

사용법:

```text
마우스로 손 영역 드래그 -> s: 추적/그리기 시작
c: 경로 지우기
p: 경로 그리기 일시정지/재개
r: 추적과 경로 초기화
q 또는 ESC: 종료
```

## 추가 데모

DAVIS 데이터셋으로 RGB/HSI 특징맵 변화 모니터링:

```bash
python extra_rgb_hsi_feature_monitor.py --davis-video
```

정적 RGB -> HSI 설명 데모:

```bash
python extra_rgb_hsi_feature_monitor.py
```

히스토그램 균등화 정적 설명 데모:

```bash
python extra_histogram_equalization_demo.py
```

## 결과물 폴더

생성된 이미지와 영상은 `outputs/` 아래에 실습별로 정리됩니다.

```text
outputs/
  lab03_hsi/
  lab03_histogram_equalization/
  lab04_coins/
  lab05_hough_lines/
  lab06_hough_circles/
  debug/
  pdf_extract/
```
