# Lab 06. Hough 원 검출

## 목표

Edge 픽셀과 반지름 후보를 이용해 가능한 원 중심점에 투표하고, 필요하면 HS histogram backprojection으로 대상 색 영역을 확인합니다.

## 구현 순서

1. 이미지 또는 비디오 프레임을 읽습니다.
2. Grayscale 변환, Gaussian blur, Canny edge를 적용합니다.
3. 검출할 반지름 후보 범위를 정합니다.
4. 각 edge 픽셀마다 원 위의 여러 각도를 이용해 가능한 중심점 `(cx, cy)`를 계산합니다.
5. 반지름별 accumulator에 중심점 투표를 누적합니다.
6. 투표 수가 threshold 이상인 중심점을 원 후보로 선택합니다.
7. 너무 가까운 후보는 하나만 남기고 결과 이미지에 원을 그립니다.
8. `--hs-backprojection` 모드에서는 ROI의 HS histogram을 만들고 backprojection 창을 확인합니다.

## 확인 포인트

- `min_radius`, `max_radius`가 실제 원 크기와 맞아야 합니다.
- threshold가 너무 낮으면 가짜 원이 많아지고, 너무 높으면 원을 놓칩니다.
- Edge가 끊겨 있어도 충분한 투표가 모이면 원을 찾을 수 있습니다.
- HS backprojection이 밝은 부분은 선택한 ROI와 색 분포가 비슷한 영역입니다.

## 실행

```bash
python lab06_hough_circles.py
python lab06_hough_circles.py --hs-backprojection
python lab06_hough_circles.py --video E:\cv_data\coin_overlap.mp4
python lab06_hough_circles.py --image path\to\circles_or_coins.jpg
```

## 힌트

- `cv2.HoughCircles()`를 쓰지 않고 직접 accumulator를 만들어보는 것이 실습의 핵심입니다.
- 처리 시간이 길면 angle step을 크게 하거나 반지름 후보 개수를 줄입니다.
