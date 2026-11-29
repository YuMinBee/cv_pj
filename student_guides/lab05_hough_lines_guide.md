# Lab 05. Hough 직선 검출

## 목표

웹캠 화면의 Edge 픽셀들이 Hough 공간에 투표하는 과정을 직접 구현하고, accumulator의 피크로 직선을 찾습니다.

## 구현 순서

1. 웹캠 프레임을 읽습니다.
2. Grayscale 변환 후 Canny edge를 구합니다.
3. 가능한 theta 범위를 정합니다.
4. 각 edge 픽셀 `(x, y)`에 대해 `rho = x cos(theta) + y sin(theta)`를 계산합니다.
5. 계산된 `(rho, theta)` 위치에 accumulator 투표를 누적합니다.
6. accumulator에서 큰 값의 피크를 찾습니다.
7. 찾은 `(rho, theta)`를 다시 이미지 위의 직선으로 그립니다.
8. 트랙바로 Canny threshold, vote threshold, 수직/수평 필터를 조절합니다.

## 확인 포인트

- 영상 속 직선 하나는 accumulator의 밝은 점 하나로 나타납니다.
- 직선 수가 늘어나면 accumulator의 피크도 늘어납니다.
- `mode=1`은 수직 성분, `mode=2`는 수평 성분만 남깁니다.
- `Lab05 Canny`와 `Lab05 rho-theta` 창을 같이 보면서 파라미터를 조절합니다.

## 실행

```bash
python lab05_hough_lines.py
python lab05_hough_lines.py --synthetic
python lab05_hough_lines.py --video
```

## 힌트

- 실습 목적상 `cv2.HoughLines()`를 바로 쓰기보다 accumulator를 직접 만들어봅니다.
- 피크를 하나 찾은 뒤 주변 값을 지우면 같은 직선을 중복 검출하는 일을 줄일 수 있습니다.
