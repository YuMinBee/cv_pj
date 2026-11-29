# Lab 03. Histogram Equalization

## 목표

웹캠 영상의 밝기 채널에 히스토그램 균등화를 적용해 대비가 어떻게 바뀌는지 확인합니다.

## 구현 순서

1. 웹캠 프레임을 읽고 좌우 반전합니다.
2. BGR 영상을 YCrCb 색 공간으로 변환합니다.
3. Y, Cr, Cb 채널을 분리합니다.
4. Y 채널의 histogram과 cumulative distribution function을 계산합니다.
5. CDF를 이용해 lookup table을 만들고 Y 채널을 변환합니다.
6. 변환된 Y와 원래 Cr, Cb를 다시 합칩니다.
7. YCrCb를 BGR로 되돌리고 원본과 나란히 표시합니다.

## 확인 포인트

- 히스토그램 균등화는 영상을 항상 밝게 만드는 처리가 아닙니다.
- 밝기 분포를 넓혀 대비를 키우는 것이 핵심입니다.
- 장면에 따라 평균 밝기는 낮아질 수도 있습니다.

## 실행

```bash
python lab03_webcam_histogram_equalization.py
python lab03_webcam_histogram_equalization.py --image KakaoTalk_20260628_154932235.jpg
python lab03_webcam_histogram_equalization.py --preserve-mean
python lab03_webcam_histogram_equalization.py --mode clahe
```

## 힌트

- 직접 구현할 때는 `np.histogram()`, `cumsum()`, LUT indexing을 사용합니다.
- CLAHE 비교는 OpenCV의 `cv2.createCLAHE()`를 사용해도 됩니다.
