# Lab 01. RGB 영상 입력과 채널 표시

## 목표

OpenCV가 이미지를 BGR 순서로 읽는다는 점을 확인하고, RGB 각 채널을 분리해서 표시합니다.

## 구현 순서

1. DAVIS 또는 일반 비디오에서 첫 프레임을 BGR 영상으로 읽습니다.
2. 읽은 BGR 영상을 `cv2.imshow()`로 그대로 표시해 정상 색을 확인합니다.
3. 같은 영상을 `cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)` 또는 `bgr[..., ::-1]`로 RGB 순서로 바꿉니다.
4. RGB 배열을 다시 `cv2.imshow()`에 그대로 넣어 빨강/파랑이 뒤집혀 보이는지 확인합니다.
5. `cv2.split()`으로 B, G, R 채널을 분리합니다.
6. 한 채널만 남긴 R/G/B 이미지를 만들어 어떤 영역에 각 색 성분이 많은지 확인합니다.
7. 원본, 잘못 표시한 RGB 배열, R/G/B 채널 결과를 한 화면에 배치합니다.
8. 이미지나 영상 데이터가 없을 때는 색 블록 예제 이미지로 같은 과정을 테스트합니다.
9. 필요하면 픽셀 RGB 값을 2D 또는 3D 특징 공간에 점으로 표시합니다.

## 확인 포인트

- OpenCV 창에서 BGR/RGB 순서를 헷갈리면 색이 뒤집혀 보입니다.
- R 채널 이미지는 빨간 성분이 강한 부분만 밝게 보입니다.
- G, B 채널도 같은 방식으로 확인합니다.

## 실행

```bash
python lab01_rgb_display.py
python lab01_rgb_display.py --davis-sequence color-run --bgr-check
python lab01_rgb_display.py --color-blocks --feature-space
```

## 힌트

- 화면 출력은 `cv2.imshow()`를 사용합니다.
- Matplotlib은 RGB 순서를 기대하므로, OpenCV 이미지는 `cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)`로 바꿔 표시합니다.
