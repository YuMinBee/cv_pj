# Lab 07. Mean Shift 손 추적과 경로 그리기

## 목표

마우스로 선택한 손 영역의 색 분포를 HSV histogram으로 만들고, Mean Shift로 다음 프레임의 손 위치를 추적합니다. 확장 실습에서는 추적 창 중심점의 이동 경로를 화면에 남깁니다.

## 구현 순서

1. 웹캠 프레임을 읽고 좌우 반전합니다.
2. 마우스 드래그로 ROI를 선택할 수 있게 callback을 등록합니다.
3. 선택한 ROI를 HSV로 변환하고 H/S histogram을 만듭니다.
4. 너무 어둡거나 채도가 낮은 픽셀은 mask로 제외합니다.
5. 매 프레임 HS histogram backprojection을 계산합니다.
6. `cv2.meanShift()`로 track window를 갱신합니다.
7. 추적된 위치에 사각형을 그리고, HS backprojection 창을 표시합니다.
8. 경로 그리기 버전에서는 track window 중심점을 canvas에 선으로 누적합니다.

## 확인 포인트

- ROI를 배경이 아니라 손 영역 위주로 선택해야 추적이 안정적입니다.
- 조명이 바뀌거나 배경색이 손과 비슷하면 추적이 흔들릴 수 있습니다.
- 경로 그리기에서는 `c`로 경로를 지우고 `p`로 그리기를 잠시 멈출 수 있습니다.

## 실행

```bash
python lab07_hand_tracking.py
python lab07_hand_path_drawing.py
```

## 조작

```text
마우스 드래그: 손 ROI 선택
s: 추적 시작
r: 초기화
b: HS backprojection 창 켜기/끄기
c: 경로 지우기
p: 경로 그리기 일시정지/재개
q 또는 ESC: 종료
```

## 힌트

- Mean Shift는 손 관절을 찾는 알고리즘이 아니라 색 분포가 비슷한 영역을 추적하는 방법입니다.
- 추적 창이 화면 밖으로 나가지 않도록 좌표를 frame 크기 안으로 clipping합니다.
