# Lab 04. 동전 개수 세기

## 목표

흰 배경 위의 동전 영상을 이진화하고, 연결 요소 분석으로 동전 개수를 셉니다.

## 구현 순서

1. 이미지 또는 비디오 프레임을 읽습니다.
2. BGR 영상을 YCrCb로 변환하고 Y 채널을 가져옵니다.
3. Otsu threshold를 적용해 동전을 흰색 영역으로 분리합니다.
4. Morphology close/open으로 구멍과 작은 잡음을 정리합니다.
5. `connectedComponentsWithStats()`로 연결된 영역을 찾습니다.
6. 너무 작은 영역은 `min_area` 기준으로 제외합니다.
7. 남은 영역에 번호와 bounding box를 표시합니다.

## 확인 포인트

- Otsu threshold 값이 장면에 맞게 자동으로 선택되는지 확인합니다.
- 작은 잡음이 동전으로 세어지면 `min_area`를 조정합니다.
- 동전끼리 붙어 있으면 morphology 결과가 개수에 영향을 줄 수 있습니다.

## 실행

```bash
python lab04_coin_count.py
python lab04_coin_count.py --video E:\cv_data\coin.mp4
python lab04_coin_count.py --image path\to\coins.jpg
```

## 힌트

- 흰 배경은 밝고 동전은 상대적으로 어두우므로 `THRESH_BINARY_INV`를 사용합니다.
- 중간 결과인 Y channel, binary image, morphology image를 반드시 확인합니다.
