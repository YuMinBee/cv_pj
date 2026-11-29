# Student Lab Guides

이 폴더의 문서는 학생들이 각 실습 코드를 직접 작성할 때 참고하는 짧은 안내입니다.
이론 설명은 강의 자료와 PPT를 먼저 보고, 여기서는 구현 흐름과 확인 포인트만 확인합니다.

전체 실습을 `목표 / 구현 순서 / 확인 포인트`만으로 짧게 정리한 파일은 [lab_guides_brief.md](lab_guides_brief.md)입니다.

## 순서

1. [Lab 01. RGB 영상 입력과 채널 표시](lab01_rgb_display_guide.md)
2. [Lab 02. RGB -> HSI -> I 슬라이더 조절 -> RGB](lab02_hsi_mean_i_guide.md)
3. [Lab 03. Histogram Equalization](lab03_histogram_equalization_guide.md)
4. [Lab 04. 동전 개수 세기](lab04_coin_count_guide.md)
5. [Lab 05. Hough 직선 검출](lab05_hough_lines_guide.md)
6. [Lab 06. Hough 원 검출](lab06_hough_circles_guide.md)
7. [Lab 07. Mean Shift 손 추적과 경로 그리기](lab07_hand_tracking_guide.md)

## 공통 안내

- 완성 코드를 한 번에 따라 치기보다, 각 단계의 중간 결과를 화면에 띄워 확인합니다.
- OpenCV는 기본적으로 이미지를 BGR 순서로 읽습니다.
- 웹캠 실습은 영상 창을 클릭한 뒤 `q` 또는 `ESC`로 종료합니다.
- 실행이 느리면 `--process-width 640`처럼 처리 해상도를 낮춰 테스트합니다.
