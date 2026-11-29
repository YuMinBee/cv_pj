# -*- coding: utf-8 -*-
"""
Hough 변환 (직선 검출) 교육용 데모
====================================

목적
----
1) 영상 공간(x, y)의 점들이 "허프 공간(rho, theta)"에서 어떻게 표현되는지 보여준다.
2) 영상 속 직선의 개수/각도가 달라지면 허프 공간(accumulator)이 어떻게 달라지는지
   직접 눈으로 비교한다.
3) accumulator에서 값이 가장 큰(밝은) 점 = 영상 속 직선 하나, 라는 것을 보여준다.

핵심 아이디어 (학생들에게 설명할 부분)
--------------------------------------
- 영상 속 직선은 (rho, theta) 두 숫자로 표현할 수 있다.
    rho   = 원점에서 직선까지의 수직 거리
    theta = 그 수직선이 x축과 이루는 각도
  즉, 직선의 방정식: x*cos(theta) + y*sin(theta) = rho
- 한 점 (x, y)을 지나는 직선은 무수히 많다. 그 직선들을 전부 (rho, theta) 공간에
  찍으면 "물결(sine 곡선) 모양"의 곡선 하나가 그려진다.
- 만약 edge 영상 속 여러 점이 "같은 직선" 위에 있다면, 그 점들이 그리는 곡선들이
  허프 공간의 "한 점"에서 모두 교차한다 -> 그 교차점에 투표(누적)가 많이 쌓인다.
- 그래서 accumulator(누적 배열)에서 가장 밝은 점을 찾으면, 그게 영상 속 직선이다.

이 스크립트는 OpenCV의 HoughLines를 쓰지 않고, accumulator를 직접 numpy로 만들어서
"속이 보이는" 허프 변환을 구현한다 (교육 목적). 실전에서는 cv2.HoughLines /
cv2.HoughLinesP를 쓰면 된다 (맨 아래에 비교용으로 같이 보여준다).

실행 방법
---------
$ python lab05_hough_lines.py
$ python lab05_hough_lines.py --webcam
$ python lab05_hough_lines.py --dataset E:\cv_data
$ python lab05_hough_lines.py --video
$ python lab05_hough_lines.py --synthetic
"""

import argparse
from pathlib import Path
import zipfile

import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm


OUTPUT_DIR = Path("outputs") / "lab05_hough_lines"


def set_korean_font():
    candidates = [
        "Malgun Gothic", "AppleGothic", "NanumGothic",
        "Noto Sans CJK KR", "Noto Sans CJK JP", "Noto Sans KR",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


set_korean_font()


# ----------------------------------------------------------------------
# 1. 직선이 그려진 합성 영상 만들기 (직선 개수/각도를 자유롭게 바꿀 수 있음)
# ----------------------------------------------------------------------
def make_line_image(size=200, lines=((40, 160, 160, 40),)):
    """lines: [(x1, y1, x2, y2), ...] 형태로 그릴 직선 목록.
    -> 이 리스트를 바꾸면 "영상이 달라질 때 accumulator가 어떻게 변하는지" 비교 가능."""
    img = np.zeros((size, size), dtype=np.uint8)
    for (x1, y1, x2, y2) in lines:
        cv2.line(img, (x1, y1), (x2, y2), 255, 2)
    return img


# ----------------------------------------------------------------------
# 2. 직선용 Hough 변환을 처음부터 직접 구현 (학생들에게 핵심 부분)
# ----------------------------------------------------------------------
def hough_line_accumulator(edge_img, theta_step_deg=1.0, max_edge_points=None):
    """
    edge_img : edge(윤곽선) 픽셀이 255인 2차원 영상
    반환값   : accumulator (2D 배열), thetas (라디안 배열), rhos (배열)
    """
    h, w = edge_img.shape
    diag_len = int(np.ceil(np.sqrt(h ** 2 + w ** 2)))  # rho가 가질 수 있는 최대 거리

    thetas = np.deg2rad(np.arange(-90, 90, theta_step_deg))
    rhos = np.arange(-diag_len, diag_len + 1)

    accumulator = np.zeros((len(rhos), len(thetas)), dtype=np.int32)

    ys, xs = np.nonzero(edge_img)  # edge 픽셀들의 좌표 목록
    if max_edge_points is not None and len(xs) > max_edge_points:
        idx = np.linspace(0, len(xs) - 1, max_edge_points).astype(int)
        xs = xs[idx]
        ys = ys[idx]

    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    # 각 edge 픽셀마다, 그 점을 지나는 "모든 가능한 직선"에 한 표씩 투표한다.
    for x, y in zip(xs, ys):
        rho_vals = x * cos_t + y * sin_t           # theta마다 rho 값 계산 -> sine 곡선 한 줄
        rho_idx = np.round(rho_vals).astype(int) + diag_len
        accumulator[rho_idx, np.arange(len(thetas))] += 1

    return accumulator, thetas, rhos


def find_peaks(accumulator, thetas, rhos, num_peaks=4, min_distance=10):
    """accumulator에서 값이 큰 점(=직선) 상위 num_peaks개를 찾는다. (간단한 버전)"""
    acc = accumulator.copy()
    peaks = []
    for _ in range(num_peaks):
        idx = np.unravel_index(np.argmax(acc), acc.shape)
        if acc[idx] == 0:
            break
        rho_idx, theta_idx = idx
        peaks.append((rhos[rho_idx], thetas[theta_idx], acc[idx]))
        # 같은 직선 근처를 또 뽑지 않도록 주변 값을 0으로 지운다.
        r0 = max(0, rho_idx - min_distance)
        r1 = min(acc.shape[0], rho_idx + min_distance)
        t0 = max(0, theta_idx - min_distance)
        t1 = min(acc.shape[1], theta_idx + min_distance)
        acc[r0:r1, t0:t1] = 0
    return peaks


def draw_lines_on_image(img, peaks):
    """(rho, theta) 형태의 직선들을 영상 위에 그려준다."""
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape
    length = int(np.sqrt(h ** 2 + w ** 2))
    for rho, theta, _ in peaks:
        a, b = np.cos(theta), np.sin(theta)
        x0, y0 = a * rho, b * rho
        pt1 = (int(x0 + length * (-b)), int(y0 + length * a))
        pt2 = (int(x0 - length * (-b)), int(y0 - length * a))
        cv2.line(out, pt1, pt2, (0, 0, 255), 1)
    return out


def draw_lines_on_color_image(color_img, peaks, segments=None):
    """컬러 원본 위에 검출된 직선 또는 선분을 그려준다."""
    out = color_img.copy()
    if segments is not None:
        for x1, y1, x2, y2, _ in segments:
            cv2.line(out, (x1, y1), (x2, y2), (0, 0, 255), 3)
        return out

    h, w = color_img.shape[:2]
    length = int(np.sqrt(h ** 2 + w ** 2))
    for rho, theta, _ in peaks:
        a, b = np.cos(theta), np.sin(theta)
        x0, y0 = a * rho, b * rho
        pt1 = (int(x0 + length * (-b)), int(y0 + length * a))
        pt2 = (int(x0 - length * (-b)), int(y0 - length * a))
        cv2.line(out, pt1, pt2, (0, 0, 255), 2)
    return out


def classify_line_theta(theta_deg, tolerance_deg):
    """Hough theta 기준으로 영상 속 수직/수평 직선을 구분한다."""
    # Hough line의 theta는 "직선의 법선 방향" 각도이다.
    # theta가 0도 근처이면 영상 속 직선은 수직, ±90도 근처이면 수평이다.
    if abs(theta_deg) <= tolerance_deg:
        return "vertical"
    if abs(abs(theta_deg) - 90.0) <= tolerance_deg:
        return "horizontal"
    return "other"


def filter_peaks_by_orientation(peaks, mode, tolerance_deg, min_votes):
    """mode: 0 all, 1 vertical, 2 horizontal."""
    filtered = []
    for rho, theta, votes in peaks:
        # Hough accumulator 투표 수가 부족한 피크는 직선 후보에서 제외한다.
        if votes < min_votes:
            continue
        kind = classify_line_theta(np.rad2deg(theta), tolerance_deg)
        # mode 1은 수직만, mode 2는 수평만 남긴다. mode 0은 전체를 통과시킨다.
        if mode == 1 and kind != "vertical":
            continue
        if mode == 2 and kind != "horizontal":
            continue
        filtered.append((rho, theta, votes))
    return filtered


def draw_realtime_hough_lines(color_img, peaks, tolerance_deg):
    out = color_img.copy()
    h, w = color_img.shape[:2]
    length = int(np.sqrt(h ** 2 + w ** 2))
    for rho, theta, votes in peaks:
        theta_deg = np.rad2deg(theta)
        kind = classify_line_theta(theta_deg, tolerance_deg)
        if kind == "vertical":
            color = (0, 220, 0)
        elif kind == "horizontal":
            color = (255, 0, 0)
        else:
            color = (0, 0, 255)
        a, b = np.cos(theta), np.sin(theta)
        x0, y0 = a * rho, b * rho
        pt1 = (int(x0 + length * (-b)), int(y0 + length * a))
        pt2 = (int(x0 - length * (-b)), int(y0 - length * a))
        cv2.line(out, pt1, pt2, color, 2)
        cv2.putText(out, f"{kind} {theta_deg:.0f} {votes}", pt1,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return out


def make_accumulator_view(accumulator, peaks, thetas, rhos, width=720, height=480):
    display = np.sqrt(accumulator.astype(np.float32))
    if display.max() > 0:
        display = display / display.max() * 255
    display = display.astype(np.uint8)
    heat = cv2.applyColorMap(display, cv2.COLORMAP_HOT)
    for rho, theta, _ in peaks:
        rho_idx = int(np.argmin(np.abs(rhos - rho)))
        theta_idx = int(np.argmin(np.abs(thetas - theta)))
        cv2.circle(heat, (theta_idx, rho_idx), 5, (255, 255, 0), 1, cv2.LINE_AA)

    heat = cv2.resize(heat, (width, height), interpolation=cv2.INTER_NEAREST)
    cv2.putText(heat, "rho-theta accumulator (x=theta, y=rho)",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    return heat


def noop(_value):
    pass


def run_webcam_hough(
    camera,
    width,
    height,
    process_width,
    theta_step_deg,
    max_edge_points,
):
    # 웹캠 모드: Canny edge, Hough accumulator, 검출 직선을 각각 별도 창에서 확인한다.
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError(f"카메라를 열 수 없습니다: {camera}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    controls = "Lab05 Hough Controls"
    result_window = "Lab05 Hough Lines"
    edge_window = "Lab05 Canny"
    acc_window = "Lab05 rho-theta"
    for name in [controls, result_window, edge_window, acc_window]:
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)

    cv2.createTrackbar("canny low", controls, 60, 255, noop)
    cv2.createTrackbar("canny high", controls, 160, 255, noop)
    cv2.createTrackbar("min votes", controls, 35, 300, noop)
    cv2.createTrackbar("peaks", controls, 8, 30, noop)
    cv2.createTrackbar("mode 0 all 1 V 2 H", controls, 0, 2, noop)
    cv2.createTrackbar("angle tol deg", controls, 10, 45, noop)

    print("Lab05 webcam mode: q/ESC quits. Trackbars control Canny, votes, and V/H filtering.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            frame = resize_for_demo(frame, max_width=process_width)

            low = cv2.getTrackbarPos("canny low", controls)
            high = cv2.getTrackbarPos("canny high", controls)
            if high <= low:
                high = low + 1
            min_votes = max(1, cv2.getTrackbarPos("min votes", controls))
            num_peaks = max(1, cv2.getTrackbarPos("peaks", controls))
            mode = cv2.getTrackbarPos("mode 0 all 1 V 2 H", controls)
            tolerance = max(1, cv2.getTrackbarPos("angle tol deg", controls))

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blurred, low, high)

            # 직접 구현한 Hough 투표를 매 프레임 적용한다.
            # 속도를 위해 edge 픽셀 수는 max_edge_points로 제한할 수 있다.
            accumulator, thetas, rhos = hough_line_accumulator(
                edges,
                theta_step_deg=theta_step_deg,
                max_edge_points=max_edge_points,
            )
            candidate_count = max(num_peaks * 5, 20)
            raw_peaks = find_peaks(accumulator, thetas, rhos, candidate_count, min_distance=10)
            # 트랙바의 mode/min_votes/angle tolerance 조건으로 최종 표시할 피크를 고른다.
            peaks = filter_peaks_by_orientation(raw_peaks, mode, tolerance, min_votes)[:num_peaks]

            result = draw_realtime_hough_lines(frame, peaks, tolerance)
            mode_text = ["all", "vertical", "horizontal"][mode]
            cv2.putText(result, f"mode={mode_text}, votes>={min_votes}, canny=({low},{high})",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)

            cv2.imshow(result_window, result)
            cv2.imshow(edge_window, edges)
            cv2.imshow(acc_window, make_accumulator_view(accumulator, peaks, thetas, rhos))

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def make_lane_color_mask(color_img):
    """흰색/노란색 차선 후보만 남기는 고전적인 색 임계값 마스크."""
    hsv = cv2.cvtColor(color_img, cv2.COLOR_BGR2HSV)

    white_mask = cv2.inRange(hsv, np.array([0, 0, 115]), np.array([180, 95, 255]))
    yellow_mask = cv2.inRange(hsv, np.array([15, 70, 80]), np.array([40, 255, 255]))
    mask = cv2.bitwise_or(white_mask, yellow_mask)

    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def peak_to_lane_segment(rho, theta, img_shape, y_top_ratio=0.46, y_bottom_ratio=0.66):
    """(rho, theta) 무한 직선을 보고서처럼 도로 영역의 대표 차선선으로 변환한다."""
    h, w = img_shape[:2]
    sin_t = np.sin(theta)
    cos_t = np.cos(theta)
    if abs(cos_t) < 1e-6:
        return None

    y1 = int(h * y_bottom_ratio)
    y2 = int(h * y_top_ratio)
    x1 = int(round((rho - y1 * sin_t) / cos_t))
    x2 = int(round((rho - y2 * sin_t) / cos_t))

    if x1 == x2:
        return None
    slope = (y2 - y1) / (x2 - x1)
    if abs(slope) < 0.25 or abs(slope) > 1.4:
        return None

    vanishing_min = int(w * 0.40)
    vanishing_max = int(w * 0.64)
    if not (vanishing_min <= x2 <= vanishing_max):
        return None

    # Left and right lane boundaries must approach the vanishing region from
    # their own side. This rejects opposite-direction edges such as guardrails.
    if slope < 0:
        if not (int(w * 0.30) <= x1 <= int(w * 0.52)):
            return None
    else:
        if not (int(w * 0.48) <= x1 <= int(w * 0.76)):
            return None

    x1 = int(np.clip(x1, 0, w - 1))
    x2 = int(np.clip(x2, 0, w - 1))
    return x1, y1, x2, y2, slope


def filter_lane_peaks(peaks, img_shape, min_votes=35, max_lanes=3):
    """votes 임계값과 선분 기울기로 차선 후보를 고른다."""
    left_candidates = []
    right_candidates = []
    for rho, theta, votes in peaks:
        if votes < min_votes:
            continue
        segment = peak_to_lane_segment(rho, theta, img_shape)
        if segment is None:
            continue
        x1, y1, x2, y2, slope = segment
        item = (votes, (rho, theta, votes), (x1, y1, x2, y2, votes))
        if slope < 0:
            left_candidates.append(item)
        else:
            right_candidates.append(item)

    def pick_spaced(candidates, limit, min_bottom_gap=45):
        candidates.sort(key=lambda item: item[0], reverse=True)
        picked = []
        for item in candidates:
            if all(abs(item[2][0] - chosen[2][0]) > min_bottom_gap for chosen in picked):
                picked.append(item)
            if len(picked) >= limit:
                break
        return picked

    selected = []
    selected.extend(pick_spaced(left_candidates, limit=1))
    selected.extend(pick_spaced(right_candidates, limit=2))

    if not selected:
        all_candidates = left_candidates + right_candidates
        all_candidates.sort(key=lambda item: item[0], reverse=True)
        selected = all_candidates[:max_lanes]

    selected.sort(key=lambda item: item[0], reverse=True)
    peaks_out = [item[1] for item in selected[:max_lanes]]
    segments_out = [item[2] for item in selected[:max_lanes]]
    return peaks_out, segments_out


def resize_for_demo(img, max_width=420):
    """실제 데이터셋 이미지는 너무 클 수 있으므로 수업용으로 적당히 줄인다."""
    h, w = img.shape[:2]
    if w <= max_width:
        return img
    scale = max_width / w
    new_size = (max_width, int(h * scale))
    return cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)


def keep_lower_road_region(edge_img):
    """
    도로 영상에서는 하늘/나무/차 외곽선도 모두 투표에 참여하면 결과가 산만해진다.
    그래서 아래쪽 사다리꼴 영역만 남겨 차선/도로 경계 후보를 더 잘 보이게 한다.
    """
    h, w = edge_img.shape
    mask = np.zeros_like(edge_img)
    bottom_y = int(h * 0.66)  # 보닛 영역은 투표에서 제외
    top_y = int(h * 0.46)
    polygon = np.array([[
        (int(w * 0.23), bottom_y),
        (int(w * 0.72), bottom_y),
        (int(w * 0.58), top_y),
        (int(w * 0.42), top_y),
    ]], dtype=np.int32)
    cv2.fillPoly(mask, polygon, 255)
    return cv2.bitwise_and(edge_img, mask)


def find_first_image_file(dataset_dir):
    """폴더 안에서 첫 번째 이미지 파일을 찾는다."""
    image_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    for path in sorted(dataset_dir.rglob("*")):
        if path.suffix.lower() in image_exts:
            return path
    return None


def sorted_zip_files(dataset_dir):
    """도로 차선 예제인 video_example.zip을 우선 사용한다."""
    return sorted(
        dataset_dir.glob("*.zip"),
        key=lambda path: (path.name.lower() != "video_example.zip", path.name.lower()),
    )


def list_image_entries_in_zip(zip_path):
    """zip 파일 안의 이미지 엔트리 목록을 정렬해서 반환한다."""
    image_exts = (".jpg", ".jpeg", ".png", ".bmp")
    with zipfile.ZipFile(zip_path) as zf:
        return [
            name for name in sorted(zf.namelist())
            if name.lower().endswith(image_exts)
        ]


def find_first_image_in_zip(zip_path):
    """zip 파일 안에서 첫 번째 이미지 엔트리를 찾는다."""
    entries = list_image_entries_in_zip(zip_path)
    return entries[0] if entries else None


def load_image_from_dataset(dataset_path):
    """
    E:\cv_data 같은 폴더 또는 그 안의 zip에서 이미지 한 장을 읽어온다.
    OpenCV imread는 zip 내부 파일을 바로 못 읽으므로, zip은 bytes로 읽은 뒤 imdecode한다.
    """
    dataset_path = Path(dataset_path)
    image_exts = {".jpg", ".jpeg", ".png", ".bmp"}

    if dataset_path.is_file() and dataset_path.suffix.lower() in image_exts:
        img = cv2.imread(str(dataset_path), cv2.IMREAD_COLOR)
        return img, str(dataset_path)

    if dataset_path.is_file() and dataset_path.suffix.lower() == ".zip":
        entry = find_first_image_in_zip(dataset_path)
        if entry is None:
            raise FileNotFoundError(f"zip 안에서 이미지 파일을 찾지 못했습니다: {dataset_path}")
        with zipfile.ZipFile(dataset_path) as zf:
            data = np.frombuffer(zf.read(entry), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return img, f"{dataset_path}\\{entry}"

    image_file = find_first_image_file(dataset_path)
    if image_file is not None:
        img = cv2.imread(str(image_file), cv2.IMREAD_COLOR)
        return img, str(image_file)

    zip_files = sorted_zip_files(dataset_path)
    for zip_path in zip_files:
        entry = find_first_image_in_zip(zip_path)
        if entry is None:
            continue
        with zipfile.ZipFile(zip_path) as zf:
            data = np.frombuffer(zf.read(entry), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return img, f"{zip_path}\\{entry}"

    raise FileNotFoundError(f"이미지 파일 또는 이미지가 들어 있는 zip을 찾지 못했습니다: {dataset_path}")


def iter_images_from_dataset(dataset_path, max_frames=60, frame_step=10):
    """
    데이터셋에서 여러 이미지를 순서대로 읽어온다.
    zip 안의 프레임도 압축을 풀지 않고 바로 디코딩한다.
    """
    dataset_path = Path(dataset_path)
    image_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    yielded = 0

    if dataset_path.is_file() and dataset_path.suffix.lower() in image_exts:
        img = cv2.imread(str(dataset_path), cv2.IMREAD_COLOR)
        if img is not None:
            yield img, str(dataset_path)
        return

    if dataset_path.is_file() and dataset_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(dataset_path) as zf:
            entries = list_image_entries_in_zip(dataset_path)
            for entry in entries[::frame_step]:
                data = np.frombuffer(zf.read(entry), dtype=np.uint8)
                img = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if img is None:
                    continue
                yield img, f"{dataset_path}\\{entry}"
                yielded += 1
                if yielded >= max_frames:
                    return
        return

    image_files = [
        path for path in sorted(dataset_path.rglob("*"))
        if path.suffix.lower() in image_exts
    ]
    for path in image_files[::frame_step]:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        yield img, str(path)
        yielded += 1
        if yielded >= max_frames:
            return

    zip_files = sorted_zip_files(dataset_path)
    for zip_path in zip_files:
        with zipfile.ZipFile(zip_path) as zf:
            entries = list_image_entries_in_zip(zip_path)
            for entry in entries[::frame_step]:
                data = np.frombuffer(zf.read(entry), dtype=np.uint8)
                img = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if img is None:
                    continue
                yield img, f"{zip_path}\\{entry}"
                yielded += 1
                if yielded >= max_frames:
                    return


def make_video_frame(result_img, edges):
    """검출 결과와 edge 영상을 나란히 붙여 수업용 영상 프레임을 만든다."""
    edge_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    h, w = result_img.shape[:2]
    edge_bgr = cv2.resize(edge_bgr, (w, h), interpolation=cv2.INTER_NEAREST)
    return np.hstack([result_img, edge_bgr])


def write_hough_video(
    dataset_path,
    output_path=None,
    max_frames=60,
    frame_step=10,
    fps=8,
    num_peaks=8,
    use_roi=True,
    lane_only=True,
    min_votes=35,
):
    """
    데이터셋 프레임들에 직접 구현한 Hough 변환을 반복 적용해 MP4로 저장한다.
    """
    if output_path is None:
        output_path = OUTPUT_DIR / "hough_dataset_video.mp4"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    writer_size = None
    frame_count = 0

    for frame_count, (img, source) in enumerate(
        iter_images_from_dataset(dataset_path, max_frames=max_frames, frame_step=frame_step),
        start=1,
    ):
        (
            color_img,
            gray,
            edges,
            accumulator,
            thetas,
            rhos,
            peaks,
            result_img,
        ) = run_manual_hough_on_real_image(
            img,
            num_peaks=num_peaks,
            use_roi=use_roi,
            max_width=720,
            theta_step_deg=2.0,
            lane_only=lane_only,
            min_votes=min_votes,
        )
        panel = make_video_frame(result_img, edges)

        if writer is None:
            writer_size = (panel.shape[1], panel.shape[0])
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_path), fourcc, fps, writer_size)
            if not writer.isOpened():
                raise RuntimeError(f"비디오 파일을 열 수 없습니다: {output_path}")
        elif (panel.shape[1], panel.shape[0]) != writer_size:
            panel = cv2.resize(panel, writer_size, interpolation=cv2.INTER_AREA)

        writer.write(panel)
        print(f"[{frame_count:03d}] 처리 완료: {source}")

    if writer is not None:
        writer.release()

    if frame_count == 0:
        raise FileNotFoundError(f"영상으로 만들 이미지 프레임을 찾지 못했습니다: {dataset_path}")

    print(f"영상 저장: {output_path}")
    print(f"프레임 수: {frame_count}, fps: {fps}, frame_step: {frame_step}")


def run_manual_hough_on_real_image(
    color_img,
    num_peaks=8,
    use_roi=True,
    max_width=420,
    theta_step_deg=1.0,
    lane_only=True,
    min_votes=35,
):
    """
    실제 이미지용 파이프라인.
    OpenCV는 전처리와 그리기에만 쓰고, Hough 투표/피크 찾기는 위의 직접 구현 함수를 사용한다.
    """
    color_img = resize_for_demo(color_img, max_width=max_width)
    gray = cv2.cvtColor(color_img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 60, 160)
    if use_roi:
        edges = keep_lower_road_region(edges)

    accumulator, thetas, rhos = hough_line_accumulator(edges, theta_step_deg=theta_step_deg)
    candidate_count = max(num_peaks * 8, 20) if lane_only else num_peaks
    peaks = find_peaks(accumulator, thetas, rhos, num_peaks=candidate_count, min_distance=14)
    segments = None
    if lane_only:
        peaks, segments = filter_lane_peaks(
            peaks,
            color_img.shape,
            min_votes=min_votes,
            max_lanes=min(num_peaks, 3),
        )
    result_img = draw_lines_on_color_image(color_img, peaks, segments=segments)

    return color_img, gray, edges, accumulator, thetas, rhos, peaks, result_img


# ----------------------------------------------------------------------
# 3. 한 가지 케이스(영상)에 대해 "원본 / edge / accumulator / 검출결과"를 그리는 함수
# ----------------------------------------------------------------------
def plot_one_case(axes_row, lines, title, num_peaks):
    img = make_line_image(lines=lines)

    # edge 검출 (이미 선이 뚜렷하므로 Canny 없이 바로 사용해도 되지만,
    # 실전과 동일한 파이프라인을 보여주기 위해 Canny를 거친다.)
    edges = cv2.Canny(img, 50, 150)

    accumulator, thetas, rhos = hough_line_accumulator(edges, theta_step_deg=1.0)
    peaks = find_peaks(accumulator, thetas, rhos, num_peaks=num_peaks)
    result_img = draw_lines_on_image(img, peaks)

    ax = axes_row[0]
    ax.imshow(img, cmap="gray")
    ax.set_title(f"{title}\n원본 영상 (직선 {len(lines)}개)")
    ax.axis("off")

    ax = axes_row[1]
    ax.imshow(edges, cmap="gray")
    ax.set_title("Canny edge 영상")
    ax.axis("off")

    ax = axes_row[2]
    extent = [np.rad2deg(thetas[0]), np.rad2deg(thetas[-1]), rhos[-1], rhos[0]]
    # 피크 사이의 밝기 차이가 너무 커서 약한 피크가 안 보이는 것을 막기 위해
    # sqrt 스케일로 눌러서 표시한다 (값 자체가 바뀌는 게 아니라 "보여주는 방식"만 조정).
    display_acc = np.sqrt(accumulator.astype(float))
    ax.imshow(display_acc, cmap="hot", aspect="auto", extent=extent)
    ax.set_xlabel("theta (도)")
    ax.set_ylabel("rho (픽셀)")
    ax.set_title(f"Hough 공간 (accumulator)\n흰 동그라미 = 찾아낸 직선 (개수: {len(peaks)})")
    # 찾아낸 피크 위치를 동그라미로 표시 -> "여기가 직선이다"를 명확히 보여줌
    for rho, theta, votes in peaks:
        ax.plot(np.rad2deg(theta), rho, "o", mfc="none", mec="cyan",
                 markersize=14, mew=2)

    ax = axes_row[3]
    ax.imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
    ax.set_title("검출된 직선 (빨간 선)")
    ax.axis("off")


def plot_dataset_case(dataset_path, num_peaks=8, use_roi=True, lane_only=True, min_votes=35):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    color_img, source = load_image_from_dataset(dataset_path)
    if color_img is None:
        raise ValueError(f"이미지를 읽지 못했습니다: {source}")

    (
        color_img,
        gray,
        edges,
        accumulator,
        thetas,
        rhos,
        peaks,
        result_img,
    ) = run_manual_hough_on_real_image(
        color_img,
        num_peaks=num_peaks,
        use_roi=use_roi,
        lane_only=lane_only,
        min_votes=min_votes,
    )

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))

    axes[0].imshow(cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB))
    axes[0].set_title("데이터셋 원본")
    axes[0].axis("off")

    axes[1].imshow(edges, cmap="gray")
    edge_title = "Canny edge + ROI\n(직선 후보 픽셀)" if use_roi else "Canny edge\n(직선 후보 픽셀)"
    axes[1].set_title(edge_title)
    axes[1].axis("off")

    extent = [np.rad2deg(thetas[0]), np.rad2deg(thetas[-1]), rhos[-1], rhos[0]]
    display_acc = np.sqrt(accumulator.astype(float))
    axes[2].imshow(display_acc, cmap="hot", aspect="auto", extent=extent)
    axes[2].set_xlabel("theta (도)")
    axes[2].set_ylabel("rho (픽셀)")
    axes[2].set_title("직접 만든 Hough 공간\n밝은 점 = 표가 많이 모인 직선")
    for rho, theta, votes in peaks:
        axes[2].plot(np.rad2deg(theta), rho, "o", mfc="none", mec="cyan",
                     markersize=12, mew=2)

    axes[3].imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
    axes[3].set_title(f"검출된 직선\n상위 {len(peaks)}개 피크")
    axes[3].axis("off")

    fig.suptitle(
        "Hough 변환: edge 픽셀들이 (rho, theta) 공간에 투표해서 직선을 찾는 과정",
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    output_file = OUTPUT_DIR / "hough_dataset_demo.png"
    fig.savefig(output_file, dpi=150)

    print(f"사용한 데이터셋 이미지: {source}")
    print("찾아낸 Hough 피크:")
    for i, (rho, theta, votes) in enumerate(peaks, start=1):
        print(f"{i:02d}. rho={rho:>5}, theta={np.rad2deg(theta):>6.1f}도, votes={votes}")
    print(f"결과 저장: {output_file}")
    print("설명 포인트:")
    print("- Canny edge의 흰 픽셀 하나하나가 가능한 모든 직선에 투표한다.")
    if use_roi:
        print("- 도로 영상이라 아래쪽 관심영역(ROI)만 남겨 불필요한 배경 edge를 줄였다.")
    if lane_only:
        print(f"- Hough votes >= {min_votes}이고 차선 기하 조건을 만족하는 대표선만 표시했다.")
    print("- 여러 edge 픽셀이 같은 직선 위에 있으면 Hough 공간의 같은 위치에 표가 쌓인다.")
    print("- 가장 밝은 피크를 다시 영상 공간의 빨간 직선으로 변환해 표시했다.")


def run_synthetic_demo():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    size = 200

    # Case 1: 직선 2개, 서로 다른 각도
    case1_lines = [(20, 180, 180, 20), (20, 20, 180, 100)]
    # Case 2: 직선 4개 -> accumulator에 밝은 점(피크)이 더 많이 생기는 것을 비교
    case2_lines = [
        (20, 180, 180, 20),
        (20, 20, 180, 100),
        (10, 100, 190, 100),   # 수평선
        (100, 10, 100, 190),   # 수직선
    ]

    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    plot_one_case(axes[0], case1_lines, "Case 1: 직선 2개", num_peaks=2)
    plot_one_case(axes[1], case2_lines, "Case 2: 직선 4개 (수평/수직 포함)", num_peaks=4)

    fig.suptitle(
        "Hough 변환: 영상 속 직선이 달라지면 Hough 공간(accumulator)이 어떻게 바뀌는가",
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUTPUT_DIR / "hough_line_demo.png", dpi=150)

    print("핵심 관찰:")
    print("- 직선 1개 = accumulator에 밝은 점(피크) 1개.")
    print("- 직선이 늘어나면 accumulator의 피크 개수도 함께 늘어난다.")
    print("- 수평선/수직선처럼 흔히 보는 방향은 theta = 0도 또는 -90도 근처에 피크가 생긴다.")

    plt.show()


def parse_args():
    parser = argparse.ArgumentParser(
        description="직접 구현한 Hough accumulator로 직선을 검출하는 교육용 데모"
    )
    parser.add_argument(
        "--dataset",
        default=r"E:\cv_data",
        help="이미지 폴더, 이미지 파일, 또는 이미지가 들어 있는 zip 경로",
    )
    parser.add_argument(
        "--num-peaks",
        type=int,
        default=8,
        help="Hough 공간에서 상위 몇 개 피크를 직선으로 표시할지",
    )
    parser.add_argument(
        "--min-votes",
        type=int,
        default=35,
        help="차선으로 인정할 Hough 누적 투표 수 임계값",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="데이터셋 대신 합성 직선 예제를 실행",
    )
    parser.add_argument(
        "--video",
        action="store_true",
        help="데이터셋 프레임들을 처리해 MP4 영상으로 저장",
    )
    parser.add_argument(
        "--webcam",
        action="store_true",
        help="웹캠 실시간 Hough 직선 검출 창을 실행",
    )
    parser.add_argument(
        "--dataset-image",
        action="store_true",
        help="웹캠 대신 데이터셋 이미지 한 장으로 기존 정적 데모를 실행",
    )
    parser.add_argument("--camera", type=int, default=0, help="웹캠 번호")
    parser.add_argument("--width", type=int, default=1280, help="웹캠 캡처 폭")
    parser.add_argument("--height", type=int, default=720, help="웹캠 캡처 높이")
    parser.add_argument("--process-width", type=int, default=420, help="웹캠 처리 폭")
    parser.add_argument("--theta-step", type=float, default=2.0, help="웹캠 Hough theta 간격")
    parser.add_argument("--max-edge-points", type=int, default=2500, help="웹캠 Hough 투표에 사용할 edge 픽셀 수")
    parser.add_argument(
        "--output",
        default=str(OUTPUT_DIR / "hough_dataset_video.mp4"),
        help="--video 결과 MP4 저장 경로",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=60,
        help="--video에서 처리할 최대 프레임 수",
    )
    parser.add_argument(
        "--frame-step",
        type=int,
        default=10,
        help="--video에서 몇 프레임마다 하나씩 사용할지",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=8,
        help="--video 결과 영상의 초당 프레임 수",
    )
    parser.add_argument(
        "--no-roi",
        action="store_true",
        help="실제 도로 이미지에서 하단 관심영역 마스크를 사용하지 않음",
    )
    parser.add_argument(
        "--all-lines",
        action="store_true",
        help="차선 대표선 필터 없이 상위 Hough 피크를 모두 표시",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.synthetic:
        run_synthetic_demo()
    elif args.webcam or not (args.video or args.dataset_image):
        run_webcam_hough(
            args.camera,
            args.width,
            args.height,
            args.process_width,
            args.theta_step,
            args.max_edge_points,
        )
    elif args.video:
        write_hough_video(
            args.dataset,
            output_path=args.output,
            max_frames=args.max_frames,
            frame_step=args.frame_step,
            fps=args.fps,
            num_peaks=args.num_peaks,
            use_roi=not args.no_roi,
            lane_only=not args.all_lines,
            min_votes=args.min_votes,
        )
    else:
        plot_dataset_case(
            args.dataset,
            num_peaks=args.num_peaks,
            use_roi=not args.no_roi,
            lane_only=not args.all_lines,
            min_votes=args.min_votes,
        )
        plt.show()


if __name__ == "__main__":
    main()
