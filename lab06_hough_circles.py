# -*- coding: utf-8 -*-
"""
Lab 06. Hough circle detection
------------------------------
원 반지름을 몇 개 후보로 정해두고, edge 픽셀들이 가능한 중심점에 투표한다.
cv2.HoughCircles를 쓰지 않고 accumulator를 직접 만들어 원 검출 과정을 보여준다.

Run:
    python lab06_hough_circles.py
    python lab06_hough_circles.py --image coins.jpg
    python lab06_hough_circles.py --hs-backprojection
    python lab06_hough_circles.py --video E:\cv_data\coin_overlap.mp4
"""

import argparse
from pathlib import Path

import cv2
import numpy as np


OUTPUT_DIR = Path("outputs") / "lab06_hough_circles"


class RoiSelector:
    def __init__(self):
        self.start = None
        self.end = None
        self.dragging = False
        self.roi = None

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.start = (x, y)
            self.end = (x, y)
            self.dragging = True
            self.roi = None
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            self.end = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self.end = (x, y)
            self.dragging = False
            self.roi = self.normalized_roi()

    def normalized_roi(self):
        if self.start is None or self.end is None:
            return None
        x1, y1 = self.start
        x2, y2 = self.end
        x = min(x1, x2)
        y = min(y1, y2)
        w = abs(x2 - x1)
        h = abs(y2 - y1)
        if w < 10 or h < 10:
            return None
        return (x, y, w, h)

    def reset(self):
        self.start = None
        self.end = None
        self.dragging = False
        self.roi = None


def make_circle_image(size=420):
    img = np.full((size, size, 3), 245, dtype=np.uint8)
    circles = [((120, 130), 48), ((285, 135), 62), ((210, 285), 72)]
    for center, radius in circles:
        cv2.circle(img, center, radius, (130, 130, 130), -1, cv2.LINE_AA)
        cv2.circle(img, center, radius, (70, 70, 70), 2, cv2.LINE_AA)
    return img


def hough_circle_accumulator(edges, radii, angle_step=8):
    # edge 픽셀 하나는 "내가 어느 원 위에 있다면 중심은 어디일까?"를 각 반지름마다 투표한다.
    h, w = edges.shape
    ys, xs = np.nonzero(edges)
    angles = np.deg2rad(np.arange(0, 360, angle_step))
    cos_t = np.cos(angles)
    sin_t = np.sin(angles)
    accumulators = {}

    for r in radii:
        acc = np.zeros((h, w), dtype=np.uint16)
        # 원 위의 각도별 위치를 미리 계산해 중심 후보 좌표를 빠르게 만든다.
        dx = np.round(r * cos_t).astype(int)
        dy = np.round(r * sin_t).astype(int)
        for x, y in zip(xs, ys):
            cx = x - dx
            cy = y - dy
            valid = (0 <= cx) & (cx < w) & (0 <= cy) & (cy < h)
            acc[cy[valid], cx[valid]] += 1
        accumulators[r] = acc
    return accumulators


def find_circle_peaks(accumulators, max_circles=5, threshold=22, min_distance=35):
    # accumulator에서 투표가 많이 쌓인 중심/반지름 조합을 원 후보로 고른다.
    candidates = []
    for r, acc in accumulators.items():
        work = acc.copy()
        while True:
            y, x = np.unravel_index(np.argmax(work), work.shape)
            votes = int(work[y, x])
            # threshold보다 투표 수가 작으면 그 반지름에서는 더 이상 강한 원 후보가 없다고 본다.
            if votes < threshold:
                break
            candidates.append((votes, x, y, r))
            y0, y1 = max(0, y - min_distance), min(work.shape[0], y + min_distance)
            x0, x1 = max(0, x - min_distance), min(work.shape[1], x + min_distance)
            work[y0:y1, x0:x1] = 0

    candidates.sort(reverse=True)
    selected = []
    for votes, x, y, r in candidates:
        # 이미 선택된 원 중심과 너무 가까운 후보는 중복 검출로 보고 제외한다.
        if all((x - sx) ** 2 + (y - sy) ** 2 > min_distance ** 2 for _, sx, sy, _ in selected):
            selected.append((votes, x, y, r))
        if len(selected) >= max_circles:
            break
    return selected


def resize_keep_aspect(img, width=420):
    h, w = img.shape[:2]
    scale = width / w
    return cv2.resize(img, (width, int(h * scale)), interpolation=cv2.INTER_AREA)


def build_hs_histogram(frame, roi):
    # 선택한 ROI의 H/S 색 분포를 histogram으로 만든다.
    x, y, w, h = roi
    patch = frame[y:y + h, x:x + w]
    if patch.size == 0:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array((0, 25, 30)), np.array((180, 255, 255)))
    if cv2.countNonZero(mask) < 30:
        return None
    hist = cv2.calcHist([hsv], [0, 1], mask, [30, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
    return hist


def hs_backprojection(frame, hist):
    # 전체 이미지에서 ROI histogram과 색 분포가 비슷한 픽셀을 밝게 표시한다.
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    back_projection = cv2.calcBackProject([hsv], [0, 1], hist, [0, 180, 0, 256], 1)
    valid_mask = cv2.inRange(hsv, np.array((0, 25, 30)), np.array((180, 255, 255)))
    back_projection = cv2.bitwise_and(back_projection, valid_mask)
    return cv2.GaussianBlur(back_projection, (5, 5), 0)


def draw_text(img, lines):
    out = img.copy()
    y = 24
    for line in lines:
        cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                    (0, 255, 255), 2, cv2.LINE_AA)
        y += 25
    return out


def detect_circles(
    img,
    min_radius=22,
    max_radius=58,
    radius_step=4,
    threshold=18,
    max_circles=14,
    edge_source=None,
):
    # 기본은 grayscale edge로 원을 찾고, edge_source가 있으면 HS backprojection 결과를 edge 입력으로 쓴다.
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if edge_source is not None:
        gray = edge_source
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.2)
    edges = cv2.Canny(blurred, 60, 150)

    radii = range(min_radius, max_radius + 1, radius_step)
    accs = hough_circle_accumulator(edges, radii, angle_step=10)
    circles = find_circle_peaks(
        accs,
        max_circles=max_circles,
        threshold=threshold,
        min_distance=max(min_radius, 22),
    )
    return edges, circles


def draw_circles(img, circles):
    result = img.copy()
    for i, (votes, x, y, r) in enumerate(circles, start=1):
        cv2.circle(result, (x, y), r, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.circle(result, (x, y), 3, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(result, str(i), (x - 10, y + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)
    return result


def run(image_path=None, min_radius=35, max_radius=85, threshold=22, hs_mode=False):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(image_path, cv2.IMREAD_COLOR) if image_path else None
    if img is None:
        img = make_circle_image()
    img = cv2.resize(img, (420, 420), interpolation=cv2.INTER_AREA)

    if hs_mode:
        run_hs_backprojection_demo(img, min_radius, max_radius, threshold)
        return

    edges, circles = detect_circles(
        img,
        min_radius=min_radius,
        max_radius=max_radius,
        radius_step=5,
        threshold=threshold,
        max_circles=6,
    )
    result = draw_circles(img, circles)

    print("Detected circles:")
    for votes, x, y, r in circles:
        print(f"center=({x},{y}), radius={r}, votes={votes}")

    edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    panel = np.hstack([img, edges_bgr, result])
    cv2.imshow("Lab06 Hough Circles", panel)
    output_file = OUTPUT_DIR / "hough_circle_demo.png"
    cv2.imwrite(str(output_file), panel)
    print(f"Saved: {output_file}")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_hs_backprojection_demo(img, min_radius, max_radius, threshold):
    # 정지 이미지에서 ROI를 선택해 HS backprojection과 Hough circle 결과를 동시에 확인한다.
    selector = RoiSelector()
    main_window = "Lab06 Hough Circles"
    edge_window = "Lab06 Canny"
    backproj_window = "Lab06 HS Backprojection"
    for name in [main_window, edge_window, backproj_window]:
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(main_window, selector.on_mouse)

    hist = None
    back_projection = None
    print("Drag ROI on target color, press s to build HS histogram. r resets, q/ESC quits.")
    while True:
        edge_source = None
        if hist is not None:
            back_projection = hs_backprojection(img, hist)
            edge_source = back_projection
        edges, circles = detect_circles(
            img,
            min_radius=min_radius,
            max_radius=max_radius,
            radius_step=5,
            threshold=threshold,
            max_circles=8,
            edge_source=edge_source,
        )
        display = draw_circles(img, circles)
        selected = selector.normalized_roi()
        if selected is not None:
            x, y, w, h = selected
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 200, 255), 2)
        display = draw_text(display, [
            "Drag HS ROI, press s",
            "r: reset | q/ESC: quit",
            f"circles={len(circles)}",
        ])

        cv2.imshow(main_window, display)
        cv2.imshow(edge_window, edges)
        if back_projection is not None:
            cv2.imshow(backproj_window, back_projection)
        else:
            cv2.imshow(backproj_window, np.zeros(img.shape[:2], dtype=np.uint8))

        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("r"):
            selector.reset()
            hist = None
            back_projection = None
        if key == ord("s"):
            selected = selector.normalized_roi()
            if selected is not None:
                hist = build_hs_histogram(img, selected)
                if hist is None:
                    print("ROI에서 충분한 HS 픽셀을 얻지 못했습니다. 더 큰 영역을 선택하세요.")

    cv2.destroyAllWindows()


def run_video(
    video_path,
    output_path=None,
    min_radius=22,
    max_radius=58,
    threshold=18,
    max_frames=80,
    frame_step=5,
    fps=10,
):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        output_path = OUTPUT_DIR / "hough_circle_overlap_video.mp4"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"비디오를 열 수 없습니다: {video_path}")

    writer = None
    written = 0
    frame_index = 0
    while written < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_index % frame_step != 0:
            frame_index += 1
            continue
        frame_index += 1

        frame = resize_keep_aspect(frame, width=420)
        edges, circles = detect_circles(
            frame,
            min_radius=min_radius,
            max_radius=max_radius,
            radius_step=4,
            threshold=threshold,
            max_circles=14,
        )
        result = draw_circles(frame, circles)
        edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        panel = np.hstack([frame, edges_bgr, result])
        cv2.putText(panel, f"frame {frame_index:03d}, circles={len(circles)}",
                    (10, panel.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 0, 255), 2, cv2.LINE_AA)

        if writer is None:
            writer = cv2.VideoWriter(
                str(output_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (panel.shape[1], panel.shape[0]),
            )
            if not writer.isOpened():
                raise RuntimeError(f"출력 비디오를 열 수 없습니다: {output_path}")
        writer.write(panel)
        written += 1

    cap.release()
    if writer is not None:
        writer.release()
    print(f"Saved: {output_path}")
    print(f"Frames written: {written}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=None)
    parser.add_argument("--video", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--min-radius", type=int, default=22)
    parser.add_argument("--max-radius", type=int, default=58)
    parser.add_argument("--threshold", type=int, default=18)
    parser.add_argument("--hs-backprojection", action="store_true", help="select an ROI and show HS histogram backprojection")
    parser.add_argument("--max-frames", type=int, default=80)
    parser.add_argument("--frame-step", type=int, default=5)
    parser.add_argument("--fps", type=int, default=10)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.video:
        run_video(
            args.video,
            output_path=args.output,
            min_radius=args.min_radius,
            max_radius=args.max_radius,
            threshold=args.threshold,
            max_frames=args.max_frames,
            frame_step=args.frame_step,
            fps=args.fps,
        )
    else:
        run(
            args.image,
            min_radius=args.min_radius,
            max_radius=args.max_radius,
            threshold=args.threshold,
            hs_mode=args.hs_backprojection,
        )
