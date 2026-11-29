# -*- coding: utf-8 -*-
"""
Lab 07 extension. Hand path drawing with Mean Shift
---------------------------------------------------
손 영역을 Mean Shift로 추적하면서 추적 창의 중심점 경로를 화면에 남긴다.
공중에서 사인을 쓰듯이 손을 움직이면 궤적이 누적된다.

Run:
    python lab07_hand_path_drawing.py

Controls:
    Drag mouse: select hand region
    s: start/restart tracking with selected region
    c: clear path
    p: pause/resume path drawing
    r: reset tracking and path
    b: show/hide HS backprojection window
    q or ESC: quit
"""

import argparse
import sys

import cv2
import numpy as np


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
        # 드래그 시작점과 끝점으로부터 항상 왼쪽 위 기준의 (x, y, w, h)를 만든다.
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


def build_hand_histogram(frame, track_window):
    # 선택한 손 ROI의 H/S 색 분포를 histogram으로 만든다.
    x, y, w, h = track_window
    roi = frame[y:y + h, x:x + w]
    if roi.size == 0:
        return None

    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv_roi, np.array((0, 30, 40)), np.array((180, 255, 255)))
    if cv2.countNonZero(mask) < 30:
        return None

    hist = cv2.calcHist([hsv_roi], [0, 1], mask, [30, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
    return hist


def clip_window(window, frame_shape):
    # 추적 창이 프레임 밖으로 나가지 않도록 좌표와 크기를 제한한다.
    x, y, w, h = window
    frame_h, frame_w = frame_shape[:2]
    x = int(np.clip(x, 0, max(0, frame_w - 1)))
    y = int(np.clip(y, 0, max(0, frame_h - 1)))
    w = int(np.clip(w, 1, frame_w - x))
    h = int(np.clip(h, 1, frame_h - y))
    return (x, y, w, h)


def resize_keep_aspect(frame, process_width):
    if process_width <= 0 or frame.shape[1] == process_width:
        return frame
    scale = process_width / frame.shape[1]
    return cv2.resize(frame, (process_width, int(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)


def draw_text(frame, lines):
    y = 30
    for line in lines:
        cv2.putText(frame, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.68,
                    (255, 255, 255), 2, cv2.LINE_AA)
        y += 28


def draw_path(path_canvas, prev_center, center, color, thickness):
    # 이전 중심점과 현재 중심점을 선으로 이어 손 이동 경로를 누적한다.
    if prev_center is not None:
        cv2.line(path_canvas, prev_center, center, color, thickness, cv2.LINE_AA)
    cv2.circle(path_canvas, center, max(2, thickness), color, -1, cv2.LINE_AA)


def run(
    camera_index,
    width,
    height,
    display_width,
    display_height,
    process_width,
    line_thickness,
    show_backprojection,
):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Could not open camera index {camera_index}.")
        print("Try another index, for example: python lab07_hand_path_drawing.py --camera 1")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    selector = RoiSelector()
    window_name = "Hand Path Drawing"
    backprojection_window = "HS Backprojection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, display_width, display_height)
    cv2.namedWindow(backprojection_window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(backprojection_window, display_width, display_height)
    cv2.setMouseCallback(window_name, selector.on_mouse)

    hist = None
    track_window = None
    path_canvas = None
    prev_center = None
    draw_enabled = True
    term_criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)

    print("Drag hand ROI, press s to start. Move your hand to draw a path.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Could not read a frame from the camera.")
                break

            frame = cv2.flip(frame, 1)
            frame = resize_keep_aspect(frame, process_width)
            if path_canvas is None or path_canvas.shape != frame.shape:
                path_canvas = np.zeros_like(frame)
                prev_center = None

            display = frame.copy()

            if hist is not None and track_window is not None:
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                # ROI histogram과 비슷한 H/S 색 분포를 가진 픽셀을 backprojection으로 찾는다.
                back_projection = cv2.calcBackProject([hsv], [0, 1], hist, [0, 180, 0, 256], 1)
                valid_mask = cv2.inRange(hsv, np.array((0, 30, 40)), np.array((180, 255, 255)))
                back_projection = cv2.bitwise_and(back_projection, valid_mask)
                back_projection = cv2.GaussianBlur(back_projection, (5, 5), 0)
                if show_backprojection:
                    cv2.imshow(backprojection_window, back_projection)

                track_window = clip_window(track_window, frame.shape)
                # Mean Shift는 backprojection 값이 큰 방향으로 추적 창을 이동시킨다.
                _, track_window = cv2.meanShift(back_projection, track_window, term_criteria)
                track_window = clip_window(track_window, frame.shape)

                x, y, w, h = track_window
                center = (x + w // 2, y + h // 2)
                if draw_enabled:
                    # 추적 창의 중심점 이동을 별도 canvas에 누적한다.
                    draw_path(path_canvas, prev_center, center, (0, 0, 255), line_thickness)
                    prev_center = center
                else:
                    prev_center = center

                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.circle(display, center, 5, (0, 255, 255), -1, cv2.LINE_AA)
            elif show_backprojection:
                cv2.imshow(backprojection_window, np.zeros(frame.shape[:2], dtype=np.uint8))

            selected = selector.normalized_roi()
            if selected is not None:
                x, y, w, h = selected
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 200, 255), 2)

            display = cv2.addWeighted(display, 1.0, path_canvas, 0.9, 0)
            draw_text(
                display,
                [
                    "Drag hand ROI, press s",
                    "b: HS backprojection | c: clear | p: pause | r: reset | q/ESC: quit",
                    f"path drawing: {'ON' if draw_enabled else 'PAUSED'}",
                ],
            )
            cv2.imshow(window_name, display)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q")):
                break
            if key == ord("c"):
                path_canvas[:] = 0
                prev_center = None
            if key == ord("p"):
                draw_enabled = not draw_enabled
                prev_center = None
            if key == ord("b"):
                show_backprojection = not show_backprojection
                if show_backprojection:
                    cv2.namedWindow(backprojection_window, cv2.WINDOW_NORMAL)
                    cv2.resizeWindow(backprojection_window, display_width, display_height)
                else:
                    cv2.destroyWindow(backprojection_window)
            if key == ord("r"):
                selector.reset()
                hist = None
                track_window = None
                path_canvas[:] = 0
                prev_center = None
            if key == ord("s"):
                selected = selector.normalized_roi()
                if selected is not None:
                    # s를 누른 순간의 선택 영역을 추적 시작 창과 histogram 기준으로 사용한다.
                    track_window = clip_window(selected, frame.shape)
                    hist = build_hand_histogram(frame, track_window)
                    if hist is None:
                        print("Selected ROI has too few valid color pixels. Select a brighter hand region.")
                        track_window = None
                    else:
                        prev_center = None
    except KeyboardInterrupt:
        print("\nStopped by Ctrl+C.")

    cap.release()
    cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(description="Draw a hand movement path with Mean Shift tracking.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--display-width", type=int, default=960)
    parser.add_argument("--display-height", type=int, default=540)
    parser.add_argument("--process-width", type=int, default=0, help="resize before processing; 0 keeps camera size")
    parser.add_argument("--line-thickness", type=int, default=5)
    parser.add_argument("--hide-backprojection", action="store_true", help="start with HS backprojection window hidden")
    return parser.parse_args()


def main():
    args = parse_args()
    run(
        args.camera,
        args.width,
        args.height,
        args.display_width,
        args.display_height,
        args.process_width,
        args.line_thickness,
        not args.hide_backprojection,
    )


if __name__ == "__main__":
    main()
