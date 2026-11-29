# -*- coding: utf-8 -*-
"""
Lab 04. Coin counting with YCbCr + Otsu + morphology + CCL
----------------------------------------------------------
흰 종이 위 동전 영상을 YCrCb로 변환하고 Y 채널에서 Otsu threshold를 적용한다.
이후 morphology로 구멍/잡음을 정리하고 Connected Component Labeling으로 동전 수를 센다.

Run:
    python lab04_coin_count.py
    python lab04_coin_count.py --image coins.jpg
    python lab04_coin_count.py --video E:\cv_data\coin.mp4
"""

import argparse
from pathlib import Path

import cv2
import numpy as np


OUTPUT_DIR = Path("outputs") / "lab04_coins"


def make_synthetic_coin_image():
    img = np.full((520, 760, 3), 245, dtype=np.uint8)
    coins = [
        ((170, 170), 58, (150, 150, 145)),
        ((330, 160), 70, (170, 170, 160)),
        ((530, 190), 58, (145, 145, 140)),
        ((250, 350), 70, (165, 165, 155)),
        ((500, 360), 58, (150, 150, 145)),
    ]
    for center, radius, color in coins:
        cv2.circle(img, center, radius, color, -1, cv2.LINE_AA)
        cv2.circle(img, center, radius - 12, tuple(max(c - 25, 0) for c in color), 2, cv2.LINE_AA)
        cv2.circle(img, center, radius, (105, 105, 100), 2, cv2.LINE_AA)
    noise = np.random.default_rng(2).normal(0, 3, img.shape).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def count_coins(bgr, min_area=1200):
    # 흰 종이와 동전의 밝기 차이를 쓰기 위해 YCrCb의 Y(밝기) 채널을 사용한다.
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[..., 0]

    # 흰 종이는 밝고 동전은 상대적으로 어둡다. THRESH_BINARY_INV로 동전을 흰색으로 만든다.
    otsu_value, binary = cv2.threshold(y, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    # closing은 동전 내부의 작은 구멍을 메우고, opening은 작은 잡음을 제거한다.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)

    # 연결된 흰 영역 하나를 동전 후보 하나로 본다. stats에 bounding box와 면적이 들어 있다.
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(opened, connectivity=8)
    result = bgr.copy()
    count = 0
    for label in range(1, n_labels):
        x, y0, w, h, area = stats[label]
        # 너무 작은 연결 요소는 먼지/잡음일 가능성이 커서 제외한다.
        if area < min_area:
            continue
        count += 1
        # connected component의 bounding box를 빨간 사각형으로 표시한다.
        cv2.rectangle(result, (x, y0), (x + w, y0 + h), (0, 0, 255), 2)
        cx, cy = centroids[label]
        cv2.putText(result, str(count), (int(cx) - 10, int(cy) + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)

    return result, ycrcb[..., 0], binary, opened, count, otsu_value


def label(img, text):
    out = img.copy()
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(out, (0, 0), (out.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(out, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out


def make_result_panel(bgr, min_area):
    # 중간 결과를 한 화면에 모아 학생들이 처리 흐름을 확인할 수 있게 한다.
    result, y, binary, morph, count, otsu = count_coins(bgr, min_area=min_area)
    y_bgr = cv2.cvtColor(y, cv2.COLOR_GRAY2BGR)
    bin_bgr = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    morph_bgr = cv2.cvtColor(morph, cv2.COLOR_GRAY2BGR)
    top = np.hstack([label(bgr, "Input RGB"), label(y_bgr, "Y channel")])
    bottom = np.hstack([label(bin_bgr, "Otsu binary"), label(morph_bgr, f"Morphology, count={count}")])
    left = np.vstack([top, bottom])
    result_panel = cv2.resize(label(result, "Connected components"), (bgr.shape[1], left.shape[0]))
    return np.hstack([left, result_panel]), count, otsu


def resize_keep_aspect(img, width=540):
    h, w = img.shape[:2]
    scale = width / w
    return cv2.resize(img, (width, int(h * scale)), interpolation=cv2.INTER_AREA)


def run(image_path=None, min_area=1200):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    bgr = cv2.imread(image_path, cv2.IMREAD_COLOR) if image_path else None
    if bgr is None:
        bgr = make_synthetic_coin_image()

    bgr = resize_keep_aspect(bgr, width=540)
    panel, count, otsu = make_result_panel(bgr, min_area)
    print(f"Otsu threshold: {otsu:.1f}")
    print(f"Coin count: {count}")

    cv2.imshow("Lab04 Coin Count", panel)
    output_file = OUTPUT_DIR / "coin_count_result.png"
    cv2.imwrite(str(output_file), panel)
    print(f"Saved: {output_file}")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_video(video_path, output_path=None, min_area=1200, max_frames=120, frame_step=3, fps=10):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        output_path = OUTPUT_DIR / "coin_count_video.mp4"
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

        frame = resize_keep_aspect(frame, width=540)
        panel, count, otsu = make_result_panel(frame, min_area)
        cv2.putText(panel, f"frame {frame_index:03d}, count={count}, otsu={otsu:.0f}",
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
    parser.add_argument("--image", default=None, help="coin image path")
    parser.add_argument("--video", default=None, help="coin video path")
    parser.add_argument("--output", default=None, help="output video path")
    parser.add_argument("--min-area", type=int, default=1200)
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--frame-step", type=int, default=3)
    parser.add_argument("--fps", type=int, default=10)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.video:
        run_video(args.video, args.output, args.min_area, args.max_frames, args.frame_step, args.fps)
    else:
        run(args.image, args.min_area)
