# -*- coding: utf-8 -*-
"""
Lab 03. Webcam histogram equalization
-------------------------------------
웹캠 영상을 YCrCb로 변환한 뒤 Y(밝기) 채널에 히스토그램 균등화를 적용한다.
왼쪽은 원본, 오른쪽은 균등화 결과다.

Run:
    python lab03_webcam_histogram_equalization.py
    python lab03_webcam_histogram_equalization.py --image KakaoTalk_20260628_154932235.jpg
    python lab03_webcam_histogram_equalization.py --display-width 960 --display-height 360
    python lab03_webcam_histogram_equalization.py --preserve-mean
    python lab03_webcam_histogram_equalization.py --mode clahe
"""

import argparse
import sys

import cv2
import numpy as np


def histogram_equalization(gray_img):
    # 1. 밝기값 0~255 각각이 몇 번 나왔는지 histogram을 계산한다.
    hist, _ = np.histogram(gray_img.ravel(), bins=256, range=(0, 256))

    # 2. CDF는 "현재 밝기 이하의 픽셀 개수" 누적값이다.
    cdf = hist.cumsum()
    if not np.any(cdf > 0):
        return gray_img.copy()
    cdf_min = cdf[cdf > 0].min()
    denom = gray_img.size - cdf_min
    if denom == 0:
        return gray_img.copy()
    # 3. CDF를 0~255 범위로 정규화해 lookup table을 만든다.
    lut = np.round((cdf - cdf_min) / denom * 255).clip(0, 255).astype(np.uint8)

    # 4. 원본 픽셀값을 LUT 인덱스로 사용하면 균등화된 밝기 영상이 된다.
    return lut[gray_img]


def shift_to_reference_mean(gray_img, reference_mean):
    shifted = gray_img.astype(np.float32) + (reference_mean - gray_img.mean())
    return np.clip(shifted, 0, 255).astype(np.uint8)


def equalize_bgr_luminance(bgr, mode="equalize", preserve_mean=False, clip_limit=2.0, tile_grid=8):
    # 색상 왜곡을 줄이기 위해 RGB 전체가 아니라 YCrCb의 Y(밝기) 채널만 처리한다.
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    if mode == "clahe":
        # CLAHE는 작은 타일별로 균등화를 적용해 과한 대비 증가를 줄인다.
        clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=(tile_grid, tile_grid),
        )
        y_eq = clahe.apply(y)
    else:
        y_eq = histogram_equalization(y)

    if preserve_mean:
        # 대비 변화만 보고 싶을 때 처리 후 평균 밝기를 원본 평균에 맞춘다.
        y_eq = shift_to_reference_mean(y_eq, y.mean())

    # 처리한 Y와 원래 색차 채널 Cr/Cb를 다시 합쳐 BGR로 되돌린다.
    out = cv2.cvtColor(cv2.merge([y_eq, cr, cb]), cv2.COLOR_YCrCb2BGR)
    return out, float(y.mean()), float(y_eq.mean())


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(out, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out


def resize_keep_aspect(img, width):
    if width <= 0 or img.shape[1] == width:
        return img
    scale = width / img.shape[1]
    return cv2.resize(img, (width, int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)


def run(camera, width, height, display_width, display_height, process_width,
        mode, preserve_mean, clip_limit, tile_grid):
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        print(f"Could not open camera {camera}.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    window = "Lab03 Webcam Histogram Equalization"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, display_width, display_height)
    print("Press q or ESC in the video window to quit. Ctrl+C also exits cleanly.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            frame = resize_keep_aspect(frame, process_width)
            eq, y_mean, eq_mean = equalize_bgr_luminance(
                frame,
                mode=mode,
                preserve_mean=preserve_mean,
                clip_limit=clip_limit,
                tile_grid=tile_grid,
            )
            method = "CLAHE Y" if mode == "clahe" else "HE Y"
            if preserve_mean:
                method += " + mean kept"
            panel = np.hstack([
                label(frame, f"Original, Y mean={y_mean:.1f}"),
                label(eq, f"{method}, Y mean={eq_mean:.1f}"),
            ])
            cv2.imshow(window, panel)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    except KeyboardInterrupt:
        print("\nStopped by Ctrl+C.")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def run_image(image_path, display_width, display_height, process_width,
              mode, preserve_mean, clip_limit, tile_grid):
    # 정지 이미지 실습 모드: 원본과 히스토그램 균등화 결과를 한 번에 비교한다.
    frame = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if frame is None:
        raise FileNotFoundError(f"이미지를 열 수 없습니다: {image_path}")

    image_width = process_width if process_width > 0 else 640
    frame = resize_keep_aspect(frame, image_width)
    eq, y_mean, eq_mean = equalize_bgr_luminance(
        frame,
        mode=mode,
        preserve_mean=preserve_mean,
        clip_limit=clip_limit,
        tile_grid=tile_grid,
    )
    method = "CLAHE Y" if mode == "clahe" else "HE Y"
    if preserve_mean:
        method += " + mean kept"
    panel = np.hstack([
        label(frame, f"Original, Y mean={y_mean:.1f}"),
        label(eq, f"{method}, Y mean={eq_mean:.1f}"),
    ])

    window = "Lab03 Image Histogram Equalization"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, display_width, display_height)
    cv2.imshow(window, panel)
    print(f"Image: {image_path}")
    print(f"Original Y mean: {y_mean:.2f}")
    print(f"Processed Y mean: {eq_mean:.2f}")
    print("Press any key in the image window to quit.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=None, help="input image path; if omitted, webcam is used")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--display-width", type=int, default=960)
    parser.add_argument("--display-height", type=int, default=360)
    parser.add_argument("--process-width", type=int, default=0, help="0 keeps camera resolution")
    parser.add_argument("--mode", choices=["equalize", "clahe"], default="equalize",
                        help="equalize is classic global HE, clahe is local contrast HE")
    parser.add_argument("--preserve-mean", action="store_true",
                        help="shift processed Y channel to keep original average brightness")
    parser.add_argument("--clip-limit", type=float, default=2.0, help="CLAHE contrast limit")
    parser.add_argument("--tile-grid", type=int, default=8, help="CLAHE tile grid size")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.image:
        run_image(
            args.image,
            args.display_width,
            args.display_height,
            args.process_width,
            args.mode,
            args.preserve_mean,
            args.clip_limit,
            args.tile_grid,
        )
    else:
        run(
            args.camera,
            args.width,
            args.height,
            args.display_width,
            args.display_height,
            args.process_width,
            args.mode,
            args.preserve_mean,
            args.clip_limit,
            args.tile_grid,
        )
