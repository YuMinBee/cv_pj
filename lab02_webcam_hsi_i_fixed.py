# -*- coding: utf-8 -*-
"""
Lab 02. Webcam RGB -> HSI -> fixed I -> RGB
------------------------------------------------
웹캠 프레임을 HSI로 바꾼 뒤 I(명도)를 상수로 고정하고 다시 RGB로 복원한다.
H/S는 유지되고 I만 바뀌면 색감과 밝기가 어떻게 분리되는지 관찰한다.

Run:
    python lab02_webcam_hsi_i_fixed.py
    python lab02_webcam_hsi_i_fixed.py --show-maps
    python lab02_webcam_hsi_i_fixed.py --display-width 640 --display-height 420
"""

import argparse
import sys

import cv2
import numpy as np


def rgb_to_hsi(img):
    eps = 1e-8
    R, G, B = img[..., 0], img[..., 1], img[..., 2]

    # I(Intensity)는 RGB 세 채널의 평균 밝기이다.
    I = (R + G + B) / 3.0

    # S(Saturation)는 색이 얼마나 선명한지 나타내며, 최소 RGB 성분을 이용해 계산한다.
    min_rgb = np.minimum(np.minimum(R, G), B)
    S = 1.0 - (3.0 * min_rgb) / (R + G + B + eps)
    S = np.clip(S, 0, 1)

    # H(Hue)는 RGB 성분의 상대적인 각도로 계산한다.
    numerator = 0.5 * ((R - G) + (R - B))
    denominator = np.sqrt((R - G) ** 2 + (R - B) * (G - B)) + eps
    theta = np.rad2deg(np.arccos(np.clip(numerator / denominator, -1.0, 1.0)))
    H = np.where(B <= G, theta, 360.0 - theta)
    H = np.where((R == G) & (G == B), 0.0, H)
    return H, S, I


def hsi_to_rgb(H, S, I):
    # HSI를 다시 RGB로 되돌린다. H의 범위에 따라 세 구간으로 나누어 계산한다.
    H = np.asarray(H, dtype=np.float64) % 360.0
    S = np.asarray(S, dtype=np.float64)
    I = np.asarray(I, dtype=np.float64)
    R = np.zeros_like(H)
    G = np.zeros_like(H)
    B = np.zeros_like(H)
    deg60 = np.deg2rad(60.0)

    m = (H >= 0) & (H < 120)
    h = np.deg2rad(H[m])
    B[m] = I[m] * (1 - S[m])
    R[m] = I[m] * (1 + (S[m] * np.cos(h)) / np.cos(deg60 - h))
    G[m] = 3 * I[m] - (R[m] + B[m])

    m = (H >= 120) & (H < 240)
    h = np.deg2rad(H[m] - 120)
    R[m] = I[m] * (1 - S[m])
    G[m] = I[m] * (1 + (S[m] * np.cos(h)) / np.cos(deg60 - h))
    B[m] = 3 * I[m] - (R[m] + G[m])

    m = (H >= 240) & (H < 360)
    h = np.deg2rad(H[m] - 240)
    G[m] = I[m] * (1 - S[m])
    B[m] = I[m] * (1 + (S[m] * np.cos(h)) / np.cos(deg60 - h))
    R[m] = 3 * I[m] - (G[m] + B[m])
    return np.clip(np.stack([R, G, B], axis=-1), 0, 1)


def to_h_map_bgr(H):
    hue = np.uint8(np.clip(H / 2, 0, 179))
    hsv = np.dstack([hue, np.full_like(hue, 255), np.full_like(hue, 255)])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out


def create_resizable_windows(window_names, display_width, display_height):
    for name in window_names:
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(name, display_width, display_height)


def run(camera, width, height, fixed_i, show_maps, combined, display_width, display_height, process_width):
    # 웹캠 프레임을 읽어 H/S는 유지하고 I만 fixed_i 상수로 바꿔 복원한다.
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        print(f"Could not open camera {camera}.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    if combined:
        create_resizable_windows(["Lab02 Original vs HSI with fixed I"], display_width * 2, display_height)
    else:
        window_names = ["Lab02 Original RGB", "Lab02 HSI -> RGB with fixed I"]
        if show_maps:
            window_names.extend(["Lab02 H map", "Lab02 S map", "Lab02 I map"])
        create_resizable_windows(window_names, display_width, display_height)

    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        bgr = cv2.flip(bgr, 1)
        if process_width > 0 and bgr.shape[1] != process_width:
            scale = process_width / bgr.shape[1]
            bgr = cv2.resize(
                bgr,
                (process_width, int(bgr.shape[0] * scale)),
                interpolation=cv2.INTER_AREA,
            )

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
        H, S, I = rgb_to_hsi(rgb)

        # 모든 픽셀의 I를 같은 상수로 채워 밝기 성분만 고정한다.
        fixed = np.full_like(I, fixed_i)
        restored_rgb = hsi_to_rgb(H, S, fixed)
        restored_bgr = cv2.cvtColor(np.uint8(restored_rgb * 255), cv2.COLOR_RGB2BGR)

        original = label(bgr, "Original RGB")
        restored = label(restored_bgr, f"RGB -> HSI -> I fixed({fixed_i:.2f}) -> RGB")

        if combined:
            top = np.hstack([original, restored])
            if show_maps:
                h_bgr = to_h_map_bgr(H)
                s_bgr = cv2.cvtColor(np.uint8(S * 255), cv2.COLOR_GRAY2BGR)
                i_bgr = cv2.cvtColor(np.uint8(I * 255), cv2.COLOR_GRAY2BGR)
                map_w = top.shape[1] // 3
                h_bgr = cv2.resize(h_bgr, (map_w, bgr.shape[0]), interpolation=cv2.INTER_AREA)
                s_bgr = cv2.resize(s_bgr, (map_w, bgr.shape[0]), interpolation=cv2.INTER_AREA)
                i_bgr = cv2.resize(i_bgr, (top.shape[1] - 2 * map_w, bgr.shape[0]), interpolation=cv2.INTER_AREA)
                bottom = np.hstack([label(h_bgr, "H map"), label(s_bgr, "S map"), label(i_bgr, "I map")])
                display = np.vstack([top, bottom])
            else:
                display = top

            cv2.imshow("Lab02 Original vs HSI with fixed I", display)
        else:
            cv2.imshow("Lab02 Original RGB", original)
            cv2.imshow("Lab02 HSI -> RGB with fixed I", restored)
            if show_maps:
                cv2.imshow("Lab02 H map", label(to_h_map_bgr(H), "H map"))
                cv2.imshow("Lab02 S map", label(cv2.cvtColor(np.uint8(S * 255), cv2.COLOR_GRAY2BGR), "S map"))
                cv2.imshow("Lab02 I map", label(cv2.cvtColor(np.uint8(I * 255), cv2.COLOR_GRAY2BGR), "I map"))

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break

    cap.release()
    cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fixed-i", type=float, default=0.5)
    parser.add_argument("--show-maps", action="store_true", help="also show H, S, I feature maps")
    parser.add_argument("--combined", action="store_true", help="show all outputs in one combined window")
    parser.add_argument("--display-width", type=int, default=480, help="initial OpenCV window width")
    parser.add_argument("--display-height", type=int, default=320, help="initial OpenCV window height")
    parser.add_argument(
        "--process-width",
        type=int,
        default=0,
        help="resize frames before processing; 0 keeps camera resolution",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        args.camera,
        args.width,
        args.height,
        args.fixed_i,
        args.show_maps,
        args.combined,
        args.display_width,
        args.display_height,
        args.process_width,
    )
