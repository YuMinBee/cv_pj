# -*- coding: utf-8 -*-
"""
Lab 02. Webcam RGB -> HSI -> interactive I -> RGB
--------------------------------------------------
웹캠 프레임을 HSI로 바꾼 뒤 H/S는 유지하고 I(명도)를 바꿔 RGB로 복원한다.

기본 동작은 HSI->RGB 복원 결과 창의 trackbar로 I 값을 실시간 조절하는 것이다.

Run:
    python lab02_webcam_hsi_i_mean_fixed.py
    python lab02_webcam_hsi_i_mean_fixed.py --compare-images KakaoTalk_20260628_154932235.jpg KakaoTalk_20260628_154932235_01.jpg
    python lab02_webcam_hsi_i_mean_fixed.py --image KakaoTalk_20260628_154932235_01.jpg
    python lab02_webcam_hsi_i_mean_fixed.py --show-maps --combined
    python lab02_webcam_hsi_i_mean_fixed.py --i-mode frame-mean
    python lab02_webcam_hsi_i_mean_fixed.py --i-mode original
    python lab02_webcam_hsi_i_mean_fixed.py --show-stats
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


DEFAULT_COMPARE_IMAGES = (
    "KakaoTalk_20260628_154932235.jpg",
    "KakaoTalk_20260628_154932235_01.jpg",
)


def rgb_to_hsi(img):
    """RGB float image [0, 1] -> H[0, 360), S[0, 1], I[0, 1]."""
    eps = 1e-8
    R, G, B = img[..., 0], img[..., 1], img[..., 2]

    # I(Intensity)는 RGB 세 채널의 평균 밝기이다.
    I = (R + G + B) / 3.0

    # S(Saturation)는 가장 작은 RGB 성분이 전체 밝기에 비해 얼마나 작은지로 계산한다.
    min_rgb = np.minimum(np.minimum(R, G), B)
    S = 1.0 - (3.0 * min_rgb) / (R + G + B + eps)
    S = np.clip(S, 0, 1)

    # H(Hue)는 RGB 성분의 상대적인 각도이다.
    numerator = 0.5 * ((R - G) + (R - B))
    denominator = np.sqrt((R - G) ** 2 + (R - B) * (G - B)) + eps
    theta = np.rad2deg(np.arccos(np.clip(numerator / denominator, -1.0, 1.0)))

    H = np.where(B <= G, theta, 360.0 - theta)

    # 완전한 무채색에서는 hue가 의미 없으므로 0으로 둔다.
    H = np.where((R == G) & (G == B), 0.0, H)
    return H, S, I


def hsi_to_rgb(H, S, I, return_clip_mask=False):
    """HSI -> RGB float image [0, 1].

    return_clip_mask=True이면 clipping이 발생한 픽셀/채널 위치도 함께 반환한다.
    """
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

    raw_rgb = np.stack([R, G, B], axis=-1)
    clip_mask = (raw_rgb < 0) | (raw_rgb > 1)
    rgb = np.clip(raw_rgb, 0, 1)

    if return_clip_mask:
        return rgb, clip_mask
    return rgb


def make_intensity_map(I, mode, slider_i):
    """원본 I에서 실험용 I map을 만든다."""
    if mode == "original":
        # 원본 I를 그대로 쓰면 HSI 변환 후 복원이 원본과 거의 같아야 한다.
        return I, "original I", float(np.mean(I))

    if mode == "frame-mean":
        # 프레임 전체 평균 밝기 하나로 모든 픽셀의 I를 통일한다.
        i_value = float(np.mean(I))
        return np.full_like(I, i_value), f"frame mean I={i_value:.3f}", i_value

    if mode == "slider":
        # 트랙바 값 하나를 전체 I map으로 사용해 밝기 파라미터를 직접 조절한다.
        i_value = float(np.clip(slider_i, 0.0, 1.0))
        return np.full_like(I, i_value), f"slider I={i_value:.2f}", i_value

    raise ValueError(f"Unknown i-mode: {mode}")


def to_h_map_bgr(H):
    # OpenCV HSV hue range: 0~179, HSI hue range: 0~360.
    hue = np.uint8(np.clip(H / 2, 0, 179))
    hsv = np.dstack([hue, np.full_like(hue, 255), np.full_like(hue, 255)])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def to_hs_map_bgr(H, S):
    hue = np.uint8(np.clip(H / 2, 0, 179))
    sat = np.uint8(np.round(np.clip(S, 0, 1) * 255))
    hsv = np.dstack([hue, sat, np.full_like(hue, 255)])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(
        out,
        text,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return out


def create_resizable_windows(window_names, display_width, display_height):
    for name in window_names:
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(name, display_width, display_height)


def resize_keep_aspect(img, width):
    if width <= 0 or img.shape[1] == width:
        return img
    scale = width / img.shape[1]
    return cv2.resize(img, (width, int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)


def noop(_value):
    pass


def make_hsi_display_images(bgr, i_mode, slider_i):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    H, S, I = rgb_to_hsi(rgb)
    selected_I, i_label, i_value = make_intensity_map(I, i_mode, slider_i)

    restored_rgb, clip_mask = hsi_to_rgb(H, S, selected_I, return_clip_mask=True)
    restored_bgr = cv2.cvtColor(np.uint8(np.round(restored_rgb * 255)), cv2.COLOR_RGB2BGR)

    clip_pixel_ratio = np.mean(np.any(clip_mask, axis=-1)) * 100.0
    original = label(bgr, "Original frame")
    restored = label(restored_bgr, f"HSI -> {i_label} -> RGB | clip {clip_pixel_ratio:.1f}%")
    h_bgr = label(to_h_map_bgr(H), "H map")
    s_bgr = label(cv2.cvtColor(np.uint8(np.round(S * 255)), cv2.COLOR_GRAY2BGR), "S map")
    i_bgr = label(cv2.cvtColor(np.uint8(np.round(I * 255)), cv2.COLOR_GRAY2BGR), "Original I map")
    stats = {
        "i_mean": float(np.mean(I)),
        "i_min": float(np.min(I)),
        "i_max": float(np.max(I)),
        "selected": i_value,
        "clip_pixel_ratio": float(clip_pixel_ratio),
    }
    return original, restored, h_bgr, s_bgr, i_bgr, stats


def make_hsi_analysis_images(bgr):
    # 두 이미지 비교 모드에서 원본, H-S map, I map을 한꺼번에 만든다.
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    H, S, I = rgb_to_hsi(rgb)
    hs_bgr = label(to_hs_map_bgr(H, S), "H-S map, I removed")
    i_bgr = label(cv2.cvtColor(np.uint8(np.round(I * 255)), cv2.COLOR_GRAY2BGR), "I map")
    return label(bgr, "Original"), hs_bgr, i_bgr


def make_restored_with_slider_i(bgr, slider_i):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    H, S, _I = rgb_to_hsi(rgb)
    fixed_I = np.full(H.shape, np.clip(slider_i, 0.0, 1.0), dtype=np.float64)
    restored_rgb, clip_mask = hsi_to_rgb(H, S, fixed_I, return_clip_mask=True)
    restored_bgr = cv2.cvtColor(np.uint8(np.round(restored_rgb * 255)), cv2.COLOR_RGB2BGR)
    clip_pixel_ratio = np.mean(np.any(clip_mask, axis=-1)) * 100.0
    return label(restored_bgr, f"H/S + slider I={slider_i:.2f} | clip {clip_pixel_ratio:.1f}%")


def compare_restored_pixel(state, x, y):
    # 비교 모드의 4번째 행(복원 결과)에서 클릭한 좌표만 픽셀 비교 대상으로 사용한다.
    row_h = state["row_h"]
    widths = state["widths"]
    restored = state["restored"]
    if len(restored) != 2:
        return

    if not (row_h * 2 <= y < row_h * 3):
        state["message"] = "Click the 3rd row: restored images"
        return

    local_y = y - row_h * 2
    split_x = widths[0]
    if x < split_x:
        image_idx = 0
        local_x = x
    else:
        image_idx = 1
        local_x = x - split_x

    if not (0 <= local_x < widths[image_idx] and 0 <= local_y < row_h):
        return

    other_idx = 1 - image_idx
    other_x = int(np.clip(local_x, 0, widths[other_idx] - 1))
    p1 = restored[image_idx][local_y, local_x].astype(np.int16)
    p2 = restored[other_idx][local_y, other_x].astype(np.int16)
    diff = np.abs(p1 - p2)

    # RGB 결과가 다른 이유를 설명하기 위해 원본 H/S/I 차이도 함께 계산한다.
    H1 = float(state["H"][image_idx][local_y, local_x])
    H2 = float(state["H"][other_idx][local_y, other_x])
    S1 = float(state["S"][image_idx][local_y, local_x])
    S2 = float(state["S"][other_idx][local_y, other_x])
    I1 = float(state["I"][image_idx][local_y, local_x])
    I2 = float(state["I"][other_idx][local_y, other_x])
    hue_diff = abs(H1 - H2)
    hue_diff = min(hue_diff, 360.0 - hue_diff)
    sat_diff = abs(S1 - S2)
    intensity_diff = abs(I1 - I2)
    exact = bool(np.array_equal(p1, p2))
    tol = state["tolerance"]
    close = bool(np.all(diff <= tol))

    state["selected"] = (image_idx, local_x, local_y, other_x, p1, p2, diff, exact, close)
    state["message"] = (
        f"clicked img{image_idx + 1} ({local_x},{local_y}) vs img{other_idx + 1} ({other_x},{local_y}) | "
        f"exact={exact}, within tol {tol}={close}, diff BGR={diff.tolist()}"
    )
    state["detail_message"] = (
        f"H diff={hue_diff:.1f} deg, S diff={sat_diff:.3f}, original I diff={intensity_diff:.3f} | "
        f"same RGB needs same H/S plus same slider I"
    )
    print(state["message"])
    print(state["detail_message"])


def on_compare_mouse(event, x, y, flags, state):
    if event == cv2.EVENT_LBUTTONDOWN:
        compare_restored_pixel(state, x, y)


def draw_compare_selection(display, state):
    selected = state.get("selected")
    if selected is None:
        return display

    image_idx, local_x, local_y, other_x, _p1, _p2, _diff, exact, close = selected
    row_h = state["row_h"]
    widths = state["widths"]
    y = row_h * 2 + local_y
    x1 = local_x if image_idx == 0 else widths[0] + local_x
    other_idx = 1 - image_idx
    x2 = other_x if other_idx == 0 else widths[0] + other_x
    color = (0, 220, 0) if exact else ((0, 220, 255) if close else (0, 0, 255))
    cv2.circle(display, (int(x1), int(y)), 6, color, 2, cv2.LINE_AA)
    cv2.circle(display, (int(x2), int(y)), 6, color, 2, cv2.LINE_AA)
    cv2.line(display, (int(x1), int(y)), (int(x2), int(y)), color, 1, cv2.LINE_AA)
    return display


def make_combined_display(original, restored, h_bgr=None, s_bgr=None, i_bgr=None):
    top = np.hstack([original, restored])
    if h_bgr is None or s_bgr is None or i_bgr is None:
        return top

    map_w = top.shape[1] // 3
    h_bgr = cv2.resize(h_bgr, (map_w, original.shape[0]), interpolation=cv2.INTER_AREA)
    s_bgr = cv2.resize(s_bgr, (map_w, original.shape[0]), interpolation=cv2.INTER_AREA)
    i_bgr = cv2.resize(i_bgr, (top.shape[1] - 2 * map_w, original.shape[0]), interpolation=cv2.INTER_AREA)
    bottom = np.hstack([h_bgr, s_bgr, i_bgr])
    return np.vstack([top, bottom])


def run_image(
    image_path,
    i_mode,
    show_maps,
    combined,
    display_width,
    display_height,
    process_width,
    show_stats,
):
    bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"이미지를 열 수 없습니다: {image_path}")

    image_width = process_width if process_width > 0 else 640
    bgr = resize_keep_aspect(bgr, image_width)

    combined_window = "Lab02 Original vs HSI with selected I"
    result_window = "Lab02 HSI -> RGB with selected I"
    if combined:
        create_resizable_windows([combined_window], display_width * 2, display_height)
    else:
        window_names = ["Lab02 Original", result_window]
        if show_maps:
            window_names.extend(["Lab02 H map", "Lab02 S map", "Lab02 I map"])
        create_resizable_windows(window_names, display_width, display_height)

    slider_window = combined_window if combined else result_window
    if i_mode == "slider":
        cv2.createTrackbar("I x100", slider_window, 50, 100, noop)

    printed_stats = False
    while True:
        slider_i = cv2.getTrackbarPos("I x100", slider_window) / 100.0 if i_mode == "slider" else 0.0
        original, restored, h_bgr, s_bgr, i_bgr, stats = make_hsi_display_images(bgr, i_mode, slider_i)

        if show_stats and not printed_stats:
            print(
                f"I mean={stats['i_mean']:.4f}, I min={stats['i_min']:.4f}, I max={stats['i_max']:.4f}, "
                f"selected={stats['selected']:.4f}, clipped pixels={stats['clip_pixel_ratio']:.2f}%"
            )
            printed_stats = True

        if combined:
            cv2.imshow(combined_window, make_combined_display(
                original,
                restored,
                h_bgr if show_maps else None,
                s_bgr if show_maps else None,
                i_bgr if show_maps else None,
            ))
        else:
            cv2.imshow("Lab02 Original", original)
            cv2.imshow(result_window, restored)
            if show_maps:
                cv2.imshow("Lab02 H map", h_bgr)
                cv2.imshow("Lab02 S map", s_bgr)
                cv2.imshow("Lab02 I map", i_bgr)

        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q")):
            break

    cv2.destroyAllWindows()


def run_compare_images(
    image_paths,
    display_width,
    display_height,
    process_width,
):
    # 밝기가 다른 두 사진을 동시에 띄워 H/S는 비슷하고 I는 다르게 나오는지 비교한다.
    images = []
    image_width = process_width if process_width > 0 else 480
    for path in image_paths:
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"이미지를 열 수 없습니다: {path}")
        images.append(resize_keep_aspect(bgr, image_width))

    min_h = min(img.shape[0] for img in images)
    images = [
        cv2.resize(img, (img.shape[1], min_h), interpolation=cv2.INTER_AREA)
        if img.shape[0] != min_h else img
        for img in images
    ]

    panels = [make_hsi_analysis_images(img) for img in images]
    hsi_values = []
    for img in images:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
        hsi_values.append(rgb_to_hsi(rgb))
    original_row = np.hstack([panel[0] for panel in panels])
    hs_row = np.hstack([panel[1] for panel in panels])

    window = "Lab02 HSI Image Comparison"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, display_width * 2, display_height * 2)
    cv2.createTrackbar("I x100", window, 50, 100, noop)
    cv2.createTrackbar("same tol", window, 5, 30, noop)
    state = {
        "row_h": min_h,
        "widths": [img.shape[1] for img in images],
        "restored": [],
        "H": [item[0] for item in hsi_values],
        "S": [item[1] for item in hsi_values],
        "I": [item[2] for item in hsi_values],
        "tolerance": 5,
        "selected": None,
        "message": "Click a pixel in the 3rd row to compare restored pixels",
        "detail_message": "The restored pixels match only when the two source pixels have the same H and S",
    }
    cv2.setMouseCallback(window, on_compare_mouse, state)
    print("Move I x100 to adjust both restored images. Press q/ESC in the comparison window to quit.")

    while True:
        # 같은 I 값을 두 이미지의 H/S에 넣어 복원 결과를 실시간으로 비교한다.
        slider_i = cv2.getTrackbarPos("I x100", window) / 100.0
        state["tolerance"] = cv2.getTrackbarPos("same tol", window)
        restored_images = [make_restored_with_slider_i(img, slider_i) for img in images]
        state["restored"] = restored_images
        restored_row = np.hstack(restored_images)
        display = np.vstack([original_row, hs_row, restored_row])
        display = draw_compare_selection(display, state)
        cv2.putText(display, "H-S maps stay similar; slider controls restored I",
                    (10, display.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(display, state["message"][:120],
                    (10, display.shape[0] - 42), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(display, state["detail_message"][:120],
                    (10, display.shape[0] - 68), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.imshow(window, display)
        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q")):
            break
    cv2.destroyAllWindows()


def run(
    camera,
    width,
    height,
    i_mode,
    show_maps,
    combined,
    display_width,
    display_height,
    process_width,
    show_stats,
):
    # 웹캠 모드: 실시간 프레임에 대해 HSI 변환과 I 조절 결과를 확인한다.
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        print(f"Could not open camera {camera}.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    combined_window = "Lab02 Original vs HSI with selected I"
    result_window = "Lab02 HSI -> RGB with selected I"

    if combined:
        create_resizable_windows([combined_window], display_width * 2, display_height)
    else:
        window_names = ["Lab02 Original", result_window]
        if show_maps:
            window_names.extend(["Lab02 H map", "Lab02 S map", "Lab02 I map"])
        create_resizable_windows(window_names, display_width, display_height)

    slider_window = combined_window if combined else result_window
    if i_mode == "slider":
        cv2.createTrackbar("I x100", slider_window, 50, 100, noop)

    frame_idx = 0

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

        slider_i = cv2.getTrackbarPos("I x100", slider_window) / 100.0 if i_mode == "slider" else 0.0
        original, restored, h_bgr, s_bgr, i_bgr, stats = make_hsi_display_images(bgr, i_mode, slider_i)

        if show_stats and frame_idx % 30 == 0:
            print(
                f"I mean={stats['i_mean']:.4f}, I min={stats['i_min']:.4f}, I max={stats['i_max']:.4f}, "
                f"selected={stats['selected']:.4f}, clipped pixels={stats['clip_pixel_ratio']:.2f}%"
            )

        if combined:
            cv2.imshow(combined_window, make_combined_display(
                original,
                restored,
                h_bgr if show_maps else None,
                s_bgr if show_maps else None,
                i_bgr if show_maps else None,
            ))
        else:
            cv2.imshow("Lab02 Original", original)
            cv2.imshow(result_window, restored)
            if show_maps:
                cv2.imshow("Lab02 H map", h_bgr)
                cv2.imshow("Lab02 S map", s_bgr)
                cv2.imshow("Lab02 I map", i_bgr)

        frame_idx += 1

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break

    cap.release()
    cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=None, help="input image path; if omitted, webcam is used")
    parser.add_argument(
        "--compare-images",
        nargs=2,
        metavar=("DARK_IMAGE", "BRIGHT_IMAGE"),
        help="show two images together with H-S maps and restored results",
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument(
        "--i-mode",
        choices=["slider", "frame-mean", "original"],
        default="slider",
        help="I control mode: slider uses an OpenCV trackbar, frame-mean uses each frame's mean I, original keeps original I",
    )
    parser.add_argument("--show-maps", action="store_true", help="also show H, S, I feature maps")
    parser.add_argument("--combined", action="store_true", help="show all outputs in one combined window")
    parser.add_argument("--show-stats", action="store_true", help="print I statistics and clipping ratio")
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
    if args.compare_images:
        run_compare_images(
            args.compare_images,
            args.display_width,
            args.display_height,
            args.process_width,
        )
    elif args.image:
        run_image(
            args.image,
            args.i_mode,
            args.show_maps,
            args.combined,
            args.display_width,
            args.display_height,
            args.process_width,
            args.show_stats,
        )
    elif all(Path(path).exists() for path in DEFAULT_COMPARE_IMAGES):
        run_compare_images(
            DEFAULT_COMPARE_IMAGES,
            args.display_width,
            args.display_height,
            args.process_width,
        )
    else:
        run(
            args.camera,
            args.width,
            args.height,
            args.i_mode,
            args.show_maps,
            args.combined,
            args.display_width,
            args.display_height,
            args.process_width,
            args.show_stats,
        )
