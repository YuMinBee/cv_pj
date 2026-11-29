# -*- coding: utf-8 -*-
"""
Lab 01. RGB image input and display
-----------------------------------
OpenCV는 영상을 BGR 순서로 읽는다. 이 실습은 BGR/RGB 채널 순서 차이를
직접 확인하고, RGB 각 채널을 화면에 표시한다.

Run:
    python lab01_rgb_display.py
    python lab01_rgb_display.py --image path/to/image.jpg
    python lab01_rgb_display.py --color-blocks --feature-space
    python lab01_rgb_display.py --davis-sequence color-run --bgr-check
    python lab01_rgb_display.py --video E:\cv_data\coin.mp4
    python lab01_rgb_display.py --davis-sequence color-run --rgb-3d
    python lab01_rgb_display.py --davis-sequence color-run --hs-map
    python lab01_rgb_display.py --davis-sequence color-run --rgb-3d --hs-map
"""

import argparse
from pathlib import Path
import zipfile

import cv2
import matplotlib.pyplot as plt
import numpy as np


OUTPUT_DIR = Path("outputs") / "lab01_rgb_display"


def load_sample_from_davis(dataset_dir=r"E:\cv_data"):
    # DAVIS zip 안에서 첫 번째 JPG 프레임을 샘플 이미지로 읽어온다.
    zip_path = Path(dataset_dir) / "DAVIS-2017-trainval-480p.zip"
    if not zip_path.exists():
        return None
    with zipfile.ZipFile(zip_path) as zf:
        names = [
            n for n in sorted(zf.namelist())
            if n.startswith("DAVIS/JPEGImages/480p/") and n.lower().endswith(".jpg")
        ]
        if not names:
            return None
        data = np.frombuffer(zf.read(names[0]), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def find_davis_zip(dataset_dir=r"E:\cv_data"):
    dataset_dir = Path(dataset_dir)
    if dataset_dir.is_file() and dataset_dir.suffix.lower() == ".zip":
        return dataset_dir
    zip_path = dataset_dir / "DAVIS-2017-trainval-480p.zip"
    if zip_path.exists():
        return zip_path
    matches = sorted(dataset_dir.glob("DAVIS*.zip"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"DAVIS zip 파일을 찾지 못했습니다: {dataset_dir}")


def list_davis_sequences(dataset_dir=r"E:\cv_data"):
    zip_path = find_davis_zip(dataset_dir)
    prefix = "DAVIS/JPEGImages/480p/"
    seqs = set()
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if name.startswith(prefix) and name.lower().endswith(".jpg"):
                seqs.add(name[len(prefix):].split("/", 1)[0])
    return sorted(seqs)


def iter_davis_sequence_frames(dataset_dir=r"E:\cv_data", sequence="color-run", max_frames=120, frame_step=2):
    zip_path = find_davis_zip(dataset_dir)
    seqs = list_davis_sequences(dataset_dir)
    if sequence not in seqs:
        raise ValueError(f"시퀀스 '{sequence}'가 없습니다. 사용 가능 예: {', '.join(seqs[:15])}")

    prefix = f"DAVIS/JPEGImages/480p/{sequence}/"
    written = 0
    with zipfile.ZipFile(zip_path) as zf:
        names = [
            name for name in sorted(zf.namelist())
            if name.startswith(prefix) and name.lower().endswith(".jpg")
        ]
        for name in names[::frame_step]:
            data = np.frombuffer(zf.read(name), dtype=np.uint8)
            bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            yield bgr, name
            written += 1
            if written >= max_frames:
                return


def load_first_video_frame(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"비디오를 열 수 없습니다: {video_path}")
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"첫 프레임을 읽지 못했습니다: {video_path}")
    return frame


def make_color_blocks_image(size=360):
    """RGB 특징 공간 군집이 잘 보이는 색 블록 예제 영상을 만든다."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    h = size // 2
    w = size // 3
    img[:h, :w] = (35, 35, 220)       # red in BGR
    img[:h, w:2 * w] = (220, 60, 35)  # blue
    img[:h, 2 * w:] = (30, 170, 220)  # yellow-ish
    img[h:, :w] = (40, 150, 40)       # green
    img[h:, w:2 * w] = (45, 90, 190)  # orange
    img[h:, 2 * w:] = (160, 160, 160) # gray

    rng = np.random.default_rng(3)
    noise = rng.normal(0, 13, img.shape).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def make_channel_panel(bgr):
    # OpenCV 이미지는 BGR 순서이므로 먼저 B, G, R 채널을 분리한다.
    b, g, r = cv2.split(bgr)
    zeros = np.zeros_like(b)

    # 각 채널만 남긴 컬러 이미지를 만들어 채널별 기여도를 눈으로 확인한다.
    red = cv2.merge([zeros, zeros, r])
    green = cv2.merge([zeros, g, zeros])
    blue = cv2.merge([b, zeros, zeros])

    # RGB 배열을 OpenCV 창에 그대로 띄우면 OpenCV가 BGR로 해석해서 색이 뒤집힌다.
    wrong_rgb_display = bgr[..., ::-1]  # RGB 배열을 cv2.imshow에 그대로 넣으면 색이 뒤집혀 보인다.
    blank = np.full_like(bgr, 245)
    top = np.hstack([bgr, wrong_rgb_display, blank])
    bottom = np.hstack([red, green, blue])
    return top, bottom


def put_text(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(out, text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out


def show_bgr_rgb_check(bgr, window_name="Lab01 BGR/RGB check"):
    h, w = bgr.shape[:2]
    scale = 480 / max(w, 1)
    bgr = cv2.resize(bgr, (480, int(h * scale)), interpolation=cv2.INTER_AREA)

    top, bottom = make_channel_panel(bgr)
    top = np.hstack([put_text(top[:, :480], "OpenCV BGR display"),
                     put_text(top[:, 480:960], "RGB array shown as BGR"),
                     put_text(top[:, 960:], "blank panel")])
    bottom = np.hstack([put_text(bottom[:, :480], "R channel"),
                        put_text(bottom[:, 480:960], "G channel"),
                        put_text(bottom[:, 960:], "B channel")])

    cv2.imshow(window_name, np.vstack([top, bottom]))
    print("Press any key in the image window to quit.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def save_rgb_feature_space(bgr, output_path=None, max_points=7000, show=True):
    """
    영상을 픽셀들의 RGB 특징 공간으로 펼쳐 시각화한다.
    각 점 하나가 픽셀 하나이고, 점 색은 원래 픽셀 색이다.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        output_path = OUTPUT_DIR / "rgb_feature_space.png"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pixels = rgb.reshape(-1, 3).astype(np.float64)
    colors = pixels / 255.0

    rng = np.random.default_rng(1)
    if len(pixels) > max_points:
        idx = rng.choice(len(pixels), size=max_points, replace=False)
        pixels = pixels[idx]
        colors = colors[idx]

    R, G, B = pixels[:, 0], pixels[:, 1], pixels[:, 2]

    fig = plt.figure(figsize=(15, 9))
    ax_img = fig.add_subplot(2, 3, 1)
    ax_img.imshow(rgb)
    ax_img.set_title("Input RGB image")
    ax_img.axis("off")

    ax3d = fig.add_subplot(2, 3, 2, projection="3d")
    ax3d.scatter(R, G, B, c=colors, s=4, alpha=0.55, linewidths=0)
    ax3d.set_xlabel("Red")
    ax3d.set_ylabel("Green")
    ax3d.set_zlabel("Blue")
    ax3d.set_xlim(0, 255)
    ax3d.set_ylim(0, 255)
    ax3d.set_zlim(0, 255)
    ax3d.set_title("RGB feature space")
    ax3d.view_init(elev=22, azim=-55)

    projections = [
        ("R-G projection", R, G, "Red", "Green"),
        ("R-B projection", R, B, "Red", "Blue"),
        ("G-B projection", G, B, "Green", "Blue"),
    ]
    for i, (title, x, y, xlabel, ylabel) in enumerate(projections, start=4):
        ax = fig.add_subplot(2, 3, i)
        ax.scatter(x, y, c=colors, s=5, alpha=0.45, linewidths=0)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, 255)
        ax.set_ylim(0, 255)
        ax.grid(True, color="0.88", linewidth=0.6)

    fig.suptitle("RGB image as points in color feature space", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=150)
    print(f"Saved RGB feature-space plot: {output_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def draw_feature_projection(canvas, pixels, colors, x_idx, y_idx, xlabel, ylabel):
    """OpenCV로 빠르게 2D RGB 특징 공간 투영을 그린다."""
    h, w = canvas.shape[:2]
    canvas[:] = 245
    margin_l, margin_r, margin_t, margin_b = 42, 12, 16, 34
    x0, y0 = margin_l, margin_t
    x1, y1 = w - margin_r, h - margin_b
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (200, 200, 200), 1)

    xs = x0 + (pixels[:, x_idx] / 255.0 * (x1 - x0)).astype(np.int32)
    ys = y1 - (pixels[:, y_idx] / 255.0 * (y1 - y0)).astype(np.int32)
    for x, y, color in zip(xs, ys, colors):
        cv2.circle(canvas, (int(x), int(y)), 1, tuple(int(c) for c in color), -1)

    cv2.putText(canvas, xlabel, (w // 2 - 26, h - 8), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (40, 40, 40), 1, cv2.LINE_AA)


def draw_rgb_3d_space(canvas, pixels, colors):
    """OpenCV로 빠르게 RGB 3D 공간을 등각 투영처럼 그린다."""
    h, w = canvas.shape[:2]
    canvas[:] = 245
    origin = np.array([w * 0.28, h * 0.86], dtype=np.float64)
    scale = min(w, h) * 0.50 / 255.0

    # 화면 좌표 기준의 RGB 축 벡터. R/G는 바닥면, B는 위쪽 축처럼 보이게 배치한다.
    r_axis = np.array([0.88, -0.28]) * scale
    g_axis = np.array([-0.70, -0.38]) * scale
    b_axis = np.array([0.00, -0.95]) * scale
    axes = [
        ("Red", r_axis, (0, 0, 180)),
        ("Green", g_axis, (0, 130, 0)),
        ("Blue", b_axis, (180, 0, 0)),
    ]

    for name, axis, color in axes:
        end = origin + axis * 255
        cv2.arrowedLine(canvas, tuple(origin.astype(int)), tuple(end.astype(int)),
                        color, 1, cv2.LINE_AA, tipLength=0.06)
        label_pos = end + np.sign(axis) * 10
        cv2.putText(canvas, name, tuple(label_pos.astype(int)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, color, 1, cv2.LINE_AA)

    projected = origin + pixels[:, [0]] * r_axis + pixels[:, [1]] * g_axis + pixels[:, [2]] * b_axis
    depth = pixels[:, 0] + pixels[:, 1] + pixels[:, 2]
    order = np.argsort(depth)
    projected = projected[order]
    colors = colors[order]

    valid = (
        (projected[:, 0] >= 0) & (projected[:, 0] < w) &
        (projected[:, 1] >= 0) & (projected[:, 1] < h)
    )
    for (x, y), color in zip(projected[valid], colors[valid]):
        cv2.circle(canvas, (int(x), int(y)), 1, tuple(int(c) for c in color), -1)

    cv2.putText(canvas, "RGB 3D space", (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, (40, 40, 40), 1, cv2.LINE_AA)


def draw_hs_feature_map(canvas, rgb_pixels, colors):
    """Hue-Saturation 공간을 원형 색상환 좌표로 그린다."""
    h, w = canvas.shape[:2]
    canvas[:] = 245
    center = np.array([w // 2, int(h * 0.54)], dtype=np.float64)
    radius = int(min(w, h) * 0.37)

    for ratio in (0.25, 0.5, 0.75, 1.0):
        cv2.circle(canvas, tuple(center.astype(int)), int(radius * ratio), (205, 205, 205), 1, cv2.LINE_AA)
    cv2.line(canvas, (int(center[0] - radius), int(center[1])),
             (int(center[0] + radius), int(center[1])), (215, 215, 215), 1, cv2.LINE_AA)
    cv2.line(canvas, (int(center[0]), int(center[1] - radius)),
             (int(center[0]), int(center[1] + radius)), (215, 215, 215), 1, cv2.LINE_AA)

    hue_labels = [
        (0, "R", (0, 0, 180)),
        (60, "Y", (0, 160, 180)),
        (120, "G", (0, 140, 0)),
        (180, "C", (160, 140, 0)),
        (240, "B", (180, 0, 0)),
        (300, "M", (160, 0, 160)),
    ]
    for deg, label_text, color in hue_labels:
        theta = np.deg2rad(deg)
        end = center + np.array([np.cos(theta), -np.sin(theta)]) * radius
        label_pos = center + np.array([np.cos(theta), -np.sin(theta)]) * (radius + 15)
        cv2.line(canvas, tuple(center.astype(int)), tuple(end.astype(int)), (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(canvas, label_text, tuple(label_pos.astype(int)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, color, 1, cv2.LINE_AA)

    rgb_u8 = rgb_pixels.reshape(-1, 1, 3).astype(np.uint8)
    hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV).reshape(-1, 3)
    hue = hsv[:, 0].astype(np.float64) * 2.0  # OpenCV H: 0~179 -> degree-like 0~358
    sat = hsv[:, 1].astype(np.float64) / 255.0

    theta = np.deg2rad(hue)
    xs = center[0] + sat * radius * np.cos(theta)
    ys = center[1] - sat * radius * np.sin(theta)
    for x, y, color in zip(xs, ys, colors):
        cv2.circle(canvas, (int(x), int(y)), 1, tuple(int(c) for c in color), -1)

    cv2.putText(canvas, "center: S=0, outer: S=1", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.putText(canvas, "H-S circular map", (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, (40, 40, 40), 1, cv2.LINE_AA)


def make_rgb_feature_video_frame(
    bgr,
    frame_index,
    max_points=3500,
    include_3d=False,
    include_hs=False,
):
    """영상 프레임 하나를 원본 + RGB 특징 공간 투영 패널로 만든다."""
    bgr = resize_keep_aspect(bgr, width=320)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pixels = rgb.reshape(-1, 3)
    colors_bgr = pixels[:, ::-1]

    rng = np.random.default_rng(frame_index)
    if len(pixels) > max_points:
        idx = rng.choice(len(pixels), size=max_points, replace=False)
        pixels = pixels[idx]
        colors_bgr = colors_bgr[idx]

    panel_h = bgr.shape[0]
    proj_3d = np.empty((panel_h, 320, 3), dtype=np.uint8)
    proj_hs = np.empty((panel_h, 320, 3), dtype=np.uint8)
    proj_rg = np.empty((panel_h, 320, 3), dtype=np.uint8)
    proj_rb = np.empty((panel_h, 320, 3), dtype=np.uint8)
    proj_gb = np.empty((panel_h, 320, 3), dtype=np.uint8)
    draw_rgb_3d_space(proj_3d, pixels.astype(np.float64), colors_bgr)
    draw_hs_feature_map(proj_hs, pixels, colors_bgr)
    draw_feature_projection(proj_rg, pixels, colors_bgr, 0, 1, "Red", "Green")
    draw_feature_projection(proj_rb, pixels, colors_bgr, 0, 2, "Red", "Blue")
    draw_feature_projection(proj_gb, pixels, colors_bgr, 1, 2, "Green", "Blue")

    if include_hs and include_3d:
        panels = [
            put_text(bgr, f"RGB frame {frame_index:03d}"),
            put_text(proj_3d, "RGB 3D feature space"),
            put_text(proj_hs, "H-S feature map"),
            put_text(proj_rg, "R-G projection"),
        ]
    elif include_hs:
        panels = [
            put_text(bgr, f"RGB frame {frame_index:03d}"),
            put_text(proj_hs, "H-S feature map"),
            put_text(proj_rg, "R-G projection"),
            put_text(proj_rb, "R-B projection"),
        ]
    elif include_3d:
        panels = [
            put_text(bgr, f"RGB frame {frame_index:03d}"),
            put_text(proj_3d, "RGB 3D feature space"),
            put_text(proj_rg, "R-G projection"),
            put_text(proj_rb, "R-B projection"),
        ]
    else:
        panels = [
            put_text(bgr, f"RGB frame {frame_index:03d}"),
            put_text(proj_rg, "R-G feature map"),
            put_text(proj_rb, "R-B feature map"),
            put_text(proj_gb, "G-B feature map"),
        ]
    return np.hstack(panels)


def resize_keep_aspect(img, width=320):
    h, w = img.shape[:2]
    scale = width / max(w, 1)
    return cv2.resize(img, (width, int(h * scale)), interpolation=cv2.INTER_AREA)


def write_rgb_feature_video(
    video_path,
    output_path=None,
    max_frames=120,
    frame_step=3,
    fps=10,
    include_3d=False,
    include_hs=False,
):
    """입력 영상이 바뀔 때 RGB 특징 공간 투영이 변하는 모니터링 영상을 저장한다."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        if include_3d and include_hs:
            suffix = "rgb_3d_hs_feature_space_video"
        elif include_hs:
            suffix = "hs_feature_space_video"
        elif include_3d:
            suffix = "rgb_3d_feature_space_video"
        else:
            suffix = "rgb_feature_space_video"
        output_path = OUTPUT_DIR / f"{suffix}.mp4"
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

        panel = make_rgb_feature_video_frame(
            frame,
            frame_index,
            include_3d=include_3d,
            include_hs=include_hs,
        )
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
    print(f"Saved RGB feature-space video: {output_path}")
    print(f"Frames written: {written}")


def write_davis_rgb_feature_video(
    dataset_dir=r"E:\cv_data",
    sequence="color-run",
    output_path=None,
    max_frames=120,
    frame_step=2,
    fps=10,
    include_3d=False,
    include_hs=False,
):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        if include_3d and include_hs:
            suffix = "rgb_3d_hs_feature_space_video"
        elif include_hs:
            suffix = "hs_feature_space_video"
        elif include_3d:
            suffix = "rgb_3d_feature_space_video"
        else:
            suffix = "rgb_feature_space_video"
        output_path = OUTPUT_DIR / f"davis_{sequence}_{suffix}.mp4"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    writer = None
    written = 0
    for written, (frame, source) in enumerate(
        iter_davis_sequence_frames(dataset_dir, sequence, max_frames, frame_step),
        start=1,
    ):
        panel = make_rgb_feature_video_frame(
            frame,
            written,
            include_3d=include_3d,
            include_hs=include_hs,
        )
        cv2.putText(panel, f"DAVIS: {sequence}", (10, panel.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)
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
        print(f"[{written:03d}] {source}")

    if writer is not None:
        writer.release()
    if written == 0:
        raise FileNotFoundError(f"DAVIS 시퀀스 프레임을 읽지 못했습니다: {sequence}")
    print(f"Saved DAVIS RGB feature-space video: {output_path}")
    print(f"Frames written: {written}")


def run(image_path=None, dataset=r"E:\cv_data", color_blocks=False, feature_space=False, no_cv_window=False):
    # 입력 우선순위: 합성 색 블록 -> 사용자가 지정한 이미지 -> DAVIS 샘플 -> 기본 RGB 사각형.
    if color_blocks:
        bgr = make_color_blocks_image()
    elif image_path:
        bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    else:
        bgr = load_sample_from_davis(dataset)

    if bgr is None:
        bgr = np.zeros((240, 360, 3), dtype=np.uint8)
        cv2.rectangle(bgr, (20, 40), (130, 200), (0, 0, 255), -1)
        cv2.rectangle(bgr, (125, 40), (235, 200), (0, 255, 0), -1)
        cv2.rectangle(bgr, (230, 40), (340, 200), (255, 0, 0), -1)

    if feature_space:
        # 픽셀을 RGB 특징 공간의 점으로 펼쳐 색 분포를 확인한다.
        save_rgb_feature_space(bgr, show=True)

    if no_cv_window:
        return

    # BGR/RGB 표시 차이와 R/G/B 채널 분리를 한 화면에서 확인한다.
    show_bgr_rgb_check(bgr, "Lab01 RGB display")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=None, help="input image path")
    parser.add_argument("--video", default=None, help="input video path")
    parser.add_argument("--davis-sequence", default=None, help="DAVIS sequence name, for example color-run")
    parser.add_argument("--list-davis", action="store_true", help="list DAVIS sequences and exit")
    parser.add_argument("--output", default=None, help="output video/image path")
    parser.add_argument("--dataset", default=r"E:\cv_data", help="DAVIS dataset folder")
    parser.add_argument("--color-blocks", action="store_true", help="use synthetic color-block image")
    parser.add_argument("--feature-space", action="store_true", help="save/show RGB feature-space scatter plot")
    parser.add_argument("--rgb-3d", action="store_true", help="include RGB 3D feature space in video output")
    parser.add_argument("--hs-map", action="store_true", help="include Hue-Saturation feature map in video output")
    parser.add_argument("--bgr-check", action="store_true", help="show BGR/RGB channel-order check using the input frame")
    parser.add_argument("--no-cv-window", action="store_true", help="skip cv2.imshow window")
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--frame-step", type=int, default=3)
    parser.add_argument("--fps", type=int, default=10)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    # 실행 옵션에 따라 DAVIS 목록, DAVIS 영상, 일반 영상, 정지 이미지 데모 중 하나를 실행한다.
    if args.list_davis:
        print("\n".join(list_davis_sequences(args.dataset)))
    elif args.bgr_check and args.davis_sequence:
        frame, source = next(iter_davis_sequence_frames(args.dataset, args.davis_sequence, 1, args.frame_step))
        print(f"BGR/RGB check frame: {source}")
        show_bgr_rgb_check(frame, f"Lab01 BGR/RGB check - DAVIS {args.davis_sequence}")
    elif args.bgr_check and args.video:
        frame = load_first_video_frame(args.video)
        print(f"BGR/RGB check frame: {args.video}")
        show_bgr_rgb_check(frame, "Lab01 BGR/RGB check - video")
    elif args.bgr_check:
        run(args.image, args.dataset, args.color_blocks, args.feature_space, args.no_cv_window)
    elif args.davis_sequence:
        write_davis_rgb_feature_video(
            dataset_dir=args.dataset,
            sequence=args.davis_sequence,
            output_path=args.output,
            max_frames=args.max_frames,
            frame_step=args.frame_step,
            fps=args.fps,
            include_3d=args.rgb_3d,
            include_hs=args.hs_map,
        )
    elif args.video:
        write_rgb_feature_video(
            args.video,
            output_path=args.output,
            max_frames=args.max_frames,
            frame_step=args.frame_step,
            fps=args.fps,
            include_3d=args.rgb_3d,
            include_hs=args.hs_map,
        )
    else:
        run(args.image, args.dataset, args.color_blocks, args.feature_space, args.no_cv_window)
