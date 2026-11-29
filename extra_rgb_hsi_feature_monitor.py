# -*- coding: utf-8 -*-
"""
RGB -> HSI 변환 교육용 데모
=============================

목적
----
1) RGB 영상을 H(색상), S(채도), I(명도) 세 장의 "특징 맵"으로 변환해서 보여준다.
2) 각 채널의 히스토그램을 그려서, 영상이 바뀌면 (밝기 변화 / 색 변화) 이 히스토그램이
   어떻게 달라지는지 비교한다.
3) "왜 RGB 대신 HSI를 쓰는가?"에 대한 가장 좋은 예시인,
   같은 영상을 밝게/어둡게만 바꿨을 때 I 히스토그램은 크게 움직이지만
   H, S 히스토그램은 거의 그대로인 것을 직접 확인한다.
   -> 즉, HSI는 "색 정보(H, S)"와 "밝기 정보(I)"가 서로 분리되어 있다는 것을 보여줌.
4) 반대 방향의 실험: I(명도)는 0.5로 완전히 고정해두고, H(색상)·S(채도)만 바꿔보면
   어떻게 되는지를 'HS 색상환(color wheel)'으로 보여준다. 이때는 HSI -> RGB
   역변환이 필요하므로 hsi_to_rgb() 함수를 별도로 구현했다.

핵심 공식 (학생들에게 설명할 부분)
------------------------------------
R, G, B를 0~1 사이로 정규화했다고 할 때,

    I = (R + G + B) / 3

    S = 1 - 3 * min(R, G, B) / (R + G + B)      (R+G+B = 0이면 S = 0)

    theta = arccos( ((R-G) + (R-B)) / (2 * sqrt((R-G)^2 + (R-B)(G-B)) + eps) )
    H = theta              (B <= G 인 경우)
    H = 360 - theta        (B >  G 인 경우)

실행 방법
---------
$ python extra_rgb_hsi_feature_monitor.py
$ python extra_rgb_hsi_feature_monitor.py --davis-video
"""

import argparse
from pathlib import Path
import zipfile

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from skimage import data
from skimage.transform import resize


OUTPUT_DIR = Path("outputs") / "lab03_hsi"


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
# 1. RGB -> HSI 변환 함수 (정의 그대로 numpy로 구현)
# ----------------------------------------------------------------------
def rgb_to_hsi(img):
    """
    img : (H, W, 3), 0~1 범위의 RGB 영상 (float)
    반환 : H, S, I  (각각 (H, W) 크기의 2차원 배열)
           H는 0~360(도), S와 I는 0~1 범위
    """
    eps = 1e-8  # 0으로 나누는 것을 막기 위한 아주 작은 값
    R, G, B = img[..., 0], img[..., 1], img[..., 2]

    # ---- 명도 Intensity ----
    I = (R + G + B) / 3.0

    # ---- 채도 Saturation ----
    min_rgb = np.minimum(np.minimum(R, G), B)
    S = 1.0 - (3.0 * min_rgb) / (R + G + B + eps)
    S = np.clip(S, 0, 1)

    # ---- 색상 Hue ----
    numerator = 0.5 * ((R - G) + (R - B))
    denominator = np.sqrt((R - G) ** 2 + (R - B) * (G - B)) + eps
    theta = np.arccos(np.clip(numerator / denominator, -1.0, 1.0))  # 라디안, 0~pi
    theta_deg = np.rad2deg(theta)

    H = np.where(B <= G, theta_deg, 360.0 - theta_deg)
    H = np.where((R == G) & (G == B), 0.0, H)  # 무채색(회색)은 색상이 정의되지 않으므로 0 처리

    return H, S, I


# ----------------------------------------------------------------------
# 2. 영상 준비: 같은 사진을 밝게 / 어둡게 만든 버전도 함께 비교
# ----------------------------------------------------------------------
def load_base_image(size=200):
    img = data.astronaut()  # 색이 다양한 인물 사진 (skimage 내장 샘플)
    img = resize(img, (size, size), anti_aliasing=True)  # 0~1 범위로 반환
    return img


def circular_mean_deg(H_deg, mask=None):
    """Hue(색상)는 0~360도가 원형으로 연결된 '각도'이기 때문에,
    일반적인 산술 평균을 그대로 쓰면 안 된다 (예: 350도와 10도의 평균은 0도여야
    하는데, 산술평균으로는 180도가 되어버린다). 그래서 sin/cos을 이용한
    '원형 평균(circular mean)'을 사용한다."""
    if mask is not None:
        H_deg = H_deg[mask]
    rad = np.deg2rad(H_deg)
    s, c = np.sin(rad).sum(), np.cos(rad).sum()
    return np.rad2deg(np.arctan2(s, c)) % 360


def adjust_brightness(img, factor):
    """img를 factor만큼 곱해서 밝기만 바꾼다 (색상 비율 R:G:B는 그대로 유지)."""
    return np.clip(img * factor, 0, 1)


def hsi_to_rgb(H, S, I):
    """
    rgb_to_hsi()의 역변환 (HSI -> RGB). 아래 'I 고정, H·S만 변화' 색상환을
    그릴 때 사용한다. (Gonzalez & Woods 교재의 표준 공식)

    H : 0~360(도), S, I : 0~1 범위. 모두 같은 shape의 numpy 배열.
    반환 : (..., 3) 모양의 RGB 배열 (0~1 범위)
    """
    H = np.asarray(H, dtype=np.float64) % 360.0
    S = np.asarray(S, dtype=np.float64)
    I = np.asarray(I, dtype=np.float64)
    R = np.zeros_like(H)
    G = np.zeros_like(H)
    B = np.zeros_like(H)

    deg60 = np.deg2rad(60.0)

    # ---- 0 <= H < 120 : Red~Green 구간 ----
    m = (H >= 0) & (H < 120)
    h = np.deg2rad(H[m])
    B[m] = I[m] * (1 - S[m])
    R[m] = I[m] * (1 + (S[m] * np.cos(h)) / np.cos(deg60 - h))
    G[m] = 3 * I[m] - (R[m] + B[m])

    # ---- 120 <= H < 240 : Green~Blue 구간 ----
    m = (H >= 120) & (H < 240)
    h = np.deg2rad(H[m] - 120.0)
    R[m] = I[m] * (1 - S[m])
    G[m] = I[m] * (1 + (S[m] * np.cos(h)) / np.cos(deg60 - h))
    B[m] = 3 * I[m] - (R[m] + G[m])

    # ---- 240 <= H < 360 : Blue~Red 구간 ----
    m = (H >= 240) & (H < 360)
    h = np.deg2rad(H[m] - 240.0)
    G[m] = I[m] * (1 - S[m])
    B[m] = I[m] * (1 + (S[m] * np.cos(h)) / np.cos(deg60 - h))
    R[m] = 3 * I[m] - (G[m] + B[m])

    rgb = np.stack([R, G, B], axis=-1)
    return np.clip(rgb, 0, 1)


def make_hs_wheel(size=320, I_fixed=0.5):
    """I(명도)는 I_fixed로 항상 고정하고, H(색상)=각도, S(채도)=중심에서의 거리로
    삼은 원반(disk) 영상을 만든다. -> 'I 고정, H·S만 변화'를 가장 직접적으로
    보여주는 고전적인 HSI 색상환(color wheel) 시각화.

    반환: rgb_disp(화면에 보여줄 RGB 영상), H맵, S맵, I맵, mask(원 안쪽 여부)
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    cx = cy = size / 2.0
    dx, dy = xx - cx, yy - cy
    r = np.sqrt(dx ** 2 + dy ** 2)
    max_r = size / 2.0 * 0.95

    S = np.clip(r / max_r, 0, 1)
    # 12시 방향이 H=0(빨강)이 되도록 각도 기준을 맞추고, 시계방향으로 증가시킨다.
    theta = (np.rad2deg(np.arctan2(dx, -dy))) % 360.0
    I = np.full_like(S, I_fixed)

    rgb = hsi_to_rgb(theta, S, I)
    mask = r <= max_r

    rgb_disp = rgb.copy()
    rgb_disp[~mask] = 0.93  # 원 바깥은 밝은 회색 배경으로 표시 (원 안쪽만 의미 있는 영역)

    return rgb_disp, theta, S, I, mask


# ----------------------------------------------------------------------
# DAVIS 영상 프레임으로 "특징 맵 변화" 모니터링 영상 만들기
# ----------------------------------------------------------------------
def find_davis_zip(dataset_dir):
    """E:\cv_data 같은 폴더에서 DAVIS zip을 찾는다."""
    dataset_dir = Path(dataset_dir)
    if dataset_dir.is_file() and dataset_dir.suffix.lower() == ".zip":
        return dataset_dir

    matches = sorted(dataset_dir.glob("DAVIS*.zip"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"DAVIS zip 파일을 찾지 못했습니다: {dataset_dir}")


def list_davis_sequences(zip_path):
    """DAVIS/JPEGImages/480p 아래의 시퀀스 이름 목록을 반환한다."""
    prefix = "DAVIS/JPEGImages/480p/"
    seqs = set()
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if not name.startswith(prefix) or not name.lower().endswith(".jpg"):
                continue
            rest = name[len(prefix):]
            seq = rest.split("/", 1)[0]
            if seq:
                seqs.add(seq)
    return sorted(seqs)


def iter_davis_frames(dataset_dir, sequence=None, max_frames=80, frame_step=1):
    """
    DAVIS 컬러 프레임을 zip에서 바로 읽어온다.
    Annotations가 아니라 JPEGImages/480p의 실제 RGB 프레임만 사용한다.
    """
    zip_path = find_davis_zip(dataset_dir)
    seqs = list_davis_sequences(zip_path)
    if not seqs:
        raise FileNotFoundError(f"DAVIS JPEGImages 프레임을 찾지 못했습니다: {zip_path}")

    if sequence is None:
        sequence = seqs[0]
    if sequence not in seqs:
        raise ValueError(f"시퀀스 '{sequence}'가 없습니다. 사용 가능: {', '.join(seqs[:20])}")

    prefix = f"DAVIS/JPEGImages/480p/{sequence}/"
    yielded = 0
    with zipfile.ZipFile(zip_path) as zf:
        entries = [
            name for name in sorted(zf.namelist())
            if name.startswith(prefix) and name.lower().endswith(".jpg")
        ]
        for name in entries[::frame_step]:
            data = np.frombuffer(zf.read(name), dtype=np.uint8)
            bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            yield bgr, name, sequence
            yielded += 1
            if yielded >= max_frames:
                return


def resize_keep_aspect_bgr(img, width=240):
    h, w = img.shape[:2]
    if w == width:
        return img
    scale = width / w
    return cv2.resize(img, (width, int(h * scale)), interpolation=cv2.INTER_AREA)


def hsi_maps_as_bgr(rgb_float):
    """H/S/I 특징맵을 화면에 붙일 수 있는 BGR 이미지로 변환한다."""
    H, S, I = rgb_to_hsi(rgb_float)

    hue_u8 = np.uint8(np.clip(H / 2.0, 0, 179))
    hsv_vis = np.dstack([
        hue_u8,
        np.full_like(hue_u8, 255, dtype=np.uint8),
        np.full_like(hue_u8, 255, dtype=np.uint8),
    ])
    h_bgr = cv2.cvtColor(hsv_vis, cv2.COLOR_HSV2BGR)

    s_u8 = np.uint8(np.clip(S * 255, 0, 255))
    i_u8 = np.uint8(np.clip(I * 255, 0, 255))
    s_bgr = cv2.cvtColor(s_u8, cv2.COLOR_GRAY2BGR)
    i_bgr = cv2.cvtColor(i_u8, cv2.COLOR_GRAY2BGR)
    return H, S, I, h_bgr, s_bgr, i_bgr


def put_label(img, label):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(out, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out


def draw_rgb_history(history, width, height):
    """프레임별 RGB 평균 변화 그래프를 OpenCV 그림으로 만든다."""
    graph = np.full((height, width, 3), 245, dtype=np.uint8)
    cv2.rectangle(graph, (40, 12), (width - 12, height - 28), (210, 210, 210), 1)
    cv2.putText(graph, "RGB mean over time", (12, height - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 40, 40), 1, cv2.LINE_AA)

    if len(history) < 2:
        return graph

    arr = np.asarray(history, dtype=np.float64)
    left, top, right, bottom = 40, 12, width - 12, height - 28
    x_vals = np.linspace(left, right, len(arr)).astype(int)
    colors = [(0, 0, 255), (0, 170, 0), (255, 0, 0)]  # BGR for R,G,B curves
    labels = ["R", "G", "B"]
    for ch, color, label in zip(range(3), colors, labels):
        y_vals = bottom - (arr[:, ch] * (bottom - top)).astype(int)
        pts = np.column_stack([x_vals, y_vals]).astype(np.int32)
        cv2.polylines(graph, [pts], False, color, 2, cv2.LINE_AA)
        cv2.putText(graph, label, (10, 28 + ch * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return graph


def make_davis_monitor_frame(bgr, frame_index, history, panel_width=240):
    """원본/H/S/I 맵과 RGB 평균 변화 그래프를 한 프레임으로 구성한다."""
    bgr_small = resize_keep_aspect_bgr(bgr, width=panel_width)
    rgb_float = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    H, S, I, h_bgr, s_bgr, i_bgr = hsi_maps_as_bgr(rgb_float)

    rgb_mean = rgb_float.reshape(-1, 3).mean(axis=0)
    history.append(rgb_mean)

    panels = [
        put_label(bgr_small, f"RGB frame {frame_index:03d}"),
        put_label(h_bgr, "H map"),
        put_label(s_bgr, "S map"),
        put_label(i_bgr, "I map"),
    ]
    top = np.hstack(panels)
    graph = draw_rgb_history(history, top.shape[1], 120)
    return np.vstack([top, graph])


def write_davis_hsi_video(
    dataset_dir=r"E:\cv_data",
    sequence=None,
    output_path=None,
    max_frames=80,
    frame_step=1,
    fps=10,
):
    """DAVIS 프레임이 바뀔 때 H/S/I 특징맵과 RGB 평균 그래프가 변하는 영상을 저장한다."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        output_path = OUTPUT_DIR / "davis_hsi_feature_monitor.mp4"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    writer_size = None
    history = []
    count = 0
    used_sequence = None

    for count, (bgr, source, used_sequence) in enumerate(
        iter_davis_frames(dataset_dir, sequence=sequence,
                          max_frames=max_frames, frame_step=frame_step),
        start=1,
    ):
        frame = make_davis_monitor_frame(bgr, count, history)
        if writer is None:
            writer_size = (frame.shape[1], frame.shape[0])
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_path), fourcc, fps, writer_size)
            if not writer.isOpened():
                raise RuntimeError(f"비디오 파일을 열 수 없습니다: {output_path}")
            print(f"DAVIS sequence: {used_sequence}")
        elif (frame.shape[1], frame.shape[0]) != writer_size:
            frame = cv2.resize(frame, writer_size, interpolation=cv2.INTER_AREA)

        writer.write(frame)
        print(f"[{count:03d}] {source}")

    if writer is not None:
        writer.release()

    if count == 0:
        raise FileNotFoundError("DAVIS 프레임을 하나도 읽지 못했습니다.")

    print(f"영상 저장: {output_path}")
    print(f"프레임 수: {count}, fps: {fps}, frame_step: {frame_step}")


# ----------------------------------------------------------------------
# 3. 한 가지 영상에 대해 "원본 + H/S/I 맵 + 히스토그램"을 그리는 함수
# ----------------------------------------------------------------------
def plot_one_case(fig, gs_row, img, title):
    H, S, I = rgb_to_hsi(img)

    # (1) 원본 영상
    ax = fig.add_subplot(gs_row[0])
    ax.imshow(img)
    ax.set_title(f"{title}\n원본 RGB 영상")
    ax.axis("off")

    # (2) H, S, I 맵 이미지
    maps = [("H (색상)", H, "hsv", 0, 360), ("S (채도)", S, "gray", 0, 1), ("I (명도)", I, "gray", 0, 1)]
    for k, (name, m, cmap, vmin, vmax) in enumerate(maps):
        ax = fig.add_subplot(gs_row[1 + k])
        im = ax.imshow(m, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(f"{name} 특징 맵")
        ax.axis("off")

    # (3) H, S, I 히스토그램 (3개를 한 그래프에)
    # 채도(S)가 너무 낮은(거의 무채색인) 픽셀은 색상(H) 값이 불안정하므로
    # H 히스토그램에서는 제외한다 (HSI를 가르칠 때 꼭 짚어줄 포인트!).
    color_mask = S > 0.15
    h_mean = circular_mean_deg(H, color_mask)

    ax = fig.add_subplot(gs_row[4])
    ax.hist(H[color_mask].ravel(), bins=50, range=(0, 360), color="tab:purple", alpha=0.7)
    ax.set_xlabel("값 (도)")
    ax.set_ylabel("픽셀 수")
    ax.set_title(f"H 히스토그램 (채도 0.15 이상만)\n원형평균: {h_mean:.1f}도")

    ax = fig.add_subplot(gs_row[5])
    ax.hist(S.ravel(), bins=50, range=(0, 1), color="tab:green", alpha=0.6, label=f"S (평균 {S.mean():.2f})")
    ax.hist(I.ravel(), bins=50, range=(0, 1), color="tab:orange", alpha=0.6, label=f"I (평균 {I.mean():.2f})")
    ax.set_xlabel("값")
    ax.set_ylabel("픽셀 수")
    ax.set_title("S, I 히스토그램")
    ax.legend(loc="upper right", fontsize=8)


def parse_args():
    parser = argparse.ArgumentParser(description="RGB -> HSI 특징맵 교육용 데모")
    parser.add_argument(
        "--davis-video",
        action="store_true",
        help="DAVIS 데이터셋 프레임으로 H/S/I 특징맵 변화 영상을 저장",
    )
    parser.add_argument(
        "--dataset",
        default=r"E:\cv_data",
        help="DAVIS zip이 들어 있는 폴더 또는 DAVIS zip 파일 경로",
    )
    parser.add_argument(
        "--sequence",
        default=None,
        help="DAVIS 시퀀스 이름. 생략하면 첫 번째 시퀀스를 사용",
    )
    parser.add_argument(
        "--output",
        default=str(OUTPUT_DIR / "davis_hsi_feature_monitor.mp4"),
        help="--davis-video 결과 MP4 저장 경로",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=80,
        help="--davis-video에서 처리할 최대 프레임 수",
    )
    parser.add_argument(
        "--frame-step",
        type=int,
        default=1,
        help="--davis-video에서 몇 프레임마다 하나씩 사용할지",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=10,
        help="--davis-video 결과 영상의 초당 프레임 수",
    )
    return parser.parse_args()


def main_static_demo():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    base_img = load_base_image()
    dark_img = adjust_brightness(base_img, 0.55)   # 어둡게
    bright_img = adjust_brightness(base_img, 1.3)  # 밝게

    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 6)

    plot_one_case(fig, [gs[0, 0], gs[0, 1], gs[0, 2], gs[0, 3], gs[0, 4], gs[0, 5]],
                  dark_img, "Case 1: 어둡게 만든 영상 (x0.55)")
    plot_one_case(fig, [gs[1, 0], gs[1, 1], gs[1, 2], gs[1, 3], gs[1, 4], gs[1, 5]],
                  base_img, "Case 2: 원본 영상")
    plot_one_case(fig, [gs[2, 0], gs[2, 1], gs[2, 2], gs[2, 3], gs[2, 4], gs[2, 5]],
                  bright_img, "Case 3: 밝게 만든 영상 (x1.3)")

    fig.suptitle(
        "RGB -> HSI: 밝기만 다른 같은 영상에서 I 히스토그램은 이동하지만 H, S는 거의 그대로다",
        fontsize=15,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUTPUT_DIR / "rgb_to_hsi_brightness_demo.png", dpi=150)

    # 평균값 비교로 핵심 관찰을 수치로도 확인
    # (H는 원형평균, 그리고 채도가 낮은 무채색 픽셀은 제외하고 계산)
    print(f"{'영상':10s} | {'H 원형평균(도)':>14s} | {'S 평균':>8s} | {'I 평균':>8s}")
    for name, im in [("어두운 영상", dark_img), ("원본 영상", base_img), ("밝은 영상", bright_img)]:
        H, S, I = rgb_to_hsi(im)
        mask = S > 0.15
        print(f"{name:10s} | {circular_mean_deg(H, mask):14.1f} | {S[mask].mean():8.3f} | {I.mean():8.3f}")

    print("\n핵심 관찰: I(명도) 평균은 밝기 조절에 따라 크게 달라지지만,")
    print("           H(색상)와 S(채도) 평균은 거의 변하지 않는다.")
    print("           -> 밝기 변화에 영향을 적게 받는 처리(예: 색 기반 객체 검출)를 할 때")
    print("              RGB보다 HSI(또는 HSV)가 유리한 이유가 바로 이것이다.")
    print("           (단, 너무 밝게 만들면 일부 픽셀값이 1.0에서 잘려서(클리핑)")
    print("            색비율이 깨지고 H가 살짝 흔들릴 수 있다는 점도 함께 설명하면 좋다.)")

    # ------------------------------------------------------------------
    # 추가 비교: "밝기는 같지만 색만 다른" 두 영상의 H 히스토그램 비교
    # ------------------------------------------------------------------
    color_img = load_base_image()
    # R과 B 채널을 바꿔서 색감을 다르게 만든 영상 (밝기 I는 거의 유지됨)
    swapped_img = color_img[..., [2, 1, 0]]

    fig3, axes3 = plt.subplots(2, 4, figsize=(16, 8))
    for row, (im, title) in enumerate([(color_img, "Case A: 원본 색감"), (swapped_img, "Case B: R-B 채널을 바꾼 영상")]):
        H, S, I = rgb_to_hsi(im)
        mask = S > 0.15
        h_mean = circular_mean_deg(H, mask)
        axes3[row, 0].imshow(im); axes3[row, 0].set_title(f"{title}\n원본"); axes3[row, 0].axis("off")
        axes3[row, 1].imshow(H, cmap="hsv", vmin=0, vmax=360); axes3[row, 1].set_title("H 맵"); axes3[row, 1].axis("off")
        axes3[row, 2].hist(H[mask].ravel(), bins=50, range=(0, 360), color="tab:purple")
        axes3[row, 2].set_title(f"H 히스토그램 (원형평균 {h_mean:.1f}도)")
        axes3[row, 3].hist(I.ravel(), bins=50, range=(0, 1), color="tab:orange")
        axes3[row, 3].set_title(f"I 히스토그램 (평균 {I.mean():.3f})")
    fig3.suptitle("색만 다르고 밝기는 비슷한 두 영상: H 히스토그램은 크게 이동, I 히스토그램은 비슷", fontsize=13)
    fig3.tight_layout(rect=[0, 0, 1, 0.95])
    fig3.savefig(OUTPUT_DIR / "rgb_to_hsi_color_demo.png", dpi=150)

    # ------------------------------------------------------------------
    # 그림 4: I(명도)는 고정하고 H·S만 변화 -> 고전적인 HS 색상환(color wheel)
    #   - 반지름 = S(채도), 각도 = H(색상), 색은 hsi_to_rgb()로 직접 합성한 것.
    #   - I는 정말로 "모든 픽셀에서 똑같은 값"이라는 것을 I 맵과 I 히스토그램으로 확인.
    # ------------------------------------------------------------------
    fig4, axes4 = plt.subplots(1, 4, figsize=(18, 4.5))
    rgb_wheel, theta_map, s_map, i_map, mask = make_hs_wheel(size=320, I_fixed=0.5)

    axes4[0].imshow(rgb_wheel)
    axes4[0].set_title("HS 색상환\n(I = 0.5로 고정, 각도=H, 반지름=S)")
    axes4[0].axis("off")

    axes4[1].imshow(np.where(mask, theta_map, np.nan), cmap="hsv", vmin=0, vmax=360)
    axes4[1].set_title("H 맵\n(각도 그대로)")
    axes4[1].axis("off")

    axes4[2].imshow(np.where(mask, s_map, np.nan), cmap="gray", vmin=0, vmax=1)
    axes4[2].set_title("S 맵\n(중심=0 -> 바깥=1)")
    axes4[2].axis("off")

    axes4[3].imshow(np.where(mask, i_map, np.nan), cmap="gray", vmin=0, vmax=1)
    axes4[3].set_title("I 맵\n(모든 픽셀이 정확히 0.5)")
    axes4[3].axis("off")

    fig4.suptitle("I를 0.5로 고정하고 H·S만 바꾸면 -> 색은 계속 바뀌지만 I 맵은 완전히 균일하다", fontsize=13)
    fig4.tight_layout(rect=[0, 0, 1, 0.93])
    fig4.savefig(OUTPUT_DIR / "rgb_to_hsi_fixed_I_wheel.png", dpi=150)

    # 히스토그램으로도 확인 (원 안쪽 픽셀만 집계)
    fig5, axes5 = plt.subplots(1, 3, figsize=(15, 4))
    axes5[0].hist(theta_map[mask].ravel(), bins=60, range=(0, 360), color="tab:purple")
    axes5[0].set_title("H 히스토그램\n(원반 전체에 고르게 분포 -> 평평한 모양)")
    axes5[0].set_xlabel("H (도)")

    axes5[1].hist(s_map[mask].ravel(), bins=60, range=(0, 1), color="tab:green")
    axes5[1].set_title("S 히스토그램\n(바깥쪽 둘레가 넓어서 S가 클수록 픽셀 수 증가)")
    axes5[1].set_xlabel("S")

    axes5[2].hist(i_map[mask].ravel(), bins=60, range=(0.4, 0.6), color="tab:orange")
    axes5[2].set_title("I 히스토그램\n(0.5 한 곳에만 뾰족한 막대 = 완전히 고정)")
    axes5[2].set_xlabel("I")

    fig5.suptitle("I 고정 색상환의 H·S·I 히스토그램", fontsize=13)
    fig5.tight_layout(rect=[0, 0, 1, 0.92])
    fig5.savefig(OUTPUT_DIR / "rgb_to_hsi_fixed_I_histograms.png", dpi=150)

    # 검증: 색상환을 다시 rgb_to_hsi()에 넣어서 H,S,I를 잘 복원하는지 확인
    H_back, S_back, I_back = rgb_to_hsi(rgb_wheel)
    h_err = np.abs(((H_back[mask] - theta_map[mask] + 180) % 360) - 180).mean()
    s_err = np.abs(S_back[mask] - s_map[mask]).mean()
    i_err = np.abs(I_back[mask] - i_map[mask]).mean()
    print(f"\n[I 고정 색상환 검증] hsi_to_rgb() 후 다시 rgb_to_hsi()로 복원했을 때 평균 오차")
    print(f"  H 오차: {h_err:.2f}도 | S 오차: {s_err:.4f} | I 오차: {i_err:.4f}  (모두 0에 가까울수록 변환이 정확함)")

    # I_fixed 값 자체를 바꿔보면 색상환 전체가 어떻게 어두워지는지/밝아지는지도 비교
    fig6, axes6 = plt.subplots(1, 3, figsize=(14, 5))
    for ax, i_val in zip(axes6, [0.3, 0.5, 0.7]):
        rgb_w, _, _, _, _ = make_hs_wheel(size=320, I_fixed=i_val)
        ax.imshow(rgb_w)
        ax.set_title(f"I = {i_val}로 고정")
        ax.axis("off")
    fig6.suptitle("참고: 고정하는 I 값 자체를 바꾸면, 같은 H·S 패턴이 통째로 어둡거나 밝아진다", fontsize=13)
    fig6.tight_layout(rect=[0, 0, 1, 0.9])
    fig6.savefig(OUTPUT_DIR / "rgb_to_hsi_fixed_I_compare_levels.png", dpi=150)

    plt.show()


def main():
    args = parse_args()
    if args.davis_video:
        write_davis_hsi_video(
            dataset_dir=args.dataset,
            sequence=args.sequence,
            output_path=args.output,
            max_frames=args.max_frames,
            frame_step=args.frame_step,
            fps=args.fps,
        )
    else:
        main_static_demo()


if __name__ == "__main__":
    main()
