# -*- coding: utf-8 -*-
"""
Histogram Equalization (히스토그램 균등화) 교육용 데모
========================================================

목적
----
1) 어두운(저대비) 영상의 히스토그램이 한쪽(0 근처)에 몰려 있는 것을 보여준다.
2) 히스토그램 균등화 알고리즘을 한 단계씩(히스토그램 -> 누적분포 CDF -> 매핑 함수)
   직접 구현해서, "어떻게 어두운 영상이 밝아지는지"를 보여준다.
3) 균등화 후에는 히스토그램이 0~255 전체 구간에 넓게 퍼지고, 영상의 대비(contrast)가
   좋아지는 것을 비교한다.

핵심 아이디어 (학생들에게 설명할 부분)
--------------------------------------
- 어두운 영상은 픽셀 값이 0 근처에만 몰려 있어서, 사람이 보기에 "어둡고 흐릿"하다.
- 히스토그램 균등화는 각 밝기 값(0~255)의 "누적 분포(CDF)"를 이용해서,
  많이 몰려 있는 구간은 넓게 펴주고, 적은 구간은 좁게 줄여서 결과적으로
  0~255 전체 구간에 픽셀이 고르게(균등하게) 퍼지도록 밝기 값을 다시 매핑한다.
- 매핑 함수:   new_value = round( (CDF(old_value) - CDF_min) / (전체 픽셀수 - CDF_min) * 255 )
  (CDF(v) = 밝기 값이 v 이하인 픽셀의 개수를 누적한 값)

실행 방법
---------
$ python extra_histogram_equalization_demo.py
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from skimage import data, exposure
from skimage.util import img_as_ubyte
from pathlib import Path


OUTPUT_DIR = Path("outputs") / "lab03_histogram_equalization"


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
# 1. 히스토그램 균등화를 처음부터 직접 구현 (학생들에게 핵심 부분)
# ----------------------------------------------------------------------
def histogram_equalization(gray_img):
    """
    gray_img : 0~255 범위의 8비트 그레이스케일 영상 (2차원 numpy 배열)
    반환     : (균등화된 영상, 원본 히스토그램, 매핑 함수(LUT))
    """
    # 1) 히스토그램 계산: 밝기값 0~255가 각각 몇 번 나오는지 센다.
    hist, _ = np.histogram(gray_img.ravel(), bins=256, range=(0, 256))

    # 2) 누적분포함수(CDF) 계산: 0부터 v까지의 히스토그램을 누적해서 더한다.
    cdf = hist.cumsum()

    # 3) CDF를 0~255 범위로 다시 스케일링 (이것이 곧 "밝기값 매핑 함수")
    cdf_min = cdf[cdf > 0].min()  # 0이 아닌 첫 누적값 (영상에 한 번도 안 나온 값은 제외)
    total_pixels = gray_img.size
    lut = np.round((cdf - cdf_min) / (total_pixels - cdf_min) * 255).astype(np.uint8)
    lut = np.clip(lut, 0, 255)

    # 4) 매핑 함수(LUT, Look-Up Table)를 원본 영상의 모든 픽셀에 적용
    equalized_img = lut[gray_img]

    return equalized_img, hist, lut


# ----------------------------------------------------------------------
# 2. 데모용 어두운 영상 준비
# ----------------------------------------------------------------------
def load_dark_image():
    """skimage 내장 'moon' 영상은 원래도 어둡고 대비가 낮아 균등화 효과가 잘 보인다.
    여기에 추가로 약간 더 어둡게 만들어서 효과를 더 뚜렷하게 한다."""
    img = img_as_ubyte(data.moon())  # 이미 0~255 8비트 그레이스케일
    darker = (img.astype(np.float32) * 0.5).astype(np.uint8)
    return darker


# ----------------------------------------------------------------------
# 3. 메인: 원본 / 균등화 결과를 나란히 비교
# ----------------------------------------------------------------------
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dark_img = load_dark_image()

    # ---- 직접 구현한 버전 ----
    eq_img, hist_before, lut = histogram_equalization(dark_img)

    # ---- 검증용: OpenCV 내장 함수 결과와 비교 (값이 거의 같아야 함) ----
    eq_img_cv2 = cv2.equalizeHist(dark_img)
    diff = np.abs(eq_img.astype(int) - eq_img_cv2.astype(int))
    print(f"직접 구현 vs cv2.equalizeHist 결과 차이 (평균 절댓값): {diff.mean():.3f}  "
          f"(0에 가까울수록 직접 구현이 정확하다는 뜻)")

    hist_after, _ = np.histogram(eq_img.ravel(), bins=256, range=(0, 256))

    # ------------------------------------------------------------------
    # 그림 1: 원본 vs 균등화 결과 (영상 + 히스토그램 + 누적분포 매핑 함수)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    axes[0, 0].imshow(dark_img, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title(f"원본 (어두운 영상)\n평균 밝기: {dark_img.mean():.1f}")
    axes[0, 0].axis("off")

    axes[0, 1].bar(np.arange(256), hist_before, color="tab:blue", width=1.0)
    axes[0, 1].set_title("원본 히스토그램\n(0 근처에 몰려 있음)")
    axes[0, 1].set_xlabel("밝기 값 (0~255)")
    axes[0, 1].set_ylabel("픽셀 수")

    axes[0, 2].plot(np.arange(256), lut, color="tab:red")
    axes[0, 2].plot([0, 255], [0, 255], "--", color="gray", linewidth=1, label="변화 없음(y=x)")
    axes[0, 2].set_title("매핑 함수 (누적분포 기반)\n입력 밝기 -> 출력 밝기")
    axes[0, 2].set_xlabel("입력 밝기"); axes[0, 2].set_ylabel("출력 밝기")
    axes[0, 2].legend(fontsize=8)

    axes[1, 0].imshow(eq_img, cmap="gray", vmin=0, vmax=255)
    axes[1, 0].set_title(f"균등화 결과\n평균 밝기: {eq_img.mean():.1f}")
    axes[1, 0].axis("off")

    axes[1, 1].bar(np.arange(256), hist_after, color="tab:orange", width=1.0)
    axes[1, 1].set_title("균등화된 히스토그램\n(0~255 전체로 퍼짐)")
    axes[1, 1].set_xlabel("밝기 값 (0~255)")
    axes[1, 1].set_ylabel("픽셀 수")

    axes[1, 2].imshow(eq_img_cv2, cmap="gray", vmin=0, vmax=255)
    axes[1, 2].set_title("비교: cv2.equalizeHist() 결과\n(직접 구현과 거의 동일해야 함)")
    axes[1, 2].axis("off")

    fig.suptitle("Histogram Equalization: 어두운 영상이 균등화를 거치면 어떻게 밝아지는가", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUTPUT_DIR / "histogram_equalization_demo.png", dpi=150)

    # ------------------------------------------------------------------
    # 그림 2: 정도가 다른 여러 어두운 영상에 대해 한 번에 비교 (영상이 바뀔 때 효과 비교)
    # ------------------------------------------------------------------
    base = img_as_ubyte(data.moon())
    factors = [0.3, 0.5, 0.8]  # 더 어둡게 ~ 약간 어둡게
    fig2, axes2 = plt.subplots(len(factors), 4, figsize=(16, 4 * len(factors)))
    for row, f in enumerate(factors):
        dim = (base.astype(np.float32) * f).astype(np.uint8)
        eq, h_before, _ = histogram_equalization(dim)
        h_after, _ = np.histogram(eq.ravel(), bins=256, range=(0, 256))

        axes2[row, 0].imshow(dim, cmap="gray", vmin=0, vmax=255)
        axes2[row, 0].set_title(f"원본 (x{f}, 평균 {dim.mean():.0f})")
        axes2[row, 0].axis("off")

        axes2[row, 1].bar(np.arange(256), h_before, color="tab:blue", width=1.0)
        axes2[row, 1].set_title("원본 히스토그램")

        axes2[row, 2].imshow(eq, cmap="gray", vmin=0, vmax=255)
        axes2[row, 2].set_title(f"균등화 결과 (평균 {eq.mean():.0f})")
        axes2[row, 2].axis("off")

        axes2[row, 3].bar(np.arange(256), h_after, color="tab:orange", width=1.0)
        axes2[row, 3].set_title("균등화된 히스토그램")

    fig2.suptitle("어두운 정도가 다른 영상들 -> 균등화 후에는 모두 비슷하게 넓은 히스토그램이 된다", fontsize=14)
    fig2.tight_layout(rect=[0, 0, 1, 0.96])
    fig2.savefig(OUTPUT_DIR / "histogram_equalization_multi_demo.png", dpi=150)

    plt.show()


if __name__ == "__main__":
    main()
