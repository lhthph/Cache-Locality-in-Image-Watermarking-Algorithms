"""Structural Similarity Index Measure (SSIM) using 2D integral images."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Union

from PIL import Image

from metrics.psnr import _open_consistent_pair

ImageInput = Union[str, Path, Image.Image]


def _ssim_channel(
    buf1: bytes,
    buf2: bytes,
    width: int,
    height: int,
    win_size: int = 7,
    data_range: float = 255.0,
) -> float:
    """Compute Wang et al. (2004) SSIM on a single channel matching skimage defaults."""
    if win_size < 1 or win_size % 2 == 0:
        raise ValueError("win_size must be a positive odd integer.")
    if width < win_size or height < win_size:
        raise ValueError(f"Image size {(width, height)} is smaller than win_size={win_size}.")

    stride = width + 1
    total_sat = (height + 1) * stride

    sat_x: List[float] = [0.0] * total_sat
    sat_y: List[float] = [0.0] * total_sat
    sat_xx: List[float] = [0.0] * total_sat
    sat_yy: List[float] = [0.0] * total_sat
    sat_xy: List[float] = [0.0] * total_sat

    for r in range(height):
        row_off = r * width
        cur_base = (r + 1) * stride
        prev_base = r * stride
        rx = ry = rxx = ryy = rxy = 0.0
        for c in range(width):
            idx = row_off + c
            x = float(buf1[idx])
            y = float(buf2[idx])
            rx += x
            ry += y
            rxx += x * x
            ryy += y * y
            rxy += x * y

            cur = cur_base + c + 1
            prev = prev_base + c + 1
            sat_x[cur] = sat_x[prev] + rx
            sat_y[cur] = sat_y[prev] + ry
            sat_xx[cur] = sat_xx[prev] + rxx
            sat_yy[cur] = sat_yy[prev] + ryy
            sat_xy[cur] = sat_xy[prev] + rxy

    n_win = float(win_size * win_size)
    inv_n = 1.0 / n_win
    cov_norm = n_win / (n_win - 1.0) if n_win > 1.0 else 1.0

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    out_h = height - win_size + 1
    out_w = width - win_size + 1
    ssim_sum = 0.0

    for r in range(out_h):
        r0 = r * stride
        r1 = (r + win_size) * stride
        for c in range(out_w):
            c0 = c
            c1_idx = c + win_size

            i00 = r0 + c0
            i01 = r0 + c1_idx
            i10 = r1 + c0
            i11 = r1 + c1_idx

            sx = sat_x[i11] - sat_x[i01] - sat_x[i10] + sat_x[i00]
            sy = sat_y[i11] - sat_y[i01] - sat_y[i10] + sat_y[i00]
            sxx = sat_xx[i11] - sat_xx[i01] - sat_xx[i10] + sat_xx[i00]
            syy = sat_yy[i11] - sat_yy[i01] - sat_yy[i10] + sat_yy[i00]
            sxy = sat_xy[i11] - sat_xy[i01] - sat_xy[i10] + sat_xy[i00]

            ux = sx * inv_n
            uy = sy * inv_n
            vx = max(0.0, (sxx * inv_n - ux * ux) * cov_norm)
            vy = max(0.0, (syy * inv_n - uy * uy) * cov_norm)
            vxy = (sxy * inv_n - ux * uy) * cov_norm

            num = (2.0 * ux * uy + c1) * (2.0 * vxy + c2)
            den = (ux * ux + uy * uy + c1) * (vx + vy + c2)
            ssim_sum += num / den

    return ssim_sum / float(out_h * out_w)


def calculate_ssim(
    reference: ImageInput,
    distorted: ImageInput,
    mode: str | None = None,
    win_size: int = 7,
) -> float:
    """Compute mean SSIM across channels between two images."""
    ref_img, dist_img = _open_consistent_pair(reference, distorted, mode=mode)
    width, height = ref_img.size

    if ref_img.mode == "L":
        return _ssim_channel(ref_img.tobytes(), dist_img.tobytes(), width, height, win_size=win_size)

    ref_channels = ref_img.split()
    dist_channels = dist_img.split()
    scores = [
        _ssim_channel(rc.tobytes(), dc.tobytes(), width, height, win_size=win_size)
        for rc, dc in zip(ref_channels, dist_channels)
    ]
    return sum(scores) / len(scores)


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculate SSIM between two images.")
    parser.add_argument("reference", help="Path to the reference (cover) image.")
    parser.add_argument("distorted", help="Path to the distorted (stego) image.")
    parser.add_argument("--mode", choices=["L", "RGB"], default=None, help="Color mode for evaluation.")
    args = parser.parse_args()

    score = calculate_ssim(args.reference, args.distorted, mode=args.mode)
    print(f"SSIM : {score:.6f}")


if __name__ == "__main__":
    main()
