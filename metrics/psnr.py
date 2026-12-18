"""Peak Signal-to-Noise Ratio (PSNR) metric supporting grayscale and RGB images."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Tuple, Union

from PIL import Image

ImageInput = Union[str, Path, Image.Image]


def _open_consistent_pair(
    reference: ImageInput, distorted: ImageInput, mode: str | None = None
) -> Tuple[Image.Image, Image.Image]:
    ref_img = reference if isinstance(reference, Image.Image) else Image.open(reference)
    dist_img = distorted if isinstance(distorted, Image.Image) else Image.open(distorted)

    target_mode = mode
    if target_mode is None:
        if ref_img.mode == "L" and dist_img.mode == "L":
            target_mode = "L"
        else:
            target_mode = "RGB"

    ref_img = ref_img.convert(target_mode)
    dist_img = dist_img.convert(target_mode)

    if ref_img.size != dist_img.size:
        raise ValueError(
            f"Image dimensions must match, got {ref_img.size} and {dist_img.size}."
        )
    return ref_img, dist_img


def calculate_psnr(
    reference: ImageInput, distorted: ImageInput, mode: str | None = None
) -> Tuple[float, float]:
    """Compute (psnr_db, mse) between two images in 'L' or 'RGB' mode."""
    ref_img, dist_img = _open_consistent_pair(reference, distorted, mode=mode)
    ref_bytes = ref_img.tobytes()
    dist_bytes = dist_img.tobytes()
    count = len(ref_bytes)
    if count == 0:
        raise ValueError("Cannot compute PSNR on empty images.")

    sq_sum = 0
    for a, b in zip(ref_bytes, dist_bytes):
        diff = a - b
        sq_sum += diff * diff

    mse = sq_sum / count
    if mse == 0.0:
        return float("inf"), 0.0
    psnr_db = 10.0 * math.log10((255.0 * 255.0) / mse)
    return psnr_db, mse


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculate PSNR and MSE between two images.")
    parser.add_argument("reference", help="Path to the reference (cover) image.")
    parser.add_argument("distorted", help="Path to the distorted (stego) image.")
    parser.add_argument("--mode", choices=["L", "RGB"], default=None, help="Color mode for evaluation.")
    args = parser.parse_args()

    psnr_db, mse = calculate_psnr(args.reference, args.distorted, mode=args.mode)
    print(f"MSE  : {mse:.6f}")
    if math.isinf(psnr_db):
        print("PSNR : inf dB")
    else:
        print(f"PSNR : {psnr_db:.4f} dB")


if __name__ == "__main__":
    main()
