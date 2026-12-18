"""Row-column 1-level 2D Haar DWT watermarking (explicit horizontal then vertical passes)."""

from __future__ import annotations

import argparse
import math
from typing import List, Sequence, Tuple

from algorithms.common import (
    PathLike,
    load_binary_watermark,
    load_grayscale_2d,
    save_binary_watermark,
    save_grayscale_2d,
)

INV_SQRT2 = 1.0 / math.sqrt(2.0)


def haar_dwt2_row_column(
    rows: Sequence[Sequence[float]],
) -> Tuple[List[List[float]], List[List[float]], List[List[float]], List[List[float]]]:
    """Perform 1-level orthonormal 2D Haar DWT using full row pass then full column pass."""
    height = len(rows)
    width = len(rows[0])
    if height % 2 != 0 or width % 2 != 0:
        raise ValueError("Image width and height must be even for 1-level Haar DWT.")

    half_h = height // 2
    half_w = width // 2

    # Horizontal pass across every row -> temporary W x H buffer
    tmp: List[List[float]] = [[0.0] * width for _ in range(height)]
    for r in range(height):
        src = rows[r]
        dst = tmp[r]
        for c in range(0, width, 2):
            a = src[c]
            b = src[c + 1]
            idx = c >> 1
            dst[idx] = (a + b) * INV_SQRT2
            dst[half_w + idx] = (a - b) * INV_SQRT2

    # Vertical pass across every column -> LL, HL, LH, HH (each half_h x half_w)
    ll = [[0.0] * half_w for _ in range(half_h)]
    hl = [[0.0] * half_w for _ in range(half_h)]
    lh = [[0.0] * half_w for _ in range(half_h)]
    hh = [[0.0] * half_w for _ in range(half_h)]

    for c in range(half_w):
        hc = half_w + c
        for r in range(0, height, 2):
            hr = r >> 1
            t_low0 = tmp[r][c]
            t_low1 = tmp[r + 1][c]
            ll[hr][c] = (t_low0 + t_low1) * INV_SQRT2
            lh[hr][c] = (t_low0 - t_low1) * INV_SQRT2

            t_high0 = tmp[r][hc]
            t_high1 = tmp[r + 1][hc]
            hl[hr][c] = (t_high0 + t_high1) * INV_SQRT2
            hh[hr][c] = (t_high0 - t_high1) * INV_SQRT2

    return ll, lh, hl, hh


def haar_idwt2_row_column(
    ll: Sequence[Sequence[float]],
    lh: Sequence[Sequence[float]],
    hl: Sequence[Sequence[float]],
    hh: Sequence[Sequence[float]],
) -> List[List[float]]:
    """Perform 1-level orthonormal 2D inverse Haar DWT (vertical pass then horizontal pass)."""
    half_h = len(ll)
    half_w = len(ll[0])
    height = half_h * 2
    width = half_w * 2

    tmp: List[List[float]] = [[0.0] * width for _ in range(height)]

    # Vertical inverse pass
    for c in range(half_w):
        hc = half_w + c
        for hr in range(half_h):
            r = hr << 1
            a_ll = ll[hr][c]
            d_lh = lh[hr][c]
            tmp[r][c] = (a_ll + d_lh) * INV_SQRT2
            tmp[r + 1][c] = (a_ll - d_lh) * INV_SQRT2

            a_hl = hl[hr][c]
            d_hh = hh[hr][c]
            tmp[r][hc] = (a_hl + d_hh) * INV_SQRT2
            tmp[r + 1][hc] = (a_hl - d_hh) * INV_SQRT2

    # Horizontal inverse pass
    out: List[List[float]] = [[0.0] * width for _ in range(height)]
    for r in range(height):
        src = tmp[r]
        dst = out[r]
        for hc in range(half_w):
            c = hc << 1
            a = src[hc]
            d = src[half_w + hc]
            dst[c] = (a + d) * INV_SQRT2
            dst[c + 1] = (a - d) * INV_SQRT2

    return out


def embed_dwt_row_column(
    cover_path: PathLike,
    watermark_path: PathLike,
    output_path: PathLike,
    alpha: float = 4.0,
) -> List[List[int]]:
    """Embed a (W//2 x H//2) binary watermark into LL subband via row-column Haar DWT."""
    width, height, rows = load_grayscale_2d(cover_path)
    wm_w = width // 2
    wm_h = height // 2
    wm_bits = load_binary_watermark(watermark_path, wm_w, wm_h)

    ll, lh, hl, hh = haar_dwt2_row_column(rows)
    for r in range(wm_h):
        ll_r = ll[r]
        wm_r = wm_bits[r]
        for c in range(wm_w):
            if wm_r[c]:
                ll_r[c] += alpha

    stego_rows = haar_idwt2_row_column(ll, lh, hl, hh)
    save_grayscale_2d(stego_rows, output_path)
    return wm_bits


def extract_dwt_row_column(
    cover_path: PathLike,
    stego_path: PathLike,
    output_path: PathLike,
    alpha: float = 4.0,
) -> List[List[int]]:
    """Non-blind extraction from LL subband via row-column Haar DWT."""
    w1, h1, cover_rows = load_grayscale_2d(cover_path)
    w2, h2, stego_rows = load_grayscale_2d(stego_path)
    if (w1, h1) != (w2, h2):
        raise ValueError("Cover and stego image dimensions must match.")

    ll_cov, _, _, _ = haar_dwt2_row_column(cover_rows)
    ll_stg, _, _, _ = haar_dwt2_row_column(stego_rows)

    threshold = 0.5 * alpha
    half_h = h1 // 2
    half_w = w1 // 2
    extracted: List[List[int]] = [
        [1 if (ll_stg[r][c] - ll_cov[r][c]) > threshold else 0 for c in range(half_w)]
        for r in range(half_h)
    ]

    save_binary_watermark(extracted, output_path)
    return extracted


def main() -> None:
    parser = argparse.ArgumentParser(description="Row-column 1-level Haar DWT watermarking.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_emb = sub.add_parser("embed", help="Embed binary watermark using row-column Haar DWT.")
    p_emb.add_argument("cover")
    p_emb.add_argument("watermark")
    p_emb.add_argument("output")
    p_emb.add_argument("--alpha", type=float, default=4.0)

    p_ext = sub.add_parser("extract", help="Extract watermark using cover and stego images.")
    p_ext.add_argument("cover")
    p_ext.add_argument("stego")
    p_ext.add_argument("output")
    p_ext.add_argument("--alpha", type=float, default=4.0)

    args = parser.parse_args()
    if args.command == "embed":
        embed_dwt_row_column(args.cover, args.watermark, args.output, alpha=args.alpha)
    else:
        extract_dwt_row_column(args.cover, args.stego, args.output, alpha=args.alpha)


if __name__ == "__main__":
    main()
