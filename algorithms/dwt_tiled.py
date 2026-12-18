"""Tiled 32x32 Haar DWT watermarking mathematically equivalent to row-column Haar DWT."""

from __future__ import annotations

import argparse
from typing import List

from algorithms.common import (
    PathLike,
    load_binary_watermark,
    load_grayscale_2d,
    save_binary_watermark,
    save_grayscale_2d,
)
from algorithms.dwt_row_column import haar_dwt2_row_column, haar_idwt2_row_column

DEFAULT_TILE_SIZE = 32


def embed_dwt_tiled(
    cover_path: PathLike,
    watermark_path: PathLike,
    output_path: PathLike,
    alpha: float = 4.0,
    tile_size: int = DEFAULT_TILE_SIZE,
) -> List[List[int]]:
    """Embed a (W//2 x H//2) binary watermark tile-by-tile using 32x32 Haar DWT scratch tiles."""
    if tile_size <= 0 or tile_size % 2 != 0:
        raise ValueError("tile_size must be a positive even integer.")

    width, height, rows = load_grayscale_2d(cover_path)
    if width % tile_size != 0 or height % tile_size != 0:
        raise ValueError(f"Image dimensions {(width, height)} must be divisible by tile_size={tile_size}.")

    wm_w = width // 2
    wm_h = height // 2
    half_tile = tile_size // 2
    wm_bits = load_binary_watermark(watermark_path, wm_w, wm_h)

    for ty in range(0, height, tile_size):
        wm_ty = ty // 2
        for tx in range(0, width, tile_size):
            wm_tx = tx // 2
            tile = [rows[ty + r][tx : tx + tile_size] for r in range(tile_size)]

            ll, lh, hl, hh = haar_dwt2_row_column(tile)
            for r in range(half_tile):
                ll_r = ll[r]
                wm_r = wm_bits[wm_ty + r]
                for c in range(half_tile):
                    if wm_r[wm_tx + c]:
                        ll_r[c] += alpha

            updated_tile = haar_idwt2_row_column(ll, lh, hl, hh)
            for r in range(tile_size):
                rows[ty + r][tx : tx + tile_size] = updated_tile[r]

    save_grayscale_2d(rows, output_path)
    return wm_bits


def extract_dwt_tiled(
    cover_path: PathLike,
    stego_path: PathLike,
    output_path: PathLike,
    alpha: float = 4.0,
    tile_size: int = DEFAULT_TILE_SIZE,
) -> List[List[int]]:
    """Non-blind extraction from LL subbands computed tile-by-tile."""
    if tile_size <= 0 or tile_size % 2 != 0:
        raise ValueError("tile_size must be a positive even integer.")

    w1, h1, cover_rows = load_grayscale_2d(cover_path)
    w2, h2, stego_rows = load_grayscale_2d(stego_path)
    if (w1, h1) != (w2, h2):
        raise ValueError("Cover and stego image dimensions must match.")
    if w1 % tile_size != 0 or h1 % tile_size != 0:
        raise ValueError(f"Image dimensions {(w1, h1)} must be divisible by tile_size={tile_size}.")

    half_h = h1 // 2
    half_w = w1 // 2
    half_tile = tile_size // 2
    threshold = 0.5 * alpha
    extracted: List[List[int]] = [[0] * half_w for _ in range(half_h)]

    for ty in range(0, h1, tile_size):
        wm_ty = ty // 2
        for tx in range(0, w1, tile_size):
            wm_tx = tx // 2
            cov_tile = [cover_rows[ty + r][tx : tx + tile_size] for r in range(tile_size)]
            stg_tile = [stego_rows[ty + r][tx : tx + tile_size] for r in range(tile_size)]

            ll_cov, _, _, _ = haar_dwt2_row_column(cov_tile)
            ll_stg, _, _, _ = haar_dwt2_row_column(stg_tile)

            for r in range(half_tile):
                for c in range(half_tile):
                    extracted[wm_ty + r][wm_tx + c] = (
                        1 if (ll_stg[r][c] - ll_cov[r][c]) > threshold else 0
                    )

    save_binary_watermark(extracted, output_path)
    return extracted


def main() -> None:
    parser = argparse.ArgumentParser(description="Tiled 32x32 Haar DWT watermarking.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_emb = sub.add_parser("embed", help="Embed watermark using 32x32 tiled Haar DWT.")
    p_emb.add_argument("cover")
    p_emb.add_argument("watermark")
    p_emb.add_argument("output")
    p_emb.add_argument("--alpha", type=float, default=4.0)
    p_emb.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)

    p_ext = sub.add_parser("extract", help="Extract watermark using cover and stego images.")
    p_ext.add_argument("cover")
    p_ext.add_argument("stego")
    p_ext.add_argument("output")
    p_ext.add_argument("--alpha", type=float, default=4.0)
    p_ext.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)

    args = parser.parse_args()
    if args.command == "embed":
        embed_dwt_tiled(args.cover, args.watermark, args.output, alpha=args.alpha, tile_size=args.tile_size)
    else:
        extract_dwt_tiled(args.cover, args.stego, args.output, alpha=args.alpha, tile_size=args.tile_size)


if __name__ == "__main__":
    main()
