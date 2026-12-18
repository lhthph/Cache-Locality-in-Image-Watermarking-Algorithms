"""Randomized-order 8x8 block DCT watermarking using deterministic xorshift32 shuffle."""

from __future__ import annotations

import argparse
from typing import List, Tuple

from algorithms.common import (
    PathLike,
    load_binary_watermark,
    load_grayscale_2d,
    save_binary_watermark,
    save_grayscale_2d,
    xorshift32_shuffle,
)
from algorithms.dct_sequential import (
    BLOCK_SIZE,
    embed_bit_in_dct_block,
    extract_bit_from_dct_block,
    read_block_8x8,
    write_block_8x8,
)


def _shuffled_block_coords(wm_w: int, wm_h: int, seed: int) -> List[Tuple[int, int]]:
    coords = [
        (br * BLOCK_SIZE, bc * BLOCK_SIZE)
        for br in range(wm_h)
        for bc in range(wm_w)
    ]
    return xorshift32_shuffle(coords, seed=seed)


def embed_dct_randomized(
    cover_path: PathLike,
    watermark_path: PathLike,
    output_path: PathLike,
    margin: float = 16.0,
    seed: int = 42,
) -> List[List[int]]:
    """Embed a (W//8 x H//8) binary watermark across Fisher-Yates shuffled 8x8 DCT blocks."""
    width, height, rows = load_grayscale_2d(cover_path)
    wm_w = width // BLOCK_SIZE
    wm_h = height // BLOCK_SIZE
    wm_bits = load_binary_watermark(watermark_path, wm_w, wm_h)

    shuffled_coords = _shuffled_block_coords(wm_w, wm_h, seed=seed)
    for idx, (by, bx) in enumerate(shuffled_coords):
        br = idx // wm_w
        bc = idx % wm_w
        block = read_block_8x8(rows, by, bx)
        updated = embed_bit_in_dct_block(block, wm_bits[br][bc], margin=margin)
        write_block_8x8(rows, by, bx, updated)

    save_grayscale_2d(rows, output_path)
    return wm_bits


def extract_dct_randomized(
    stego_path: PathLike,
    output_path: PathLike,
    seed: int = 42,
) -> List[List[int]]:
    """Extract the (W//8 x H//8) binary watermark using the same shuffled block order."""
    width, height, rows = load_grayscale_2d(stego_path)
    wm_w = width // BLOCK_SIZE
    wm_h = height // BLOCK_SIZE
    extracted: List[List[int]] = [[0] * wm_w for _ in range(wm_h)]

    shuffled_coords = _shuffled_block_coords(wm_w, wm_h, seed=seed)
    for idx, (by, bx) in enumerate(shuffled_coords):
        br = idx // wm_w
        bc = idx % wm_w
        block = read_block_8x8(rows, by, bx)
        extracted[br][bc] = extract_bit_from_dct_block(block)

    save_binary_watermark(extracted, output_path)
    return extracted


def main() -> None:
    parser = argparse.ArgumentParser(description="Randomized-order 8x8 DCT watermarking.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_emb = sub.add_parser("embed", help="Embed watermark in shuffled 8x8 DCT blocks.")
    p_emb.add_argument("cover")
    p_emb.add_argument("watermark")
    p_emb.add_argument("output")
    p_emb.add_argument("--margin", type=float, default=16.0)
    p_emb.add_argument("--seed", type=int, default=42)

    p_ext = sub.add_parser("extract", help="Extract watermark from shuffled 8x8 DCT blocks.")
    p_ext.add_argument("stego")
    p_ext.add_argument("output")
    p_ext.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.command == "embed":
        embed_dct_randomized(args.cover, args.watermark, args.output, margin=args.margin, seed=args.seed)
    else:
        extract_dct_randomized(args.stego, args.output, seed=args.seed)


if __name__ == "__main__":
    main()
