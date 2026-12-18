"""Sequential 8x8 block DCT watermarking with mid-frequency pair comparison."""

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

BLOCK_SIZE = 8


def _build_dct_matrix(n: int = BLOCK_SIZE) -> Tuple[List[List[float]], List[List[float]]]:
    """Precompute orthonormal 1D DCT-II basis matrix C and its transpose C^T."""
    c_mat: List[List[float]] = []
    for u in range(n):
        alpha = math.sqrt(1.0 / n) if u == 0 else math.sqrt(2.0 / n)
        row = [
            alpha * math.cos(((2.0 * x + 1.0) * u * math.pi) / (2.0 * n))
            for x in range(n)
        ]
        c_mat.append(row)
    ct_mat = [[c_mat[r][c] for r in range(n)] for c in range(n)]
    return c_mat, ct_mat


_DCT_C, _DCT_CT = _build_dct_matrix(BLOCK_SIZE)


def _matmul_8x8(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> List[List[float]]:
    out = [[0.0] * 8 for _ in range(8)]
    for i in range(8):
        ai = a[i]
        oi = out[i]
        for k in range(8):
            aik = ai[k]
            bk = b[k]
            for j in range(8):
                oi[j] += aik * bk[j]
    return out


def dct2_8x8(block: Sequence[Sequence[float]]) -> List[List[float]]:
    """Orthonormal 2D Type-II DCT of an 8x8 block."""
    return _matmul_8x8(_matmul_8x8(_DCT_C, block), _DCT_CT)


def idct2_8x8(coeff: Sequence[Sequence[float]]) -> List[List[float]]:
    """Orthonormal 2D Type-II inverse DCT of an 8x8 coefficient block."""
    return _matmul_8x8(_matmul_8x8(_DCT_CT, coeff), _DCT_C)


def embed_bit_in_dct_block(block: Sequence[Sequence[float]], bit: int, margin: float = 16.0) -> List[List[float]]:
    """Embed one bit into an 8x8 block by enforcing a minimum gap between (4,3) and (3,4)."""
    coeff = dct2_8x8(block)
    c1 = coeff[4][3]
    c2 = coeff[3][4]
    half_margin = 0.5 * margin

    if bit:
        if (c1 - c2) < margin:
            mid = 0.5 * (c1 + c2)
            coeff[4][3] = mid + half_margin
            coeff[3][4] = mid - half_margin
    else:
        if (c2 - c1) < margin:
            mid = 0.5 * (c1 + c2)
            coeff[4][3] = mid - half_margin
            coeff[3][4] = mid + half_margin

    return idct2_8x8(coeff)


def extract_bit_from_dct_block(block: Sequence[Sequence[float]]) -> int:
    """Extract one bit from an 8x8 block via mid-frequency comparison."""
    coeff = dct2_8x8(block)
    return 1 if coeff[4][3] > coeff[3][4] else 0


def read_block_8x8(rows: Sequence[Sequence[float]], by: int, bx: int) -> List[List[float]]:
    return [rows[by + r][bx : bx + BLOCK_SIZE] for r in range(BLOCK_SIZE)]


def write_block_8x8(rows: List[List[float]], by: int, bx: int, block: Sequence[Sequence[float]]) -> None:
    for r in range(BLOCK_SIZE):
        rows[by + r][bx : bx + BLOCK_SIZE] = block[r]


def embed_dct_sequential(
    cover_path: PathLike,
    watermark_path: PathLike,
    output_path: PathLike,
    margin: float = 16.0,
) -> List[List[int]]:
    """Embed a (W//8 x H//8) binary watermark sequentially across 8x8 DCT blocks."""
    width, height, rows = load_grayscale_2d(cover_path)
    wm_w = width // BLOCK_SIZE
    wm_h = height // BLOCK_SIZE
    wm_bits = load_binary_watermark(watermark_path, wm_w, wm_h)

    for br in range(wm_h):
        by = br * BLOCK_SIZE
        for bc in range(wm_w):
            bx = bc * BLOCK_SIZE
            block = read_block_8x8(rows, by, bx)
            updated = embed_bit_in_dct_block(block, wm_bits[br][bc], margin=margin)
            write_block_8x8(rows, by, bx, updated)

    save_grayscale_2d(rows, output_path)
    return wm_bits


def extract_dct_sequential(stego_path: PathLike, output_path: PathLike) -> List[List[int]]:
    """Extract the (W//8 x H//8) binary watermark sequentially from 8x8 DCT blocks."""
    width, height, rows = load_grayscale_2d(stego_path)
    wm_w = width // BLOCK_SIZE
    wm_h = height // BLOCK_SIZE
    extracted: List[List[int]] = [[0] * wm_w for _ in range(wm_h)]

    for br in range(wm_h):
        by = br * BLOCK_SIZE
        for bc in range(wm_w):
            bx = bc * BLOCK_SIZE
            block = read_block_8x8(rows, by, bx)
            extracted[br][bc] = extract_bit_from_dct_block(block)

    save_binary_watermark(extracted, output_path)
    return extracted


def main() -> None:
    parser = argparse.ArgumentParser(description="Sequential 8x8 DCT watermarking.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_emb = sub.add_parser("embed", help="Embed watermark sequentially in 8x8 DCT blocks.")
    p_emb.add_argument("cover")
    p_emb.add_argument("watermark")
    p_emb.add_argument("output")
    p_emb.add_argument("--margin", type=float, default=16.0)

    p_ext = sub.add_parser("extract", help="Extract watermark sequentially from 8x8 DCT blocks.")
    p_ext.add_argument("stego")
    p_ext.add_argument("output")

    args = parser.parse_args()
    if args.command == "embed":
        embed_dct_sequential(args.cover, args.watermark, args.output, margin=args.margin)
    else:
        extract_dct_sequential(args.stego, args.output)


if __name__ == "__main__":
    main()
