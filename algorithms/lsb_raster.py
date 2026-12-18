"""Raster-scan LSB spatial-domain watermarking on grayscale images."""

from __future__ import annotations

import argparse
from typing import List

from PIL import Image

from algorithms.common import (
    PathLike,
    load_binary_watermark,
    save_binary_watermark,
    save_grayscale_2d,
)


def embed_lsb(cover_path: PathLike, watermark_path: PathLike, output_path: PathLike) -> List[List[int]]:
    """Embed a binary watermark into the LSB of each grayscale pixel in row-major order."""
    cover = Image.open(cover_path).convert("L")
    width, height = cover.size
    raw = cover.tobytes()

    wm_bits = load_binary_watermark(watermark_path, width, height)
    stego_rows: List[List[int]] = [[0] * width for _ in range(height)]

    for r in range(height):
        base = r * width
        wm_row = wm_bits[r]
        stego_row = stego_rows[r]
        for c in range(width):
            stego_row[c] = (raw[base + c] & 0xFE) | wm_row[c]

    save_grayscale_2d(stego_rows, output_path)
    return wm_bits


def extract_lsb(stego_path: PathLike, output_path: PathLike) -> List[List[int]]:
    """Extract the binary watermark from the LSB of each grayscale pixel in row-major order."""
    stego = Image.open(stego_path).convert("L")
    width, height = stego.size
    raw = stego.tobytes()

    extracted = [
        [raw[r * width + c] & 1 for c in range(width)]
        for r in range(height)
    ]
    save_binary_watermark(extracted, output_path)
    return extracted


def main() -> None:
    parser = argparse.ArgumentParser(description="Raster-scan LSB watermarking (grayscale).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_emb = sub.add_parser("embed", help="Embed binary watermark using raster LSB.")
    p_emb.add_argument("cover")
    p_emb.add_argument("watermark")
    p_emb.add_argument("output")

    p_ext = sub.add_parser("extract", help="Extract binary watermark from LSB stego image.")
    p_ext.add_argument("stego")
    p_ext.add_argument("output")

    args = parser.parse_args()
    if args.command == "embed":
        embed_lsb(args.cover, args.watermark, args.output)
    else:
        extract_lsb(args.stego, args.output)


if __name__ == "__main__":
    main()
