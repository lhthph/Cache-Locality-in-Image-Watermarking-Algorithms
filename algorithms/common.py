"""Shared I/O, PRNG, and watermark accuracy helpers for pure-Python implementations."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Sequence, Tuple, TypeVar, Union

from PIL import Image

PathLike = Union[str, Path]
T = TypeVar("T")


def load_grayscale_2d(path: PathLike) -> Tuple[int, int, List[List[float]]]:
    """Load an image as grayscale ('L') and return (width, height, 2D float rows)."""
    img = Image.open(path).convert("L")
    width, height = img.size
    raw = img.tobytes()
    rows = [
        [float(raw[r * width + c]) for c in range(width)]
        for r in range(height)
    ]
    return width, height, rows


def save_grayscale_2d(rows: Sequence[Sequence[float]], path: PathLike) -> None:
    """Round, clamp to [0, 255], and save a 2D pixel grid as an 8-bit PNG."""
    height = len(rows)
    if height == 0:
        raise ValueError("Cannot save an empty image.")
    width = len(rows[0])

    buf = bytearray(width * height)
    for r in range(height):
        row = rows[r]
        base = r * width
        for c in range(width):
            val = int(round(row[c]))
            if val < 0:
                val = 0
            elif val > 255:
                val = 255
            buf[base + c] = val

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.frombytes("L", (width, height), bytes(buf)).save(out_path)


def load_binary_watermark(path: PathLike, width: int, height: int) -> List[List[int]]:
    """Load a watermark image, resize to (width, height), and binarize (> 127)."""
    wm = Image.open(path).convert("L").resize((width, height), Image.Resampling.BILINEAR)
    raw = wm.tobytes()
    return [
        [1 if raw[r * width + c] > 127 else 0 for c in range(width)]
        for r in range(height)
    ]


def save_binary_watermark(bits_2d: Sequence[Sequence[int]], path: PathLike) -> None:
    """Save a 2D {0, 1} bit grid as a black-and-white (0/255) PNG."""
    height = len(bits_2d)
    if height == 0:
        raise ValueError("Cannot save an empty watermark.")
    width = len(bits_2d[0])

    buf = bytearray(width * height)
    for r in range(height):
        row = bits_2d[r]
        base = r * width
        for c in range(width):
            buf[base + c] = 255 if row[c] else 0

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.frombytes("L", (width, height), bytes(buf)).save(out_path)


def next_xorshift32(state: int) -> int:
    """Deterministic 32-bit xorshift matching simulator/cache_sim.c."""
    value = state & 0xFFFFFFFF
    value = (value ^ (value << 13)) & 0xFFFFFFFF
    value = (value ^ (value >> 17)) & 0xFFFFFFFF
    value = (value ^ (value << 5)) & 0xFFFFFFFF
    return value


def xorshift32_shuffle(items: Sequence[T], seed: int = 42) -> List[T]:
    """Return a Fisher-Yates shuffled copy of items using xorshift32."""
    arr = list(items)
    state = seed & 0xFFFFFFFF
    for i in range(len(arr) - 1, 0, -1):
        state = next_xorshift32(state)
        j = state % (i + 1)
        arr[i], arr[j] = arr[j], arr[i]
    return arr


def compute_ber(
    reference_bits: Sequence[Sequence[int]], extracted_bits: Sequence[Sequence[int]]
) -> float:
    """Compute Bit Error Rate (fraction of mismatched bits) between two 2D bit grids."""
    if len(reference_bits) != len(extracted_bits) or not reference_bits:
        raise ValueError("Reference and extracted bit grids must have identical non-zero shape.")
    total = 0
    errors = 0
    for ref_row, ext_row in zip(reference_bits, extracted_bits):
        if len(ref_row) != len(ext_row):
            raise ValueError("Row lengths must match when computing BER.")
        for rb, eb in zip(ref_row, ext_row):
            total += 1
            if (1 if rb else 0) != (1 if eb else 0):
                errors += 1
    return errors / total


def compute_nc(
    reference_bits: Sequence[Sequence[int]], extracted_bits: Sequence[Sequence[int]]
) -> float:
    """Compute Normalized Correlation (cosine similarity on {0, 1} bits)."""
    if len(reference_bits) != len(extracted_bits) or not reference_bits:
        raise ValueError("Reference and extracted bit grids must have identical non-zero shape.")
    dot = 0.0
    norm_r = 0.0
    norm_e = 0.0
    for ref_row, ext_row in zip(reference_bits, extracted_bits):
        for rb, eb in zip(ref_row, ext_row):
            r = 1.0 if rb else 0.0
            e = 1.0 if eb else 0.0
            dot += r * e
            norm_r += r * r
            norm_e += e * e
    denom = math.sqrt(norm_r * norm_e)
    if denom == 0.0:
        return 1.0 if norm_r == 0.0 and norm_e == 0.0 else 0.0
    return dot / denom
