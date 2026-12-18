"""Tile-based 32x32 SVD watermarking using power-iteration dominant singular value QIM."""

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

DEFAULT_TILE_SIZE = 32
DEFAULT_Q_STEP = 128.0


def dominant_singular_triplet(
    tile: Sequence[Sequence[float]],
    max_iter: int = 60,
    tol: float = 1e-10,
) -> Tuple[List[float], float, List[float]]:
    """Compute dominant singular triplet (u0, sigma0, v0) of an n x n tile via power iteration."""
    n = len(tile)
    inv_sqrt_n = 1.0 / math.sqrt(n)

    frob_sq = 0.0
    for r in range(n):
        row = tile[r]
        for c in range(n):
            frob_sq += row[c] * row[c]

    if frob_sq < 1e-12:
        unit = [inv_sqrt_n] * n
        return unit, 0.0, list(unit)

    v = [inv_sqrt_n] * n
    u = [0.0] * n
    sigma = 0.0

    for _ in range(max_iter):
        # u = A * v
        u_norm_sq = 0.0
        for r in range(n):
            row = tile[r]
            acc = 0.0
            for c in range(n):
                acc += row[c] * v[c]
            u[r] = acc
            u_norm_sq += acc * acc

        sigma = math.sqrt(u_norm_sq)
        if sigma < 1e-12:
            unit = [inv_sqrt_n] * n
            return unit, 0.0, list(unit)

        inv_sigma = 1.0 / sigma
        for r in range(n):
            u[r] *= inv_sigma

        # v_new = A^T * u
        v_new = [0.0] * n
        for r in range(n):
            ur = u[r]
            row = tile[r]
            for c in range(n):
                v_new[c] += row[c] * ur

        v_norm_sq = sum(val * val for val in v_new)
        v_norm = math.sqrt(v_norm_sq)
        if v_norm < 1e-12:
            break

        inv_v_norm = 1.0 / v_norm
        diff_sq = 0.0
        for c in range(n):
            vn = v_new[c] * inv_v_norm
            d = vn - v[c]
            diff_sq += d * d
            v_new[c] = vn

        v = v_new
        if diff_sq < tol * tol:
            break

    # Canonical sign: ensure sum(v) >= 0 (or first non-zero component > 0)
    sign_sum = sum(v)
    if sign_sum < 0.0:
        u = [-val for val in u]
        v = [-val for val in v]

    # Exact Rayleigh quotient sigma = u^T A v
    sigma = 0.0
    for r in range(n):
        row = tile[r]
        acc = 0.0
        for c in range(n):
            acc += row[c] * v[c]
        sigma += u[r] * acc

    return u, sigma, v


def _quantize_sigma(sigma0: float, bit: int, q_step: float, tile_size: int) -> float:
    """QIM target singular value bounded inside achievable [0, tile_size * 255] range."""
    offset = 0.75 * q_step if bit else 0.25 * q_step
    max_sigma = float(tile_size) * 255.0
    k = round((sigma0 - offset) / q_step)
    target = k * q_step + offset

    while target < 0.0:
        k += 1
        target = k * q_step + offset
    while target > max_sigma:
        k -= 1
        target = k * q_step + offset
    return target


def embed_svd_tiled(
    cover_path: PathLike,
    watermark_path: PathLike,
    output_path: PathLike,
    q_step: float = DEFAULT_Q_STEP,
    tile_size: int = DEFAULT_TILE_SIZE,
) -> List[List[int]]:
    """Embed 1 bit per 32x32 tile using blind QIM on the dominant singular value."""
    if tile_size <= 0:
        raise ValueError("tile_size must be positive.")

    width, height, rows = load_grayscale_2d(cover_path)
    if width % tile_size != 0 or height % tile_size != 0:
        raise ValueError(f"Image dimensions {(width, height)} must be divisible by tile_size={tile_size}.")

    wm_w = width // tile_size
    wm_h = height // tile_size
    wm_bits = load_binary_watermark(watermark_path, wm_w, wm_h)

    for tr in range(wm_h):
        ty = tr * tile_size
        for tc in range(wm_w):
            tx = tc * tile_size
            tile = [rows[ty + r][tx : tx + tile_size] for r in range(tile_size)]
            u0, sigma0, v0 = dominant_singular_triplet(tile)

            target_sigma = _quantize_sigma(sigma0, wm_bits[tr][tc], q_step=q_step, tile_size=tile_size)
            delta = target_sigma - sigma0

            for r in range(tile_size):
                du = delta * u0[r]
                dst_row = rows[ty + r]
                for c in range(tile_size):
                    dst_row[tx + c] += du * v0[c]

    save_grayscale_2d(rows, output_path)
    return wm_bits


def extract_svd_tiled(
    stego_path: PathLike,
    output_path: PathLike,
    q_step: float = DEFAULT_Q_STEP,
    tile_size: int = DEFAULT_TILE_SIZE,
) -> List[List[int]]:
    """Blind extraction of 1 bit per 32x32 tile from the dominant singular value."""
    if tile_size <= 0:
        raise ValueError("tile_size must be positive.")

    width, height, rows = load_grayscale_2d(stego_path)
    if width % tile_size != 0 or height % tile_size != 0:
        raise ValueError(f"Image dimensions {(width, height)} must be divisible by tile_size={tile_size}.")

    wm_w = width // tile_size
    wm_h = height // tile_size
    extracted: List[List[int]] = [[0] * wm_w for _ in range(wm_h)]

    for tr in range(wm_h):
        ty = tr * tile_size
        for tc in range(wm_w):
            tx = tc * tile_size
            tile = [rows[ty + r][tx : tx + tile_size] for r in range(tile_size)]
            _, sigma0, _ = dominant_singular_triplet(tile)
            residue = sigma0 % q_step
            extracted[tr][tc] = 1 if residue >= (0.5 * q_step) else 0

    save_binary_watermark(extracted, output_path)
    return extracted


def main() -> None:
    parser = argparse.ArgumentParser(description="Tile-SVD 32x32 watermarking (blind QIM).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_emb = sub.add_parser("embed", help="Embed 1 bit per 32x32 tile via QIM on sigma0.")
    p_emb.add_argument("cover")
    p_emb.add_argument("watermark")
    p_emb.add_argument("output")
    p_emb.add_argument("--q-step", type=float, default=DEFAULT_Q_STEP)
    p_emb.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)

    p_ext = sub.add_parser("extract", help="Blindly extract watermark from 32x32 tiles.")
    p_ext.add_argument("stego")
    p_ext.add_argument("output")
    p_ext.add_argument("--q-step", type=float, default=DEFAULT_Q_STEP)
    p_ext.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)

    args = parser.parse_args()
    if args.command == "embed":
        embed_svd_tiled(args.cover, args.watermark, args.output, q_step=args.q_step, tile_size=args.tile_size)
    else:
        extract_svd_tiled(args.stego, args.output, q_step=args.q_step, tile_size=args.tile_size)


if __name__ == "__main__":
    main()
