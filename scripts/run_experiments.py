"""End-to-end experiment runner for cache simulation and watermarking quality metrics."""

from __future__ import annotations

import csv
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms import (  # noqa: E402
    embed_dct_randomized,
    embed_dct_sequential,
    embed_dwt_row_column,
    embed_dwt_tiled,
    embed_lsb,
    embed_svd_tiled,
    extract_dct_randomized,
    extract_dct_sequential,
    extract_dwt_row_column,
    extract_dwt_tiled,
    extract_lsb,
    extract_svd_tiled,
)
from algorithms.common import compute_ber, compute_nc  # noqa: E402
from metrics import calculate_psnr, calculate_ssim  # noqa: E402
from scripts.generate_charts import generate_all_charts  # noqa: E402


def ensure_cache_sim_built() -> Path:
    sim_bin = ROOT / "simulator" / "cache_sim"
    sim_src = ROOT / "simulator" / "cache_sim.c"
    if not sim_bin.exists() or sim_src.stat().st_mtime > sim_bin.stat().st_mtime:
        subprocess.run(
            ["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-O2", str(sim_src), "-o", str(sim_bin)],
            check=True,
        )
    return sim_bin


def run_cache_simulator() -> Path:
    sim_bin = ensure_cache_sim_built()
    res = subprocess.run([str(sim_bin), "--csv"], check=True, capture_output=True, text=True)
    csv_path = ROOT / "results" / "cache_sim_results.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.write_text(res.stdout, encoding="utf-8")
    return csv_path


def run_watermarking_benchmarks() -> Path:
    cover = ROOT / "assets" / "cover_512.png"
    watermark = ROOT / "assets" / "watermark.png"
    out_dir = ROOT / "results" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    specs: List[Tuple[str, str, Callable[[], List[List[int]]], Callable[[], List[List[int]]], Path, Path]] = []

    def make_spec(
        name: str,
        slug: str,
        emb_fn: Callable[[], List[List[int]]],
        ext_fn: Callable[[], List[List[int]]],
        stego_p: Path,
        ext_p: Path,
    ) -> Tuple[str, str, Callable[[], List[List[int]]], Callable[[], List[List[int]]], Path, Path]:
        return (name, slug, emb_fn, ext_fn, stego_p, ext_p)

    lsb_s, lsb_e = out_dir / "lsb_stego.png", out_dir / "lsb_extracted.png"
    specs.append(make_spec(
        "Raster LSB", "lsb",
        lambda: embed_lsb(cover, watermark, lsb_s),
        lambda: extract_lsb(lsb_s, lsb_e),
        lsb_s, lsb_e,
    ))

    dcts_s, dcts_e = out_dir / "dct_seq_stego.png", out_dir / "dct_seq_extracted.png"
    specs.append(make_spec(
        "DCT 8x8 Sequential", "dct_seq",
        lambda: embed_dct_sequential(cover, watermark, dcts_s),
        lambda: extract_dct_sequential(dcts_s, dcts_e),
        dcts_s, dcts_e,
    ))

    dctr_s, dctr_e = out_dir / "dct_rand_stego.png", out_dir / "dct_rand_extracted.png"
    specs.append(make_spec(
        "DCT 8x8 Randomized", "dct_rand",
        lambda: embed_dct_randomized(cover, watermark, dctr_s),
        lambda: extract_dct_randomized(dctr_s, dctr_e),
        dctr_s, dctr_e,
    ))

    dwtrc_s, dwtrc_e = out_dir / "dwt_rc_stego.png", out_dir / "dwt_rc_extracted.png"
    specs.append(make_spec(
        "Row-column Haar-DWT", "dwt_rc",
        lambda: embed_dwt_row_column(cover, watermark, dwtrc_s),
        lambda: extract_dwt_row_column(cover, dwtrc_s, dwtrc_e),
        dwtrc_s, dwtrc_e,
    ))

    dwtt_s, dwtt_e = out_dir / "dwt_tiled_stego.png", out_dir / "dwt_tiled_extracted.png"
    specs.append(make_spec(
        "Tiled 32x32 DWT", "dwt_tiled",
        lambda: embed_dwt_tiled(cover, watermark, dwtt_s),
        lambda: extract_dwt_tiled(cover, dwtt_s, dwtt_e),
        dwtt_s, dwtt_e,
    ))

    svd_s, svd_e = out_dir / "svd_tiled_stego.png", out_dir / "svd_tiled_extracted.png"
    specs.append(make_spec(
        "Tile-SVD 32x32", "svd_tiled",
        lambda: embed_svd_tiled(cover, watermark, svd_s),
        lambda: extract_svd_tiled(svd_s, svd_e),
        svd_s, svd_e,
    ))

    rows: List[Dict[str, str]] = []
    print("\n=== WATERMARKING QUALITY & EXTRACTION METRICS (512x512 Grayscale) ===")
    print(f"{'Algorithm':22s} {'Payload':>9s} {'PSNR (dB)':>10s} {'SSIM':>9s} {'BER (%)':>9s} {'NC':>8s} {'Time (s)':>9s}")
    print("-" * 82)

    for name, _slug, emb_fn, ext_fn, stego_p, _ext_p in specs:
        t0 = time.perf_counter()
        ref_bits = emb_fn()
        ext_bits = ext_fn()
        elapsed = time.perf_counter() - t0

        psnr_db, mse = calculate_psnr(cover, stego_p, mode="L")
        ssim_val = calculate_ssim(cover, stego_p, mode="L")
        ber = compute_ber(ref_bits, ext_bits)
        nc = compute_nc(ref_bits, ext_bits)
        payload = len(ref_bits) * len(ref_bits[0])

        print(f"{name:22s} {payload:9d} {psnr_db:10.2f} {ssim_val:9.4f} {ber * 100.0:9.4f} {nc:8.4f} {elapsed:9.2f}")
        rows.append({
            "workload": name,
            "payload_bits": str(payload),
            "mse": f"{mse:.6f}",
            "psnr_db": f"{psnr_db:.4f}",
            "ssim": f"{ssim_val:.6f}",
            "ber": f"{ber:.6f}",
            "nc": f"{nc:.6f}",
            "elapsed_sec": f"{elapsed:.3f}",
        })

    metrics_csv = ROOT / "results" / "watermarking_metrics.csv"
    with metrics_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return metrics_csv


def main() -> None:
    cache_csv = run_cache_simulator()
    print("=== CACHE SIMULATOR (16 KiB SUMMARY) ===")
    with cache_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["cache_kib"] == "16":
                print(
                    f"{row['workload']:22s} | misses={row['misses']:>7s} "
                    f"({float(row['miss_rate_percent']):5.2f}%) | traffic={float(row['traffic_mib']):5.2f} MiB"
                )
    run_watermarking_benchmarks()
    generate_all_charts(ROOT)
    print("\nSaved CSV results and regenerated PNG/SVG charts.")


if __name__ == "__main__":
    main()
