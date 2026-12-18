"""Unit and integration tests for watermarking algorithms, metrics, and cache simulator."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from algorithms import (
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
from algorithms.common import compute_ber, compute_nc
from metrics import calculate_psnr, calculate_ssim

ROOT = Path(__file__).resolve().parent.parent
COVER_512 = ROOT / "assets" / "cover_512.png"
WATERMARK = ROOT / "assets" / "watermark.png"


class TestMetrics(unittest.TestCase):
    def test_identical_images_metrics(self) -> None:
        psnr_db, mse = calculate_psnr(COVER_512, COVER_512, mode="L")
        self.assertEqual(mse, 0.0)
        self.assertEqual(psnr_db, float("inf"))
        self.assertAlmostEqual(calculate_ssim(COVER_512, COVER_512, mode="L"), 1.0, places=9)

    def test_known_constant_shift_psnr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "a.png"
            p2 = Path(tmp) / "b.png"
            Image.new("L", (32, 32), 100).save(p1)
            Image.new("L", (32, 32), 102).save(p2)
            psnr_db, mse = calculate_psnr(p1, p2, mode="L")
            self.assertAlmostEqual(mse, 4.0, places=6)
            self.assertAlmostEqual(psnr_db, 42.110203695399476, places=6)


class TestWatermarkingAlgorithms(unittest.TestCase):
    def test_lsb_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stego = Path(tmp) / "stego.png"
            ext = Path(tmp) / "ext.png"
            ref = embed_lsb(COVER_512, WATERMARK, stego)
            out = extract_lsb(stego, ext)
            self.assertEqual(compute_ber(ref, out), 0.0)
            self.assertAlmostEqual(compute_nc(ref, out), 1.0, places=6)
            psnr_db, _ = calculate_psnr(COVER_512, stego, mode="L")
            ssim_val = calculate_ssim(COVER_512, stego, mode="L")
            self.assertGreater(psnr_db, 48.0)
            self.assertGreater(ssim_val, 0.99)

    def test_dct_sequential_and_randomized_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            s_seq, e_seq = Path(tmp) / "seq_s.png", Path(tmp) / "seq_e.png"
            s_rnd, e_rnd = Path(tmp) / "rnd_s.png", Path(tmp) / "rnd_e.png"

            ref_seq = embed_dct_sequential(COVER_512, WATERMARK, s_seq)
            out_seq = extract_dct_sequential(s_seq, e_seq)
            self.assertEqual(compute_ber(ref_seq, out_seq), 0.0)

            ref_rnd = embed_dct_randomized(COVER_512, WATERMARK, s_rnd)
            out_rnd = extract_dct_randomized(s_rnd, e_rnd)
            self.assertEqual(compute_ber(ref_rnd, out_rnd), 0.0)

            for p in (s_seq, s_rnd):
                psnr_db, _ = calculate_psnr(COVER_512, p, mode="L")
                ssim_val = calculate_ssim(COVER_512, p, mode="L")
                self.assertGreater(psnr_db, 40.0)
                self.assertGreater(ssim_val, 0.97)

    def test_dwt_row_column_and_tiled_equivalence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            s_rc, e_rc = Path(tmp) / "rc_s.png", Path(tmp) / "rc_e.png"
            s_td, e_td = Path(tmp) / "td_s.png", Path(tmp) / "td_e.png"

            ref_rc = embed_dwt_row_column(COVER_512, WATERMARK, s_rc)
            out_rc = extract_dwt_row_column(COVER_512, s_rc, e_rc)

            ref_td = embed_dwt_tiled(COVER_512, WATERMARK, s_td)
            out_td = extract_dwt_tiled(COVER_512, s_td, e_td)

            # Bit-for-bit identical output pixels between row-column and tiled Haar DWT
            self.assertEqual(Image.open(s_rc).tobytes(), Image.open(s_td).tobytes())
            self.assertEqual(ref_rc, ref_td)
            self.assertEqual(out_rc, out_td)

            ber = compute_ber(ref_rc, out_rc)
            self.assertLess(ber, 0.01)
            psnr_db, _ = calculate_psnr(COVER_512, s_rc, mode="L")
            ssim_val = calculate_ssim(COVER_512, s_rc, mode="L")
            self.assertGreater(psnr_db, 42.0)
            self.assertGreater(ssim_val, 0.97)

    def test_svd_tiled_roundtrip_and_flat_tile_edges(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            s_svd, e_svd = Path(tmp) / "svd_s.png", Path(tmp) / "svd_e.png"
            ref = embed_svd_tiled(COVER_512, WATERMARK, s_svd)
            out = extract_svd_tiled(s_svd, e_svd)
            self.assertEqual(compute_ber(ref, out), 0.0)
            psnr_db, _ = calculate_psnr(COVER_512, s_svd, mode="L")
            ssim_val = calculate_ssim(COVER_512, s_svd, mode="L")
            self.assertGreater(psnr_db, 40.0)
            self.assertGreater(ssim_val, 0.97)

            # Synthetic edge test: 0, 128, and 255 flat 32x32 tiles in one 96x64 image
            syn_cov = Path(tmp) / "syn_cov.png"
            syn_wm = Path(tmp) / "syn_wm.png"
            syn_stg = Path(tmp) / "syn_stg.png"
            syn_ext = Path(tmp) / "syn_ext.png"
            cov_img = Image.new("L", (96, 64), 128)
            for y in range(32):
                for x in range(32):
                    cov_img.putpixel((x, y), 0)
                    cov_img.putpixel((64 + x, y), 255)
                    cov_img.putpixel((x, 32 + y), 0)
                    cov_img.putpixel((64 + x, 32 + y), 255)
            cov_img.save(syn_cov)

            # Top row bits = [0, 0, 0], bottom row bits = [1, 1, 1]
            wm_img = Image.new("L", (3, 2), 0)
            for x in range(3):
                wm_img.putpixel((x, 1), 255)
            wm_img.save(syn_wm)

            ref_syn = embed_svd_tiled(syn_cov, syn_wm, syn_stg)
            out_syn = extract_svd_tiled(syn_stg, syn_ext)
            self.assertEqual(compute_ber(ref_syn, out_syn), 0.0)


class TestCacheSimulator(unittest.TestCase):
    def test_simulator_cli_csv_rows(self) -> None:
        sim_bin = ROOT / "simulator" / "cache_sim"
        if not sim_bin.exists():
            subprocess.run(
                ["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-O2",
                 str(ROOT / "simulator" / "cache_sim.c"), "-o", str(sim_bin)],
                check=True,
            )
        proc = subprocess.run([str(sim_bin), "--csv"], check=True, capture_output=True, text=True)
        lines = proc.stdout.strip().splitlines()
        self.assertEqual(len(lines), 25)  # 1 header + 4 cache sizes * 6 workloads


if __name__ == "__main__":
    unittest.main()
