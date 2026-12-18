# Cache Locality in Image Watermarking Algorithms

Research project investigating how memory traversal schedules and cache locality affect the performance of spatial-domain and transform-domain image watermarking algorithms, accompanied by clean reference implementations in C11 and Python.

**Group 7 — Class SE2104 (CEA201)**
- Lam Hoang Thien Phuc (`SE210241`)
- Pham Minh Huy (`SE210098`)
- Nguyen Dinh Gia Hien (`SE200042`)

---

## Repository Structure

```text
.
├── algorithms/                  # Pure-Python (+ Pillow) watermarking modules
│   ├── common.py                # Image I/O, xorshift32 PRNG, BER & NC helpers
│   ├── lsb_raster.py            # Raster-scan LSB spatial watermarking
│   ├── dct_sequential.py        # Sequential 8x8 block DCT watermarking
│   ├── dct_randomized.py        # Fisher-Yates shuffled 8x8 block DCT watermarking
│   ├── dwt_row_column.py        # Explicit row-column 1-level Haar DWT watermarking
│   ├── dwt_tiled.py             # Tiled 32x32 Haar DWT watermarking (bit-exact w/ row-col)
│   └── svd_tiled.py             # Tiled 32x32 SVD blind QIM watermarking (power iteration)
├── assets/
│   ├── cover_512.png            # 512x512 grayscale test cover image
│   └── watermark.png            # Binary watermark logo
├── metrics/
│   ├── psnr.py                  # PSNR & MSE metric (grayscale and RGB)
│   └── ssim.py                  # Wang et al. (2004) SSIM via 2D integral images
├── simulator/
│   └── cache_sim.c              # Direct-mapped L1 cache trace simulator (4-32 KiB)
├── scripts/
│   ├── generate_charts.py       # SVG & PNG chart generator
│   └── run_experiments.py       # End-to-end cache + watermarking benchmark runner
├── results/
│   ├── cache_sim_results.csv    # Cache simulator metrics across 4, 8, 16, 32 KiB
│   ├── watermarking_metrics.csv # PSNR, SSIM, BER, NC for all 6 algorithms
│   ├── cache_miss_rate_16k.svg  # 16 KiB miss rate bar chart
│   └── cache_miss_rate_scaling.svg # 4-32 KiB capacity scaling chart
├── tests/
│   └── test_algorithms.py       # Unit & integration test suite
├── SE2104_G2_FinalReport_SU26/  # LaTeX source, compiled PDF, slides, and AI audit logs
├── Makefile
└── requirements.txt
```

---

## Quick Start

### Prerequisites
- `gcc` (C11)
- Python 3.10+ with `Pillow` (`pip install -r requirements.txt`)

### Build, Run Benchmarks, and Test
```bash
make build   # Compiles simulator/cache_sim with -std=c11 -Wall -Wextra -Werror -O2
make run     # Runs C cache simulator + all 6 watermarking pipelines + regenerates CSV/charts
make test    # Runs the unittest suite in tests/
```

### Individual CLI Usage
```bash
# Direct-mapped cache simulator (4, 8, 16, or 32 KiB; or --all / --csv)
./simulator/cache_sim 16
./simulator/cache_sim --all

# Example watermarking embed & extract
python3 -m algorithms.dwt_tiled embed assets/cover_512.png assets/watermark.png stego.png
python3 -m algorithms.dwt_tiled extract assets/cover_512.png stego.png extracted.png

# Evaluate PSNR and SSIM
python3 -m metrics.psnr assets/cover_512.png stego.png
python3 -m metrics.ssim assets/cover_512.png stego.png
```

---

## Key Experimental Results (`512x512` Grayscale, 4 B/pixel, 64 B Cache Line)

### 16 KiB Direct-Mapped Cache & Watermarking Quality

| Algorithm | Miss Rate | Hit Rate | Traffic (MiB) | Payload (bits) | PSNR (dB) | SSIM | BER (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raster LSB | 3.12% | 96.88% | 1.00 | 262,144 | 51.12 | 0.9972 | 0.00% |
| DCT 8x8 Sequential | 3.12% | 96.88% | 1.00 | 4,096 | 43.35 | 0.9774 | 0.00% |
| DCT 8x8 Randomized | 6.19% | 93.81% | 1.98 | 4,096 | 43.39 | 0.9775 | 0.00% |
| Row-column Haar-DWT | 54.54% | 45.46% | 34.91 | 65,536 | 51.66 | 0.9993 | 0.00% |
| Tiled 32x32 DWT | 2.01% | 97.99% | 2.57 | 65,536 | 51.66 | 0.9993 | 0.00% |
| Tile-SVD 32x32 | 1.68% | 98.32% | 2.69 | 256 | 46.84 | 0.9977 | 0.00% |

### Miss Rate Scaling Across Cache Capacities

![16 KiB Cache Miss Rate Comparison](results/cache_miss_rate_16k.svg)

![Cache Miss Rate Scaling 4-32 KiB](results/cache_miss_rate_scaling.svg)

Key observations:
1. **Capacity cliff in Tiled DWT**: The `32x32` tiled Haar DWT uses two 4 KiB scratch buffers (`8 KiB` working set). At `4 KiB`, they thrash in a direct-mapped cache (`39.89%` miss rate); at `8 KiB`+, the working set fits and the miss rate drops to `2.21%` (`2.01%` at 16 KiB) while producing **bit-for-bit identical** output to Row-column DWT (`54.54%`).
2. **Miss rate vs. total memory traffic**: `Tile-SVD` achieves the lowest miss rate (`1.68%` at 16 KiB) due to repeated sweeps inside each cached `32x32` tile, whereas `Raster LSB` and `DCT 8x8 Sequential` achieve the lowest total memory traffic (`1.00 MiB`).

---

## References
- I. J. Cox, J. Kilian, T. Leighton, and T. Shamoon, "Secure Spread Spectrum Watermarking for Multimedia," *IEEE Trans. Image Processing*, 1997.
- C. Chrysafis and A. Ortega, "Line-Based, Reduced Memory, Wavelet Image Compression," *IEEE Trans. Image Processing*, 2000.
- U. Drepper, "What Every Programmer Should Know About Memory," 2007.
- J. Dongarra et al., "The Singular Value Decomposition: Anatomy of Optimizing an Algorithm for Extreme Scale," *SIAM Review*, 2018.
