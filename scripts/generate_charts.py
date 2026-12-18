"""Generate SVG and PNG charts from results/cache_sim_results.csv."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont

WORKLOAD_ORDER = [
    ("Raster LSB", "Raster LSB", "#2b5c8f"),
    ("DCT 8x8 Sequential", "DCT 8x8 Seq", "#4e79a7"),
    ("DCT 8x8 Randomized", "DCT 8x8 Rand", "#f28e2b"),
    ("Row-column Haar-DWT", "Row-Col DWT", "#e15759"),
    ("Tiled 32x32 DWT", "Tiled 32x32 DWT", "#59a14f"),
    ("Tile-SVD 32x32", "Tile-SVD 32x32", "#76b7b2"),
]

CACHE_SIZES = [4, 8, 16, 32]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/adwaita-sans-fonts/AdwaitaSans-Bold.ttf",
            "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/adwaita-sans-fonts/AdwaitaSans-Regular.ttf",
            "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default(size=size)


def load_cache_csv(csv_path: Path) -> Dict[Tuple[int, str], float]:
    data: Dict[Tuple[int, str], float] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            data[(int(row["cache_kib"]), row["workload"])] = float(row["miss_rate_percent"])
    return data


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: str = "#1a1a1a",
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text((x - tw / 2.0, y - th / 2.0), text, font=font, fill=fill)


def _draw_right_text(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: str = "#333333",
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text((x - tw, y - th / 2.0), text, font=font, fill=fill)


def generate_16k_bar_chart(
    data: Dict[Tuple[int, str], float], svg_path: Path, png_path: Path
) -> None:
    w, h = 1200, 700
    left, right, top, bottom = 105, 1140, 105, 585
    y_max = 60.0

    # --- SVG ---
    svg_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w / 2:.0f}" y="44" font-family="Arial, sans-serif" font-size="26" font-weight="bold" text-anchor="middle" fill="#1a1a1a">Cache Miss Rate Comparison at 16 KiB Direct-Mapped Cache</text>',
        f'<text x="{w / 2:.0f}" y="72" font-family="Arial, sans-serif" font-size="16" text-anchor="middle" fill="#555555">512 x 512 grayscale image, 4-byte elements, 64-byte cache lines</text>',
    ]
    for tick in range(0, 61, 10):
        yy = bottom - (tick / y_max) * (bottom - top)
        svg_lines.append(
            f'<line x1="{left}" y1="{yy:.1f}" x2="{right}" y2="{yy:.1f}" stroke="#e2e6ea" stroke-width="1.2"/>'
        )
        svg_lines.append(
            f'<text x="{left - 14}" y="{yy + 5:.1f}" font-family="Arial, sans-serif" font-size="15" text-anchor="end" fill="#333333">{tick}%</text>'
        )

    svg_lines.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#222222" stroke-width="2"/>')
    svg_lines.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#222222" stroke-width="2"/>')
    svg_lines.append(
        f'<text x="34" y="{(top + bottom) / 2:.1f}" font-family="Arial, sans-serif" font-size="17" font-weight="bold" text-anchor="middle" transform="rotate(-90 34 {(top + bottom) / 2:.1f})" fill="#1a1a1a">Cache Miss Rate (%)</text>'
    )

    slot_w = (right - left) / len(WORKLOAD_ORDER)
    bar_w = slot_w * 0.56

    # --- PNG ---
    img = Image.new("RGB", (w, h), "#ffffff")
    draw = ImageDraw.Draw(img)
    font_title = _load_font(26, bold=True)
    font_sub = _load_font(16, bold=False)
    font_axis = _load_font(15, bold=False)
    font_val = _load_font(16, bold=True)

    _draw_centered_text(draw, w / 2, 36, "Cache Miss Rate Comparison at 16 KiB Direct-Mapped Cache", font_title)
    _draw_centered_text(draw, w / 2, 68, "512 x 512 grayscale image, 4-byte elements, 64-byte cache lines", font_sub, fill="#555555")

    for tick in range(0, 61, 10):
        yy = bottom - (tick / y_max) * (bottom - top)
        draw.line([(left, yy), (right, yy)], fill="#e2e6ea", width=1)
        _draw_right_text(draw, left - 14, yy, f"{tick}%", font_axis)

    draw.line([(left, bottom), (right, bottom)], fill="#222222", width=2)
    draw.line([(left, top), (left, bottom)], fill="#222222", width=2)

    for idx, (full_name, short_name, color) in enumerate(WORKLOAD_ORDER):
        val = data[(16, full_name)]
        cx = left + (idx + 0.5) * slot_w
        bx0 = cx - bar_w / 2.0
        bx1 = cx + bar_w / 2.0
        bar_h = (val / y_max) * (bottom - top)
        by0 = bottom - bar_h

        # SVG bar + labels
        svg_lines.append(
            f'<rect x="{bx0:.1f}" y="{by0:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="3" fill="{color}"/>'
        )
        svg_lines.append(
            f'<text x="{cx:.1f}" y="{by0 - 10:.1f}" font-family="Arial, sans-serif" font-size="16" font-weight="bold" text-anchor="middle" fill="#1a1a1a">{val:.2f}%</text>'
        )
        svg_lines.append(
            f'<text x="{cx:.1f}" y="{bottom + 28}" font-family="Arial, sans-serif" font-size="15" text-anchor="middle" fill="#1a1a1a">{short_name}</text>'
        )

        # PNG bar + labels
        draw.rectangle([bx0, by0, bx1, bottom], fill=color)
        _draw_centered_text(draw, cx, by0 - 14, f"{val:.2f}%", font_val)
        _draw_centered_text(draw, cx, bottom + 24, short_name, font_axis)

    svg_lines.append(
        f'<text x="{w / 2:.0f}" y="{h - 24}" font-family="Arial, sans-serif" font-size="15" text-anchor="middle" fill="#555555">Lower miss rate indicates stronger cache locality (Tile-SVD = 1.68%, Tiled DWT = 2.01% vs Row-Col DWT = 54.54%).</text>'
    )
    svg_lines.append("</svg>")
    svg_path.write_text("\n".join(svg_lines) + "\n", encoding="utf-8")

    _draw_centered_text(
        draw,
        w / 2,
        h - 32,
        "Lower miss rate indicates stronger cache locality (Row-Col DWT 54.54% -> Tiled DWT 2.01%).",
        font_sub,
        fill="#555555",
    )
    img.save(png_path)


def generate_scaling_chart(
    data: Dict[Tuple[int, str], float], svg_path: Path, png_path: Path
) -> None:
    w, h = 1200, 720
    left, right, top, bottom = 105, 920, 105, 600
    y_max = 60.0
    xs = [left + i * (right - left) / (len(CACHE_SIZES) - 1) for i in range(len(CACHE_SIZES))]

    svg_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w / 2:.0f}" y="42" font-family="Arial, sans-serif" font-size="25" font-weight="bold" text-anchor="middle" fill="#1a1a1a">Cache Miss Rate Scaling Across L1 Cache Capacities (4-32 KiB)</text>',
        f'<text x="{w / 2:.0f}" y="70" font-family="Arial, sans-serif" font-size="16" text-anchor="middle" fill="#555555">Direct-mapped cache, 512 x 512 grayscale image, 64-byte lines</text>',
    ]

    img = Image.new("RGB", (w, h), "#ffffff")
    draw = ImageDraw.Draw(img)
    font_title = _load_font(25, bold=True)
    font_sub = _load_font(16, bold=False)
    font_axis = _load_font(15, bold=False)
    font_legend = _load_font(15, bold=True)

    _draw_centered_text(draw, w / 2, 36, "Cache Miss Rate Scaling Across L1 Cache Capacities (4-32 KiB)", font_title)
    _draw_centered_text(draw, w / 2, 66, "Direct-mapped cache, 512 x 512 grayscale image, 64-byte lines", font_sub, fill="#555555")

    for tick in range(0, 61, 10):
        yy = bottom - (tick / y_max) * (bottom - top)
        svg_lines.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{right}" y2="{yy:.1f}" stroke="#e2e6ea" stroke-width="1.2"/>')
        svg_lines.append(f'<text x="{left - 14}" y="{yy + 5:.1f}" font-family="Arial, sans-serif" font-size="15" text-anchor="end" fill="#333333">{tick}%</text>')
        draw.line([(left, yy), (right, yy)], fill="#e2e6ea", width=1)
        _draw_right_text(draw, left - 14, yy, f"{tick}%", font_axis)

    for i, kib in enumerate(CACHE_SIZES):
        xx = xs[i]
        svg_lines.append(f'<line x1="{xx:.1f}" y1="{top}" x2="{xx:.1f}" y2="{bottom}" stroke="#f0f2f5" stroke-width="1.2"/>')
        svg_lines.append(f'<text x="{xx:.1f}" y="{bottom + 28}" font-family="Arial, sans-serif" font-size="15" text-anchor="middle" fill="#1a1a1a">{kib} KiB</text>')
        draw.line([(xx, top), (xx, bottom)], fill="#f0f2f5", width=1)
        _draw_centered_text(draw, xx, bottom + 24, f"{kib} KiB", font_axis)

    svg_lines.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#222222" stroke-width="2"/>')
    svg_lines.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#222222" stroke-width="2"/>')
    draw.line([(left, bottom), (right, bottom)], fill="#222222", width=2)
    draw.line([(left, top), (left, bottom)], fill="#222222", width=2)

    svg_lines.append(
        f'<text x="34" y="{(top + bottom) / 2:.1f}" font-family="Arial, sans-serif" font-size="17" font-weight="bold" text-anchor="middle" transform="rotate(-90 34 {(top + bottom) / 2:.1f})" fill="#1a1a1a">Cache Miss Rate (%)</text>'
    )
    svg_lines.append(
        f'<text x="{(left + right) / 2:.1f}" y="{bottom + 58}" font-family="Arial, sans-serif" font-size="16" font-weight="bold" text-anchor="middle" fill="#1a1a1a">Cache Capacity</text>'
    )
    _draw_centered_text(draw, (left + right) / 2.0, bottom + 56, "Cache Capacity", font_legend)

    # Plot series + legend
    leg_x = right + 28
    leg_y_start = top + 30
    for idx, (full_name, short_name, color) in enumerate(WORKLOAD_ORDER):
        pts: List[Tuple[float, float]] = []
        for i, kib in enumerate(CACHE_SIZES):
            val = data[(kib, full_name)]
            yy = bottom - (val / y_max) * (bottom - top)
            pts.append((xs[i], yy))

        pts_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
        svg_lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="3.2" points="{pts_str}"/>')
        draw.line(pts, fill=color, width=3)

        for px, py in pts:
            svg_lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="{color}" stroke="#ffffff" stroke-width="1.5"/>')
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=color, outline="#ffffff", width=1)

        ly = leg_y_start + idx * 42
        svg_lines.append(f'<line x1="{leg_x}" y1="{ly}" x2="{leg_x + 30}" y2="{ly}" stroke="{color}" stroke-width="3.5"/>')
        svg_lines.append(f'<circle cx="{leg_x + 15}" cy="{ly}" r="5" fill="{color}"/>')
        svg_lines.append(f'<text x="{leg_x + 40}" y="{ly + 5}" font-family="Arial, sans-serif" font-size="15" fill="#1a1a1a">{short_name}</text>')

        draw.line([(leg_x, ly), (leg_x + 30, ly)], fill=color, width=4)
        draw.ellipse([leg_x + 10, ly - 5, leg_x + 20, ly + 5], fill=color)
        draw.text((leg_x + 40, ly - 9), short_name, font=font_axis, fill="#1a1a1a")

    svg_lines.append("</svg>")
    svg_path.write_text("\n".join(svg_lines) + "\n", encoding="utf-8")
    img.save(png_path)


def generate_all_charts(root: Path | None = None) -> None:
    base = root or Path(__file__).resolve().parent.parent
    csv_path = base / "results" / "cache_sim_results.csv"
    data = load_cache_csv(csv_path)

    res_dir = base / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    report_dir = base / "SE2104_G2_FinalReport_SU26" / "others"

    svg_16k = res_dir / "cache_miss_rate_16k.svg"
    png_16k = res_dir / "cache_miss_rate_16k.png"
    generate_16k_bar_chart(data, svg_16k, png_16k)

    svg_scale = res_dir / "cache_miss_rate_scaling.svg"
    png_scale = res_dir / "cache_miss_rate_scaling.png"
    generate_scaling_chart(data, svg_scale, png_scale)

    if report_dir.exists():
        shutil.copy2(png_16k, report_dir / "cache_miss_rate_16k.png")
        shutil.copy2(png_scale, report_dir / "cache_miss_rate_scaling.png")


if __name__ == "__main__":
    generate_all_charts()
