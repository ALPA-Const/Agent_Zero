# design_generator.py — Elite-level Design & Visual Generation
#
# Provides chart generation, diagram creation, image manipulation,
# SVG generation, and PDF assembly — all usable from agent tools
# without external API calls.

import base64
import io
import json
import math
import os
import textwrap
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageColor
from python.helpers.print_style import PrintStyle


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_WIDTH = 800
DEFAULT_HEIGHT = 600
DEFAULT_BG = "#FFFFFF"
DEFAULT_FG = "#333333"
DEFAULT_ACCENT = "#3498DB"

PALETTE = [
    "#3498DB", "#E74C3C", "#2ECC71", "#F39C12", "#9B59B6",
    "#1ABC9C", "#E67E22", "#34495E", "#16A085", "#C0392B",
]


# ---------------------------------------------------------------------------
# Utility — safe font loading
# ---------------------------------------------------------------------------
def _get_font(size: int = 14, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Try to load a TrueType font, fall back to the default bitmap font."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Image encoding helpers
# ---------------------------------------------------------------------------
def _image_to_base64(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _image_to_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _save_image(img: Image.Image, path: str) -> str:
    ext = path.rsplit(".", 1)[-1].upper() if "." in path else "PNG"
    fmt_map = {"JPG": "JPEG", "JPEG": "JPEG", "PNG": "PNG", "BMP": "BMP", "WEBP": "WEBP"}
    fmt = fmt_map.get(ext, "PNG")
    if fmt == "JPEG" and img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
    img.save(path, format=fmt)
    return path


# ---------------------------------------------------------------------------
# 1. Bar Chart
# ---------------------------------------------------------------------------
def generate_bar_chart(
    labels: list[str],
    values: list[float],
    title: str = "",
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    colors: list[str] | None = None,
    output_path: str | None = None,
) -> str:
    """Generate a bar chart image. Returns base64 PNG or writes to output_path."""
    img = Image.new("RGB", (width, height), DEFAULT_BG)
    draw = ImageDraw.Draw(img)
    font = _get_font(14)
    title_font = _get_font(20, bold=True)

    margin_top = 60 if title else 30
    margin_bottom = 60
    margin_left = 80
    margin_right = 30
    chart_w = width - margin_left - margin_right
    chart_h = height - margin_top - margin_bottom

    # Title
    if title:
        bbox = draw.textbbox((0, 0), title, font=title_font)
        tw = bbox[2] - bbox[0]
        draw.text(((width - tw) / 2, 15), title, fill=DEFAULT_FG, font=title_font)

    if not values:
        if output_path:
            return _save_image(img, output_path)
        return _image_to_base64(img)

    max_val = max(abs(v) for v in values) or 1
    bar_colors = colors or PALETTE
    n = len(values)
    bar_width = max(10, chart_w // (n * 2))
    spacing = (chart_w - bar_width * n) // (n + 1)

    # Y-axis labels
    for i in range(6):
        y_val = max_val * i / 5
        y_pos = margin_top + chart_h - int(chart_h * i / 5)
        draw.line([(margin_left, y_pos), (width - margin_right, y_pos)], fill="#EEEEEE", width=1)
        label = f"{y_val:.1f}" if max_val < 100 else f"{int(y_val)}"
        draw.text((5, y_pos - 8), label, fill="#888888", font=font)

    # Bars
    for i, (label, val) in enumerate(zip(labels, values)):
        bar_h = int(chart_h * abs(val) / max_val)
        x = margin_left + spacing + i * (bar_width + spacing)
        y = margin_top + chart_h - bar_h
        color = bar_colors[i % len(bar_colors)]
        draw.rectangle([x, y, x + bar_width, margin_top + chart_h], fill=color)

        # Value on top
        val_str = f"{val:.1f}" if abs(val) < 100 else f"{int(val)}"
        draw.text((x + 2, y - 18), val_str, fill=DEFAULT_FG, font=font)

        # Label below
        wrapped = textwrap.shorten(label, width=12, placeholder="…")
        draw.text((x, margin_top + chart_h + 5), wrapped, fill=DEFAULT_FG, font=font)

    if output_path:
        return _save_image(img, output_path)
    return _image_to_base64(img)


# ---------------------------------------------------------------------------
# 2. Line Chart
# ---------------------------------------------------------------------------
def generate_line_chart(
    datasets: list[dict[str, Any]],
    title: str = "",
    x_labels: list[str] | None = None,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    output_path: str | None = None,
) -> str:
    """
    Generate a line chart.

    datasets: list of {"label": str, "values": list[float], "color": str (optional)}
    """
    img = Image.new("RGB", (width, height), DEFAULT_BG)
    draw = ImageDraw.Draw(img)
    font = _get_font(12)
    title_font = _get_font(20, bold=True)

    margin_top = 60 if title else 30
    margin_bottom = 60
    margin_left = 80
    margin_right = 30
    chart_w = width - margin_left - margin_right
    chart_h = height - margin_top - margin_bottom

    if title:
        bbox = draw.textbbox((0, 0), title, font=title_font)
        tw = bbox[2] - bbox[0]
        draw.text(((width - tw) / 2, 15), title, fill=DEFAULT_FG, font=title_font)

    # Determine bounds
    all_vals = [v for ds in datasets for v in ds.get("values", [])]
    if not all_vals:
        if output_path:
            return _save_image(img, output_path)
        return _image_to_base64(img)

    min_val = min(all_vals)
    max_val = max(all_vals)
    val_range = (max_val - min_val) or 1
    max_points = max(len(ds.get("values", [])) for ds in datasets)

    # Grid lines
    for i in range(6):
        y_val = min_val + val_range * i / 5
        y_pos = margin_top + chart_h - int(chart_h * i / 5)
        draw.line([(margin_left, y_pos), (width - margin_right, y_pos)], fill="#EEEEEE", width=1)
        label = f"{y_val:.1f}" if val_range < 100 else f"{int(y_val)}"
        draw.text((5, y_pos - 8), label, fill="#888888", font=font)

    # X-axis labels
    if x_labels:
        for i, xl in enumerate(x_labels[:max_points]):
            x_pos = margin_left + int(chart_w * i / max(max_points - 1, 1))
            draw.text((x_pos, margin_top + chart_h + 5), textwrap.shorten(xl, 10, placeholder="…"), fill="#888888", font=font)

    # Draw lines
    for di, ds in enumerate(datasets):
        vals = ds.get("values", [])
        color = ds.get("color", PALETTE[di % len(PALETTE)])
        points = []
        for i, v in enumerate(vals):
            x = margin_left + int(chart_w * i / max(len(vals) - 1, 1))
            y = margin_top + chart_h - int(chart_h * (v - min_val) / val_range)
            points.append((x, y))

        # Lines
        for i in range(len(points) - 1):
            draw.line([points[i], points[i + 1]], fill=color, width=2)

        # Dots
        for px, py in points:
            draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=color)

    # Legend
    legend_y = margin_top + chart_h + 25
    legend_x = margin_left
    for di, ds in enumerate(datasets):
        color = ds.get("color", PALETTE[di % len(PALETTE)])
        label = ds.get("label", f"Series {di + 1}")
        draw.rectangle([legend_x, legend_y, legend_x + 12, legend_y + 12], fill=color)
        draw.text((legend_x + 16, legend_y - 1), label, fill=DEFAULT_FG, font=font)
        legend_x += len(label) * 8 + 30

    if output_path:
        return _save_image(img, output_path)
    return _image_to_base64(img)


# ---------------------------------------------------------------------------
# 3. Pie Chart
# ---------------------------------------------------------------------------
def generate_pie_chart(
    labels: list[str],
    values: list[float],
    title: str = "",
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    colors: list[str] | None = None,
    output_path: str | None = None,
) -> str:
    """Generate a pie chart. Returns base64 PNG or writes to output_path."""
    img = Image.new("RGB", (width, height), DEFAULT_BG)
    draw = ImageDraw.Draw(img)
    font = _get_font(13)
    title_font = _get_font(20, bold=True)

    if title:
        bbox = draw.textbbox((0, 0), title, font=title_font)
        tw = bbox[2] - bbox[0]
        draw.text(((width - tw) / 2, 10), title, fill=DEFAULT_FG, font=title_font)

    total = sum(values) or 1
    pie_colors = colors or PALETTE
    radius = min(width, height) // 3
    cx, cy = width // 2 - 60, height // 2 + 15

    start_angle = -90.0
    for i, (label, val) in enumerate(zip(labels, values)):
        sweep = 360.0 * val / total
        color = pie_colors[i % len(pie_colors)]
        draw.pieslice(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            start=start_angle, end=start_angle + sweep,
            fill=color, outline=DEFAULT_BG, width=2,
        )
        # Label line
        mid_angle = math.radians(start_angle + sweep / 2)
        lx = cx + int((radius + 20) * math.cos(mid_angle))
        ly = cy + int((radius + 20) * math.sin(mid_angle))
        pct = val / total * 100
        draw.text((lx, ly), f"{label} ({pct:.1f}%)", fill=DEFAULT_FG, font=font)
        start_angle += sweep

    if output_path:
        return _save_image(img, output_path)
    return _image_to_base64(img)


# ---------------------------------------------------------------------------
# 4. Flowchart / Block Diagram
# ---------------------------------------------------------------------------
def generate_flowchart(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    title: str = "",
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    output_path: str | None = None,
) -> str:
    """
    Generate a simple flowchart / block diagram.

    nodes: [{"id": str, "label": str, "x": int, "y": int, "color": str (opt), "shape": "rect"|"diamond"|"ellipse" (opt)}]
    edges: [{"from": str, "to": str, "label": str (opt)}]

    If x/y are not provided, nodes are laid out automatically in a vertical flow.
    """
    img = Image.new("RGB", (width, height), DEFAULT_BG)
    draw = ImageDraw.Draw(img)
    font = _get_font(13)
    title_font = _get_font(18, bold=True)

    if title:
        bbox = draw.textbbox((0, 0), title, font=title_font)
        tw = bbox[2] - bbox[0]
        draw.text(((width - tw) / 2, 10), title, fill=DEFAULT_FG, font=title_font)

    # Auto-layout if positions missing
    needs_layout = any("x" not in n or "y" not in n for n in nodes)
    if needs_layout:
        cols = max(1, int(math.ceil(math.sqrt(len(nodes)))))
        rows = max(1, math.ceil(len(nodes) / cols))
        cell_w = width // (cols + 1)
        cell_h = (height - 60) // (rows + 1)
        for idx, n in enumerate(nodes):
            r, c = divmod(idx, cols)
            n.setdefault("x", cell_w * (c + 1))
            n.setdefault("y", 60 + cell_h * (r + 1))

    node_map = {n["id"]: n for n in nodes}
    box_w, box_h = 120, 50

    # Draw edges first (under nodes)
    for edge in edges:
        src = node_map.get(edge["from"])
        dst = node_map.get(edge["to"])
        if not src or not dst:
            continue
        sx, sy = src["x"], src["y"]
        dx, dy = dst["x"], dst["y"]
        draw.line([(sx, sy), (dx, dy)], fill="#999999", width=2)
        # Arrowhead
        angle = math.atan2(dy - sy, dx - sx)
        ax = dx - int(15 * math.cos(angle))
        ay = dy - int(15 * math.sin(angle))
        a1x = ax - int(8 * math.cos(angle - 0.5))
        a1y = ay - int(8 * math.sin(angle - 0.5))
        a2x = ax - int(8 * math.cos(angle + 0.5))
        a2y = ay - int(8 * math.sin(angle + 0.5))
        draw.polygon([(dx, dy), (a1x, a1y), (a2x, a2y)], fill="#999999")
        # Edge label
        if edge.get("label"):
            mx, my = (sx + dx) // 2, (sy + dy) // 2
            draw.text((mx + 3, my - 10), edge["label"], fill="#666666", font=font)

    # Draw nodes
    for n in nodes:
        x, y = n["x"], n["y"]
        color = n.get("color", DEFAULT_ACCENT)
        shape = n.get("shape", "rect")
        label = n.get("label", n["id"])

        if shape == "diamond":
            pts = [(x, y - box_h // 2), (x + box_w // 2, y), (x, y + box_h // 2), (x - box_w // 2, y)]
            draw.polygon(pts, fill=color, outline="#333333", width=2)
        elif shape == "ellipse":
            draw.ellipse([x - box_w // 2, y - box_h // 2, x + box_w // 2, y + box_h // 2], fill=color, outline="#333333", width=2)
        else:
            draw.rounded_rectangle([x - box_w // 2, y - box_h // 2, x + box_w // 2, y + box_h // 2], radius=8, fill=color, outline="#333333", width=2)

        # Center label
        wrapped = textwrap.shorten(label, width=16, placeholder="…")
        bbox = draw.textbbox((0, 0), wrapped, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((x - tw // 2, y - th // 2), wrapped, fill="#FFFFFF", font=font)

    if output_path:
        return _save_image(img, output_path)
    return _image_to_base64(img)


# ---------------------------------------------------------------------------
# 5. Table / Grid Image
# ---------------------------------------------------------------------------
def generate_table_image(
    headers: list[str],
    rows: list[list[str]],
    title: str = "",
    width: int | None = None,
    output_path: str | None = None,
) -> str:
    """Render a data table as an image. Returns base64 PNG or writes to file."""
    font = _get_font(14)
    header_font = _get_font(14, bold=True)
    title_font = _get_font(18, bold=True)
    row_height = 30
    col_count = len(headers)

    # Compute column widths
    col_widths = []
    for ci in range(col_count):
        max_text = headers[ci]
        for row in rows:
            if ci < len(row) and len(row[ci]) > len(max_text):
                max_text = row[ci]
        bbox = font.getbbox(max_text + "  ")
        col_widths.append(max(bbox[2] - bbox[0], 60) + 20)

    table_w = sum(col_widths)
    img_w = max(width or table_w + 40, table_w + 40)
    title_h = 40 if title else 10
    img_h = title_h + row_height * (len(rows) + 1) + 20

    img = Image.new("RGB", (img_w, img_h), DEFAULT_BG)
    draw = ImageDraw.Draw(img)

    if title:
        bbox = draw.textbbox((0, 0), title, font=title_font)
        tw = bbox[2] - bbox[0]
        draw.text(((img_w - tw) / 2, 8), title, fill=DEFAULT_FG, font=title_font)

    x_off = 20
    y = title_h

    # Header row
    draw.rectangle([x_off, y, x_off + table_w, y + row_height], fill="#34495E")
    cx = x_off
    for ci, hdr in enumerate(headers):
        draw.text((cx + 8, y + 6), hdr, fill="#FFFFFF", font=header_font)
        cx += col_widths[ci]

    # Data rows
    for ri, row in enumerate(rows):
        y += row_height
        bg = "#F9F9F9" if ri % 2 == 0 else DEFAULT_BG
        draw.rectangle([x_off, y, x_off + table_w, y + row_height], fill=bg)
        cx = x_off
        for ci in range(col_count):
            val = row[ci] if ci < len(row) else ""
            draw.text((cx + 8, y + 6), textwrap.shorten(val, 30, placeholder="…"), fill=DEFAULT_FG, font=font)
            cx += col_widths[ci]

    # Grid lines
    cx = x_off
    for cw in col_widths:
        cx += cw
        draw.line([(cx, title_h), (cx, y + row_height)], fill="#CCCCCC", width=1)

    for ry in range(len(rows) + 2):
        ly = title_h + ry * row_height
        draw.line([(x_off, ly), (x_off + table_w, ly)], fill="#CCCCCC", width=1)

    if output_path:
        return _save_image(img, output_path)
    return _image_to_base64(img)


# ---------------------------------------------------------------------------
# 6. Badge / Banner Generator
# ---------------------------------------------------------------------------
def generate_banner(
    text: str,
    subtitle: str = "",
    width: int = 800,
    height: int = 200,
    bg_color: str = "#2C3E50",
    text_color: str = "#FFFFFF",
    output_path: str | None = None,
) -> str:
    """Generate a styled banner / header image."""
    img = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(img)
    main_font = _get_font(36, bold=True)
    sub_font = _get_font(18)

    # Center main text
    bbox = draw.textbbox((0, 0), text, font=main_font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    y_off = (height - th) // 2 - (15 if subtitle else 0)
    draw.text(((width - tw) // 2, y_off), text, fill=text_color, font=main_font)

    if subtitle:
        bbox2 = draw.textbbox((0, 0), subtitle, font=sub_font)
        stw = bbox2[2] - bbox2[0]
        draw.text(((width - stw) // 2, y_off + th + 10), subtitle, fill=text_color, font=sub_font)

    if output_path:
        return _save_image(img, output_path)
    return _image_to_base64(img)


# ---------------------------------------------------------------------------
# 7. Image manipulation helpers
# ---------------------------------------------------------------------------
def resize_image(
    input_path: str,
    output_path: str,
    width: int | None = None,
    height: int | None = None,
    maintain_aspect: bool = True,
) -> str:
    """Resize an image. If only one dimension given, the other is computed to keep aspect ratio."""
    img = Image.open(input_path)
    orig_w, orig_h = img.size

    if width and height and not maintain_aspect:
        new_size = (width, height)
    elif width and not height:
        ratio = width / orig_w
        new_size = (width, int(orig_h * ratio))
    elif height and not width:
        ratio = height / orig_h
        new_size = (int(orig_w * ratio), height)
    elif width and height:
        ratio = min(width / orig_w, height / orig_h)
        new_size = (int(orig_w * ratio), int(orig_h * ratio))
    else:
        new_size = (orig_w, orig_h)

    resized = img.resize(new_size, Image.Resampling.LANCZOS)
    return _save_image(resized, output_path)


def crop_image(
    input_path: str,
    output_path: str,
    left: int, top: int, right: int, bottom: int,
) -> str:
    """Crop an image to the specified bounding box."""
    img = Image.open(input_path)
    cropped = img.crop((left, top, right, bottom))
    return _save_image(cropped, output_path)


def add_text_overlay(
    input_path: str,
    output_path: str,
    text: str,
    position: tuple[int, int] = (10, 10),
    font_size: int = 24,
    color: str = "#FFFFFF",
    bg_color: str | None = None,
) -> str:
    """Add text overlay to an existing image."""
    img = Image.open(input_path).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _get_font(font_size, bold=True)

    if bg_color:
        bbox = draw.textbbox(position, text, font=font)
        padding = 6
        draw.rectangle(
            [bbox[0] - padding, bbox[1] - padding, bbox[2] + padding, bbox[3] + padding],
            fill=bg_color,
        )

    draw.text(position, text, fill=color, font=font)
    result = Image.alpha_composite(img, overlay).convert("RGB")
    return _save_image(result, output_path)


def apply_filter(
    input_path: str,
    output_path: str,
    filter_name: str = "blur",
    intensity: float = 2.0,
) -> str:
    """Apply a filter to an image. Supported: blur, sharpen, contour, emboss, grayscale, sepia."""
    img = Image.open(input_path)

    if filter_name == "blur":
        img = img.filter(ImageFilter.GaussianBlur(radius=intensity))
    elif filter_name == "sharpen":
        img = img.filter(ImageFilter.SHARPEN)
    elif filter_name == "contour":
        img = img.filter(ImageFilter.CONTOUR)
    elif filter_name == "emboss":
        img = img.filter(ImageFilter.EMBOSS)
    elif filter_name == "grayscale":
        img = img.convert("L").convert("RGB")
    elif filter_name == "sepia":
        gray = img.convert("L")
        sepia = Image.merge("RGB", (
            gray.point(lambda x: min(255, int(x * 1.2))),
            gray.point(lambda x: min(255, int(x * 1.0))),
            gray.point(lambda x: min(255, int(x * 0.8))),
        ))
        img = sepia
    else:
        PrintStyle.warning(f"Unknown filter '{filter_name}', returning original.")

    return _save_image(img, output_path)


def composite_images(
    base_path: str,
    overlay_path: str,
    output_path: str,
    position: tuple[int, int] = (0, 0),
    opacity: float = 1.0,
) -> str:
    """Composite an overlay image on top of a base image."""
    base = Image.open(base_path).convert("RGBA")
    overlay = Image.open(overlay_path).convert("RGBA")

    if opacity < 1.0:
        alpha = overlay.split()[3]
        alpha = alpha.point(lambda p: int(p * opacity))
        overlay.putalpha(alpha)

    base.paste(overlay, position, overlay)
    return _save_image(base.convert("RGB"), output_path)


# ---------------------------------------------------------------------------
# 8. SVG Generation (text-based, no external deps)
# ---------------------------------------------------------------------------
def generate_svg_chart(
    chart_type: str,
    labels: list[str],
    values: list[float],
    title: str = "",
    width: int = 600,
    height: int = 400,
    output_path: str | None = None,
) -> str:
    """
    Generate a simple SVG chart.

    chart_type: "bar" or "pie"
    Returns SVG string, or writes to output_path.
    """
    colors = PALETTE

    if chart_type == "pie":
        svg = _svg_pie(labels, values, title, width, height, colors)
    else:
        svg = _svg_bar(labels, values, title, width, height, colors)

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(svg)
        return output_path
    return svg


def _svg_bar(labels, values, title, w, h, colors):
    max_val = max(values) if values else 1
    n = len(values)
    margin = 60
    bar_area_w = w - margin * 2
    bar_w = max(10, bar_area_w // (n * 2))
    spacing = (bar_area_w - bar_w * n) // (n + 1)
    chart_h = h - 120

    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">']
    lines.append(f'<rect width="{w}" height="{h}" fill="white"/>')
    if title:
        lines.append(f'<text x="{w//2}" y="30" text-anchor="middle" font-size="18" font-weight="bold" fill="#333">{_svg_escape(title)}</text>')

    for i, (label, val) in enumerate(zip(labels, values)):
        bar_h = int(chart_h * val / max_val) if max_val else 0
        x = margin + spacing + i * (bar_w + spacing)
        y = 50 + chart_h - bar_h
        c = colors[i % len(colors)]
        lines.append(f'<rect x="{x}" y="{y}" width="{bar_w}" height="{bar_h}" fill="{c}" rx="3"/>')
        lines.append(f'<text x="{x + bar_w//2}" y="{y - 5}" text-anchor="middle" font-size="11" fill="#333">{val}</text>')
        lines.append(f'<text x="{x + bar_w//2}" y="{h - 20}" text-anchor="middle" font-size="11" fill="#666">{_svg_escape(label[:12])}</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def _svg_pie(labels, values, title, w, h, colors):
    total = sum(values) or 1
    cx, cy, r = w // 2, h // 2 + 10, min(w, h) // 3

    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">']
    lines.append(f'<rect width="{w}" height="{h}" fill="white"/>')
    if title:
        lines.append(f'<text x="{w//2}" y="25" text-anchor="middle" font-size="18" font-weight="bold" fill="#333">{_svg_escape(title)}</text>')

    start = -90
    for i, (label, val) in enumerate(zip(labels, values)):
        sweep = 360 * val / total
        end = start + sweep
        large = 1 if sweep > 180 else 0
        sr = math.radians(start)
        er = math.radians(end)
        x1 = cx + r * math.cos(sr)
        y1 = cy + r * math.sin(sr)
        x2 = cx + r * math.cos(er)
        y2 = cy + r * math.sin(er)
        c = colors[i % len(colors)]
        lines.append(f'<path d="M{cx},{cy} L{x1:.1f},{y1:.1f} A{r},{r} 0 {large},1 {x2:.1f},{y2:.1f} Z" fill="{c}" stroke="white" stroke-width="2"/>')
        # Label
        mid = math.radians(start + sweep / 2)
        lx = cx + (r + 25) * math.cos(mid)
        ly = cy + (r + 25) * math.sin(mid)
        pct = val / total * 100
        lines.append(f'<text x="{lx:.0f}" y="{ly:.0f}" text-anchor="middle" font-size="11" fill="#333">{_svg_escape(label)} ({pct:.1f}%)</text>')
        start = end

    lines.append("</svg>")
    return "\n".join(lines)


def _svg_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


# ---------------------------------------------------------------------------
# 9. Wireframe / UI mockup
# ---------------------------------------------------------------------------
def generate_wireframe(
    elements: list[dict[str, Any]],
    title: str = "",
    width: int = 400,
    height: int = 700,
    output_path: str | None = None,
) -> str:
    """
    Generate a simple UI wireframe / mockup.

    elements: [{"type": "header"|"text"|"button"|"input"|"image"|"nav", "label": str, "x": int, "y": int, "w": int, "h": int}]
    All coordinates optional — auto-stacked if omitted.
    """
    img = Image.new("RGB", (width, height), "#F5F5F5")
    draw = ImageDraw.Draw(img)
    font = _get_font(13)
    header_font = _get_font(16, bold=True)

    # Phone-style frame
    draw.rounded_rectangle([5, 5, width - 5, height - 5], radius=20, outline="#CCCCCC", width=2)

    # Status bar
    draw.rectangle([10, 10, width - 10, 35], fill="#333333")
    draw.text((20, 14), "9:41", fill="#FFFFFF", font=font)

    if title:
        draw.rectangle([10, 35, width - 10, 65], fill="#FFFFFF")
        draw.text((20, 42), title, fill="#333333", font=header_font)

    # Auto-layout
    y_cursor = 75
    for elem in elements:
        etype = elem.get("type", "text")
        label = elem.get("label", "")
        ex = elem.get("x", 20)
        ey = elem.get("y", y_cursor)
        ew = elem.get("w", width - 40)
        eh = elem.get("h", 40)

        if etype == "header":
            draw.text((ex, ey), label, fill="#333333", font=header_font)
            y_cursor = ey + eh
        elif etype == "text":
            draw.text((ex, ey), label, fill="#666666", font=font)
            y_cursor = ey + max(eh, 25)
        elif etype == "button":
            draw.rounded_rectangle([ex, ey, ex + ew, ey + eh], radius=6, fill=DEFAULT_ACCENT)
            bbox = draw.textbbox((0, 0), label, font=font)
            tw = bbox[2] - bbox[0]
            draw.text((ex + (ew - tw) // 2, ey + 10), label, fill="#FFFFFF", font=font)
            y_cursor = ey + eh + 10
        elif etype == "input":
            draw.rounded_rectangle([ex, ey, ex + ew, ey + eh], radius=4, fill="#FFFFFF", outline="#CCCCCC", width=1)
            draw.text((ex + 8, ey + 10), label or "Enter text...", fill="#AAAAAA", font=font)
            y_cursor = ey + eh + 10
        elif etype == "image":
            draw.rectangle([ex, ey, ex + ew, ey + eh], fill="#EEEEEE", outline="#CCCCCC")
            draw.line([(ex, ey), (ex + ew, ey + eh)], fill="#CCCCCC")
            draw.line([(ex + ew, ey), (ex, ey + eh)], fill="#CCCCCC")
            draw.text((ex + ew // 2 - 20, ey + eh // 2 - 8), label or "Image", fill="#AAAAAA", font=font)
            y_cursor = ey + eh + 10
        elif etype == "nav":
            draw.rectangle([10, height - 60, width - 10, height - 10], fill="#FFFFFF", outline="#EEEEEE")
            items = label.split(",") if label else ["Home", "Search", "Profile"]
            iw = (width - 20) // len(items)
            for ni, item in enumerate(items):
                draw.text((15 + ni * iw + iw // 2 - 15, height - 45), item.strip(), fill="#888888", font=font)
            y_cursor = ey + eh + 10
        else:
            draw.text((ex, ey), label, fill="#666666", font=font)
            y_cursor = ey + eh

    if output_path:
        return _save_image(img, output_path)
    return _image_to_base64(img)


# ---------------------------------------------------------------------------
# 10. Color palette generator
# ---------------------------------------------------------------------------
def generate_color_palette(
    colors: list[str],
    labels: list[str] | None = None,
    width: int = 600,
    height: int = 150,
    output_path: str | None = None,
) -> str:
    """Generate a color palette swatch image."""
    img = Image.new("RGB", (width, height), DEFAULT_BG)
    draw = ImageDraw.Draw(img)
    font = _get_font(11)

    n = len(colors)
    if n == 0:
        if output_path:
            return _save_image(img, output_path)
        return _image_to_base64(img)

    swatch_w = (width - 20) // n
    for i, color in enumerate(colors):
        x = 10 + i * swatch_w
        try:
            draw.rectangle([x, 10, x + swatch_w - 4, height - 40], fill=color, outline="#CCCCCC")
        except Exception:
            draw.rectangle([x, 10, x + swatch_w - 4, height - 40], fill="#CCCCCC")
        label = (labels[i] if labels and i < len(labels) else color).upper()
        draw.text((x + 4, height - 30), label[:10], fill=DEFAULT_FG, font=font)

    if output_path:
        return _save_image(img, output_path)
    return _image_to_base64(img)
