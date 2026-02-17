"""Tests for python/helpers/design_generator.py"""

import base64
import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python.helpers import design_generator as dg


# ---------------------------------------------------------------------------
# Bar Chart
# ---------------------------------------------------------------------------
class TestBarChart:
    def test_returns_base64_png(self):
        result = dg.generate_bar_chart(["A", "B", "C"], [10, 20, 30])
        # Should be valid base64
        decoded = base64.b64decode(result)
        assert decoded[:4] == b"\x89PNG"

    def test_with_title(self):
        result = dg.generate_bar_chart(["X"], [5], title="Test Chart")
        assert len(result) > 100

    def test_empty_values(self):
        result = dg.generate_bar_chart([], [])
        decoded = base64.b64decode(result)
        assert decoded[:4] == b"\x89PNG"

    def test_output_to_file(self, tmp_path):
        out = str(tmp_path / "chart.png")
        result = dg.generate_bar_chart(["A", "B"], [10, 20], output_path=out)
        assert result == out
        assert os.path.isfile(out)
        assert os.path.getsize(out) > 0


# ---------------------------------------------------------------------------
# Line Chart
# ---------------------------------------------------------------------------
class TestLineChart:
    def test_single_dataset(self):
        result = dg.generate_line_chart(
            [{"label": "Series 1", "values": [1, 3, 2, 5, 4]}]
        )
        decoded = base64.b64decode(result)
        assert decoded[:4] == b"\x89PNG"

    def test_multiple_datasets(self):
        result = dg.generate_line_chart([
            {"label": "A", "values": [1, 2, 3]},
            {"label": "B", "values": [3, 2, 1], "color": "#FF0000"},
        ], title="Multi-line", x_labels=["Jan", "Feb", "Mar"])
        assert len(result) > 100

    def test_empty_datasets(self):
        result = dg.generate_line_chart([])
        assert len(result) > 0


# ---------------------------------------------------------------------------
# Pie Chart
# ---------------------------------------------------------------------------
class TestPieChart:
    def test_basic_pie(self):
        result = dg.generate_pie_chart(["A", "B", "C"], [30, 50, 20])
        decoded = base64.b64decode(result)
        assert decoded[:4] == b"\x89PNG"

    def test_pie_with_title(self):
        result = dg.generate_pie_chart(["X", "Y"], [60, 40], title="Split")
        assert len(result) > 100

    def test_output_to_file(self, tmp_path):
        out = str(tmp_path / "pie.png")
        result = dg.generate_pie_chart(["A"], [100], output_path=out)
        assert os.path.isfile(out)


# ---------------------------------------------------------------------------
# Flowchart
# ---------------------------------------------------------------------------
class TestFlowchart:
    def test_auto_layout(self):
        nodes = [
            {"id": "start", "label": "Start", "shape": "ellipse"},
            {"id": "process", "label": "Process"},
            {"id": "end", "label": "End", "shape": "ellipse"},
        ]
        edges = [
            {"from": "start", "to": "process"},
            {"from": "process", "to": "end"},
        ]
        result = dg.generate_flowchart(nodes, edges, title="Flow")
        decoded = base64.b64decode(result)
        assert decoded[:4] == b"\x89PNG"

    def test_manual_positions(self):
        nodes = [
            {"id": "a", "label": "A", "x": 200, "y": 100},
            {"id": "b", "label": "B", "x": 200, "y": 300, "shape": "diamond"},
        ]
        edges = [{"from": "a", "to": "b", "label": "yes"}]
        result = dg.generate_flowchart(nodes, edges)
        assert len(result) > 100


# ---------------------------------------------------------------------------
# Table Image
# ---------------------------------------------------------------------------
class TestTableImage:
    def test_basic_table(self):
        result = dg.generate_table_image(
            ["Name", "Score", "Grade"],
            [["Alice", "95", "A"], ["Bob", "82", "B"]],
            title="Results",
        )
        decoded = base64.b64decode(result)
        assert decoded[:4] == b"\x89PNG"

    def test_output_to_file(self, tmp_path):
        out = str(tmp_path / "table.png")
        dg.generate_table_image(["H"], [["R"]], output_path=out)
        assert os.path.isfile(out)


# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------
class TestBanner:
    def test_basic_banner(self):
        result = dg.generate_banner("Hello World", subtitle="A test banner")
        decoded = base64.b64decode(result)
        assert decoded[:4] == b"\x89PNG"


# ---------------------------------------------------------------------------
# Image Manipulation
# ---------------------------------------------------------------------------
class TestImageManipulation:
    def test_resize(self, sample_image, tmp_path):
        out = str(tmp_path / "resized.png")
        dg.resize_image(str(sample_image), out, width=5)
        from PIL import Image
        img = Image.open(out)
        assert img.width == 5

    def test_crop(self, sample_image, tmp_path):
        out = str(tmp_path / "cropped.png")
        dg.crop_image(str(sample_image), out, 0, 0, 5, 5)
        from PIL import Image
        img = Image.open(out)
        assert img.size == (5, 5)

    def test_add_text_overlay(self, sample_image, tmp_path):
        out = str(tmp_path / "text.png")
        dg.add_text_overlay(str(sample_image), out, "Hi", font_size=8)
        assert os.path.isfile(out)

    def test_apply_filter_grayscale(self, sample_image, tmp_path):
        out = str(tmp_path / "gray.png")
        dg.apply_filter(str(sample_image), out, "grayscale")
        assert os.path.isfile(out)

    def test_apply_filter_sepia(self, sample_image, tmp_path):
        out = str(tmp_path / "sepia.png")
        dg.apply_filter(str(sample_image), out, "sepia")
        assert os.path.isfile(out)

    def test_apply_filter_blur(self, sample_image, tmp_path):
        out = str(tmp_path / "blur.png")
        dg.apply_filter(str(sample_image), out, "blur", intensity=1.0)
        assert os.path.isfile(out)


# ---------------------------------------------------------------------------
# SVG Generation
# ---------------------------------------------------------------------------
class TestSVGChart:
    def test_svg_bar(self):
        result = dg.generate_svg_chart("bar", ["A", "B"], [10, 20], title="SVG Bar")
        assert "<svg" in result
        assert "A" in result

    def test_svg_pie(self):
        result = dg.generate_svg_chart("pie", ["X", "Y"], [60, 40])
        assert "<svg" in result
        assert "<path" in result

    def test_svg_output_to_file(self, tmp_path):
        out = str(tmp_path / "chart.svg")
        result = dg.generate_svg_chart("bar", ["A"], [5], output_path=out)
        assert result == out
        assert os.path.isfile(out)


# ---------------------------------------------------------------------------
# Wireframe
# ---------------------------------------------------------------------------
class TestWireframe:
    def test_basic_wireframe(self):
        elements = [
            {"type": "header", "label": "My App"},
            {"type": "input", "label": "Username"},
            {"type": "input", "label": "Password"},
            {"type": "button", "label": "Login"},
            {"type": "nav", "label": "Home,Profile,Settings"},
        ]
        result = dg.generate_wireframe(elements, title="Login Screen")
        decoded = base64.b64decode(result)
        assert decoded[:4] == b"\x89PNG"


# ---------------------------------------------------------------------------
# Color Palette
# ---------------------------------------------------------------------------
class TestColorPalette:
    def test_basic_palette(self):
        result = dg.generate_color_palette(
            ["#FF0000", "#00FF00", "#0000FF"],
            labels=["Red", "Green", "Blue"],
        )
        decoded = base64.b64decode(result)
        assert decoded[:4] == b"\x89PNG"

    def test_empty_palette(self):
        result = dg.generate_color_palette([])
        assert len(result) > 0
