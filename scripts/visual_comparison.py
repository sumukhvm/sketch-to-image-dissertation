"""
Visual Comparison & Ablation Grid Generation
============================================
Creates publication-quality comparison grids for dissertation figures.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import json

from abstraction_protocol import SketchAbstractionProtocol
from proposed_adaptive_conditioning import RuleBasedQualityEstimator
from downstream_applications import create_mock_fashion_sketch, create_mock_interior_sketch


class ComparisonGridRenderer:
    """Renders multi-panel comparison grids with consistent styling."""

    def __init__(self, panel_size=256, gap=10, label_height=20):
        self.panel_size = panel_size
        self.gap = gap
        self.label_height = label_height

        self.font = None
        for font_path in [
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]:
            try:
                self.font = ImageFont.truetype(font_path, 14)
                break
            except Exception:
                pass

        if self.font is None:
            self.font = ImageFont.load_default()

    def _make_panel(self, image, label, highlight=False):
        pw = self.panel_size
        ph = self.panel_size + self.label_height

        panel = Image.new('RGB', (pw, ph), color=(255, 255, 255))
        draw = ImageDraw.Draw(panel)

        border_color = (0, 0, 0) if not highlight else (200, 0, 0)
        draw.rectangle([(0, 0), (pw - 1, ph - 1)], outline=border_color, width=1)

        img_resized = image.copy()
        img_resized.thumbnail((pw - 4, pw - 4), Image.LANCZOS)

        x = (pw - img_resized.width) // 2
        y = (pw - img_resized.height) // 2
        panel.paste(img_resized, (x, y))

        label_y = pw + 2
        bbox = draw.textbbox((0, 0), label, font=self.font)
        tw = bbox[2] - bbox[0]
        label_x = (pw - tw) // 2
        draw.text((label_x, label_y), label, fill=(0, 0, 0), font=self.font)

        return panel

    def render_grid(self, images, labels, title=None, ncols=5):
        assert len(images) == len(labels), "images and labels must match"

        nrows = (len(images) + ncols - 1) // ncols

        gw = ncols * self.panel_size + (ncols - 1) * self.gap
        gh = nrows * (self.panel_size + self.label_height) + (nrows - 1) * self.gap

        title_height = 30 if title else 0
        total_h = gh + title_height

        grid = Image.new('RGB', (gw, total_h), color=(255, 255, 255))
        draw = ImageDraw.Draw(grid)

        if title:
            try:
                title_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
            except Exception:
                title_font = self.font
            bbox = draw.textbbox((0, 0), title, font=title_font)
            tw = bbox[2] - bbox[0]
            draw.text(((gw - tw) // 2, 5), title, fill=(0, 0, 0), font=title_font)

        for idx, (img, label) in enumerate(zip(images, labels)):
            row = idx // ncols
            col = idx % ncols

            x = col * (self.panel_size + self.gap)
            y = row * (self.panel_size + self.label_height + self.gap) + title_height

            panel = self._make_panel(img, label)
            grid.paste(panel, (x, y))

        return grid

    def save(self, image, path, title=""):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, quality=95)
        print(f"  Saved: {path} ({image.size[0]}x{image.size[1]})")

        meta = {
            'path': str(path),
            'title': title,
            'panel_size': self.panel_size,
            'dimensions': image.size,
        }
        with open(path.with_suffix('.json'), 'w') as f:
            json.dump(meta, f, indent=2)


def figure_abstraction_protocol(output_dir):
    """Figure 1: Abstraction Protocol Visualization"""
    print("\n[Figure 1] Generating abstraction protocol visualization...")

    renderer = ComparisonGridRenderer(panel_size=240)
    output_dir = Path(output_dir)

    sketch = Image.new('RGB', (512, 512), 'white')
    draw = ImageDraw.Draw(sketch)
    draw.rectangle([150, 200, 350, 400], outline='black', width=3)
    draw.polygon([(150, 200), (250, 100), (350, 200)], outline='black', width=3)
    draw.line([(0, 400), (512, 400)], fill='black', width=3)

    protocol = SketchAbstractionProtocol()

    levels = [
        {'name': 'Excellent', 'sparsity': 0.0, 'distortion': 0.0, 'incompleteness': 0.0, 'quality': 0.0},
        {'name': 'Good', 'sparsity': 0.2, 'distortion': 0.15, 'incompleteness': 0.1, 'quality': 0.15},
        {'name': 'Moderate', 'sparsity': 0.4, 'distortion': 0.3, 'incompleteness': 0.25, 'quality': 0.3},
        {'name': 'Poor', 'sparsity': 0.6, 'distortion': 0.45, 'incompleteness': 0.4, 'quality': 0.5},
        {'name': 'Very Poor', 'sparsity': 0.8, 'distortion': 0.6, 'incompleteness': 0.6, 'quality': 0.7},
    ]

    images = []
    labels = []

    for level in levels:
        params = {k: v for k, v in level.items() if k != 'name'}
        results = protocol.generate_abstraction_levels(sketch_pil=sketch, levels=[params])
        degraded, _ = results[0]
        scores = protocol.compute_abstraction_score(np.array(degraded))
        overall = scores['overall']
        strength = 0.3 + (1 - overall) * 0.7

        images.append(degraded)
        labels.append(f"{level['name']}\nQ={overall:.2f}  S={strength:.2f}")

    grid = renderer.render_grid(
        images, labels,
        title="Figure 1: Abstraction Protocol - 5 Levels with Quality & Strength",
        ncols=5,
    )

    renderer.save(grid, output_dir / "figure1_abstraction_protocol.png", title="Abstraction Protocol")
    return grid


def figure_baseline_vs_proposed(output_dir):
    """Figure 2: Baseline vs. Proposed Comparison"""
    print("\n[Figure 2] Generating baseline vs proposed comparison...")

    renderer = ComparisonGridRenderer(panel_size=200)
    output_dir = Path(output_dir)
    protocol = SketchAbstractionProtocol()

    sketch = Image.new('RGB', (512, 512), 'white')
    draw = ImageDraw.Draw(sketch)
    draw.rectangle([150, 200, 350, 400], outline='black', width=3)
    draw.polygon([(150, 200), (250, 100), (350, 200)], outline='black', width=3)
    draw.line([(0, 400), (512, 400)], fill='black', width=3)

    levels = [
        {'name': 'Excellent', 'sparsity': 0.0, 'distortion': 0.0, 'incompleteness': 0.0, 'quality': 0.0},
        {'name': 'Good', 'sparsity': 0.2, 'distortion': 0.15, 'incompleteness': 0.1, 'quality': 0.15},
        {'name': 'Moderate', 'sparsity': 0.4, 'distortion': 0.3, 'incompleteness': 0.25, 'quality': 0.3},
        {'name': 'Poor', 'sparsity': 0.6, 'distortion': 0.45, 'incompleteness': 0.4, 'quality': 0.5},
        {'name': 'Very Poor', 'sparsity': 0.8, 'distortion': 0.6, 'incompleteness': 0.6, 'quality': 0.7},
    ]

    images = []
    labels = []

    for level in levels:
        params = {k: v for k, v in level.items() if k != 'name'}
        results = protocol.generate_abstraction_levels(sketch_pil=sketch, levels=[params])
        degraded, _ = results[0]
        scores = protocol.compute_abstraction_score(np.array(degraded))
        overall = scores['overall']
        adaptive_strength = 0.3 + (1 - overall) * 0.7

        images.append(degraded)
        labels.append(f"Input\n{level['name']}\nQ={overall:.2f}")

        baseline_mock = Image.new('RGB', (512, 512), (200, 200, 200))
        images.append(baseline_mock)
        labels.append(f"Baseline\nFixed s=1.0")

        proposed_mock = Image.new('RGB', (512, 512), (180, 220, 180))
        images.append(proposed_mock)
        labels.append(f"Proposed\nAdaptive s={adaptive_strength:.2f}")

    reordered = []
    reordered_labels = []
    for row in range(3):
        for col in range(5):
            idx = col * 3 + row
            reordered.append(images[idx])
            reordered_labels.append(labels[idx])

    grid = renderer.render_grid(
        reordered, reordered_labels,
        title="Figure 2: Baseline (Fixed) vs. Proposed (Adaptive) Conditioning",
        ncols=5,
    )

    renderer.save(grid, output_dir / "figure2_baseline_vs_proposed.png", title="Baseline vs Proposed")
    return grid


def figure_ablation_study(output_dir):
    """Figure 3: Ablation Study Grid"""
    print("\n[Figure 3] Generating ablation study grid...")

    renderer = ComparisonGridRenderer(panel_size=200)
    output_dir = Path(output_dir)
    protocol = SketchAbstractionProtocol()

    sketch = Image.new('RGB', (512, 512), 'white')
    draw = ImageDraw.Draw(sketch)
    draw.rectangle([150, 200, 350, 400], outline='black', width=3)
    draw.polygon([(150, 200), (250, 100), (350, 200)], outline='black', width=3)

    results = protocol.generate_abstraction_levels(
        sketch_pil=sketch,
        levels=[{'sparsity': 0.4, 'distortion': 0.3, 'incompleteness': 0.25, 'quality': 0.3}]
    )
    degraded, _ = results[0]
    scores = protocol.compute_abstraction_score(np.array(degraded))
    quality = scores['overall']
    adaptive = 0.3 + (1 - quality) * 0.7

    strategies = [
        ('Input Sketch', degraded),
        ('Fixed High\n(s=1.0)', Image.new('RGB', (512, 512), (220, 180, 180))),
        ('Fixed Medium\n(s=0.6)', Image.new('RGB', (512, 512), (200, 200, 180))),
        ('Fixed Low\n(s=0.3)', Image.new('RGB', (512, 512), (180, 200, 220))),
        ('Adaptive\nProposed', Image.new('RGB', (512, 512), (180, 220, 180))),
        ('Text-Only\n(s=0.0)', Image.new('RGB', (512, 512), (220, 220, 220))),
    ]

    images = [img for _, img in strategies]
    labels = [label for label, _ in strategies]

    grid = renderer.render_grid(
        images, labels,
        title=f"Figure 3: Ablation - Quality={quality:.2f} -> Adaptive s={adaptive:.2f}",
        ncols=3,
    )

    renderer.save(grid, output_dir / "figure3_ablation_study.png", title="Ablation Study")
    return grid


def figure_downstream_applications(output_dir):
    """Figure 4: Downstream Application Results"""
    print("\n[Figure 4] Generating downstream application visualization...")

    renderer = ComparisonGridRenderer(panel_size=200)
    output_dir = Path(output_dir)
    protocol = SketchAbstractionProtocol()

    fashion_sketch = create_mock_fashion_sketch()
    interior_sketch = create_mock_interior_sketch()

    images = [fashion_sketch, interior_sketch]
    labels = ["Fashion Sketch\n(Garment)", "Interior Sketch\n(Room Layout)"]

    for sketch, domain in [(fashion_sketch, 'Fashion'), (interior_sketch, 'Interior')]:
        for level_name, sp, di, inc, qu in [
            ('Clean', 0.0, 0.0, 0.0, 0.0),
            ('Rough', 0.4, 0.3, 0.25, 0.3),
            ('Scribble', 0.7, 0.5, 0.5, 0.6),
        ]:
            results = protocol.generate_abstraction_levels(
                sketch_pil=sketch,
                levels=[{'sparsity': sp, 'distortion': di, 'incompleteness': inc, 'quality': qu}]
            )
            degraded, _ = results[0]
            images.append(degraded)
            labels.append(f"{domain}\n{level_name}")

    grid = renderer.render_grid(
        images, labels,
        title="Figure 4: Downstream Applications - Fashion & Interior Design",
        ncols=4,
    )

    renderer.save(grid, output_dir / "figure4_downstream.png", title="Downstream Applications")
    return grid


def main():
    """Generate all dissertation figures."""
    print("=" * 60)
    print("GENERATING DISSERTATION FIGURES")
    print("=" * 60)

    output_dir = Path(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'dissertation_figures'))
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output directory: {output_dir}")

    figure_abstraction_protocol(output_dir)
    figure_baseline_vs_proposed(output_dir)
    figure_ablation_study(output_dir)
    figure_downstream_applications(output_dir)

    print("\n" + "=" * 60)
    print("ALL FIGURES GENERATED")
    print(f"Location: {output_dir}")
    print("=" * 60)

    for f in sorted(output_dir.glob("*.png")):
        size_kb = f.stat().st_size / 1024
        print(f"  {f.name}: {size_kb:.1f} KB")


if __name__ == '__main__':
    main()
