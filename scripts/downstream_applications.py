"""
Downstream Application Modules
==============================
Demonstrates the proposed method on real-world design domains:
- Fashion Design: Sketch-to-garment generation
- Interior Design: Sketch-to-room generation
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from pathlib import Path

from abstraction_protocol import SketchAbstractionProtocol


def create_mock_fashion_sketch():
    """Create a mock fashion sketch for testing (no model needed)."""
    img = Image.new('RGB', (512, 512), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Simple dress silhouette
    draw.line([(200, 80), (200, 200), (312, 200), (312, 80)],
              fill=(0, 0, 0), width=3)
    draw.line([(200, 80), (180, 90)], fill=(0, 0, 0), width=3)
    draw.line([(312, 80), (332, 90)], fill=(0, 0, 0), width=3)
    draw.arc([(230, 60), (282, 100)], 0, 180, fill=(0, 0, 0), width=3)
    draw.line([(200, 200), (150, 450)], fill=(0, 0, 0), width=3)
    draw.line([(312, 200), (362, 450)], fill=(0, 0, 0), width=3)
    draw.line([(150, 450), (362, 450)], fill=(0, 0, 0), width=3)
    draw.line([(200, 200), (312, 200)], fill=(0, 0, 0), width=2)

    return img


def create_mock_interior_sketch():
    """Create a mock interior design sketch."""
    img = Image.new('RGB', (512, 512), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Room outline (perspective)
    draw.rectangle([(150, 120), (362, 280)], outline=(0, 0, 0), width=3)
    draw.polygon([(0, 480), (150, 280), (362, 280), (512, 480)],
                 outline=(0, 0, 0), width=2)
    draw.polygon([(0, 0), (150, 120), (362, 120), (512, 0)],
                 outline=(0, 0, 0), width=2)
    draw.line([(0, 0), (150, 120)], fill=(0, 0, 0), width=2)
    draw.line([(0, 480), (150, 280)], fill=(0, 0, 0), width=2)
    draw.line([(512, 0), (362, 120)], fill=(0, 0, 0), width=2)
    draw.line([(512, 480), (362, 280)], fill=(0, 0, 0), width=2)

    # Sofa
    draw.rectangle([(180, 200), (332, 260)], outline=(0, 0, 0), width=3)
    draw.line([(180, 220), (332, 220)], fill=(0, 0, 0), width=2)

    # Coffee table
    draw.rectangle([(220, 300), (292, 340)], outline=(0, 0, 0), width=2)

    # Window
    draw.rectangle([(30, 60), (120, 200)], outline=(0, 0, 0), width=2)
    draw.line([(75, 60), (75, 200)], fill=(0, 0, 0), width=1)
    draw.line([(30, 130), (120, 130)], fill=(0, 0, 0), width=1)

    return img


if __name__ == '__main__':
    import os
    print("=" * 70)
    print("DOWNSTREAM APPLICATION DEMOS")
    print("=" * 70)

    output_dir = Path(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'downstream'))
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n[1] Creating mock fashion sketch...")
    fashion_sketch = create_mock_fashion_sketch()
    fashion_sketch.save(output_dir / "fashion_original.png")
    print(f"  Saved: {output_dir / 'fashion_original.png'}")

    print("\n[2] Creating mock interior sketch...")
    interior_sketch = create_mock_interior_sketch()
    interior_sketch.save(output_dir / "interior_original.png")
    print(f"  Saved: {output_dir / 'interior_original.png'}")

    print(f"\nMock sketches saved to: {output_dir}")
