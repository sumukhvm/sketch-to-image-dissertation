"""Grid layout for the comparison evaluator."""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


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
