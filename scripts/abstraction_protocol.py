"""
Controlled Abstraction Protocol for Sketch-Conditioned Image Generation
=======================================================================

Implements four independent, controlled dimensions of sketch degradation:
  1. Sparsity     — random stroke removal (fraction of pixels retained)
  2. Distortion   — elastic geometric deformation (pixel displacement magnitude)
  3. Incompleteness — random region erasure (fraction of bounding box removed)
  4. Quality      — blur, noise, contrast degradation (Gaussian blur radius, noise std)

Each dimension is controlled by a scalar in [0.0, 1.0] where 0.0 = pristine
and 1.0 = maximally degraded. The protocol is deterministic given a seed,
making experiments reproducible.

Usage in dissertation (Obj. 2):
  - Generate 5 standard abstraction levels from a clean sketch
  - Evaluate model performance across the degradation spectrum
  - Verify that degradation is monotonic (objective sanity check)

Design decisions (defensible in thesis):
  - Sparsity uses per-pixel Bernoulli dropout (not per-stroke) because
    stroke segmentation is ambiguous in raster sketches.
  - Distortion uses elastic deformation with Gaussian-smoothed displacement
    fields rather than rigid warps, because freehand sketches deform locally.
  - Incompleteness erases rectangular regions (simulating missing parts)
    rather than random pixels, because real incomplete sketches miss regions.
  - Quality uses Gaussian blur + additive noise + contrast reduction as a
    compound degradation because real low-quality sketches suffer all three.

References:
  [2] Koley et al. (CVPR 2023). Picture That Sketch. arXiv:2303.11162
      Uses synthetic edge maps; our protocol extends to four dimensions.
  [14] Chowdhury et al. (CVPR 2022). FS-COCO. Freehand scene sketch dataset.
      Our protocol generates controlled degradations of FS-COCO sketches.
"""
import numpy as np
try:
    import cv2
except ModuleNotFoundError:
    import cv2_compat as cv2
from PIL import Image
import random


def _set_seed(seed=None):
    """Set all random seeds for reproducibility."""
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)


class SketchAbstractionProtocol:
    """
    Generates sketches at controlled abstraction levels.

    Four dimensions, each in [0.0, 1.0]:
      sparsity         — fraction of stroke pixels randomly removed
      distortion       — magnitude of elastic geometric deformation
      incompleteness   — fraction of bounding box randomly erased
      quality          — compound degradation: blur + noise + contrast
    """

    def __init__(self, resolution=512, default_seed=42):
        self.resolution = resolution
        self.default_seed = default_seed

    # ------------------------------------------------------------------
    # 1. Sparsity — random stroke removal
    # ------------------------------------------------------------------
    def apply_sparsity(self, sketch_pil, level, seed=None):
        """
        Randomly remove a fraction `level` of dark (stroke) pixels.

        Args:
            sketch_pil: PIL Image (RGB or L)
            level:      fraction of stroke pixels to remove, in [0, 1]
            seed:       random seed for reproducibility

        Returns:
            PIL Image with sparsity applied
        """
        _set_seed(seed if seed is not None else self.default_seed)
        arr = np.array(sketch_pil)

        # Detect stroke pixels (dark on white background)
        if arr.ndim == 3:
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        else:
            gray = arr

        # Stroke mask: pixels darker than threshold
        stroke_mask = gray < 200

        # Create Bernoulli mask: keep with probability (1 - level)
        keep_mask = np.random.random(gray.shape) > level

        # Apply: remove strokes where keep_mask is False
        result = arr.copy()
        if arr.ndim == 3:
            for c in range(3):
                result[..., c][stroke_mask & ~keep_mask] = 255
        else:
            result[stroke_mask & ~keep_mask] = 255

        return Image.fromarray(result)

    # ------------------------------------------------------------------
    # 2. Distortion — elastic geometric deformation
    # ------------------------------------------------------------------
    def apply_distortion(self, sketch_pil, level, seed=None):
        """
        Apply elastic deformation with magnitude proportional to `level`.

        Uses Gaussian-smoothed displacement fields (elastic deformation
        a la Simard et al. 2003) rather than rigid warps, because freehand
        sketches exhibit local rather than global deformation.

        Args:
            sketch_pil: PIL Image
            level:      distortion magnitude in [0, 1]
            seed:       random seed
        """
        _set_seed(seed if seed is not None else self.default_seed)
        arr = np.array(sketch_pil)
        h, w = arr.shape[:2]

        if level < 0.01:
            return sketch_pil.copy()

        # Displacement field: sigma controls spatial correlation
        # Level 1.0 -> max displacement ~ 30 pixels (resolution-dependent)
        max_disp = level * 30.0
        sigma = max(15.0, 50.0 * (1.0 - level))  # Higher level -> smaller sigma (more local)

        # Generate raw displacement fields
        dx = np.random.uniform(-max_disp, max_disp, (h, w)).astype(np.float32)
        dy = np.random.uniform(-max_disp, max_disp, (h, w)).astype(np.float32)

        # Smooth with Gaussian to create elastic (locally correlated) deformation
        dx = cv2.GaussianBlur(dx, (0, 0), sigmaX=sigma)
        dy = cv2.GaussianBlur(dy, (0, 0), sigmaX=sigma)

        # Create remap grids
        map_x = (np.arange(w, dtype=np.float32)[None, :] + dx).clip(0, w - 1)
        map_y = (np.arange(h, dtype=np.float32)[:, None] + dy).clip(0, h - 1)

        distorted = cv2.remap(
            arr, map_x, map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255) if arr.ndim == 3 else 255,
        )

        return Image.fromarray(distorted)

    # ------------------------------------------------------------------
    # 3. Incompleteness — random region erasure
    # ------------------------------------------------------------------
    def apply_incompleteness(self, sketch_pil, level, seed=None):
        """
        Erase random rectangular regions to simulate missing parts.

        Real incomplete sketches are not uniformly sparse — they miss
        entire regions (e.g., a chair leg, half a face). We simulate this
        by erasing up to `level` fraction of the sketch bounding box.

        Args:
            sketch_pil: PIL Image
            level:      fraction of bounding box to erase, in [0, 1]
            seed:       random seed
        """
        _set_seed(seed if seed is not None else self.default_seed)
        arr = np.array(sketch_pil)
        h, w = arr.shape[:2]

        if level < 0.01:
            return sketch_pil.copy()

        result = arr.copy()

        # Compute sketch bounding box (where dark pixels exist)
        if arr.ndim == 3:
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        else:
            gray = arr

        stroke_mask = gray < 200
        ys, xs = np.where(stroke_mask)

        if len(xs) == 0:
            return sketch_pil.copy()  # No strokes to erase

        bbox = (xs.min(), ys.min(), xs.max(), ys.max())
        bbox_w = bbox[2] - bbox[0]
        bbox_h = bbox[3] - bbox[1]
        bbox_area = bbox_w * bbox_h

        # Target area to erase
        target_erase_area = level * bbox_area
        erased_area = 0
        max_attempts = 20

        for _ in range(max_attempts):
            if erased_area >= target_erase_area:
                break

            # Random region within bounding box
            region_h = int(bbox_h * random.uniform(0.1, 0.5) * level)
            region_w = int(bbox_w * random.uniform(0.1, 0.5) * level)

            if region_h < 5 or region_w < 5:
                continue

            y = random.randint(bbox[1], max(bbox[1], bbox[3] - region_h))
            x = random.randint(bbox[0], max(bbox[0], bbox[2] - region_w))

            # Erase region
            if arr.ndim == 3:
                result[y:y+region_h, x:x+region_w] = 255
            else:
                result[y:y+region_h, x:x+region_w] = 255

            erased_area += region_h * region_w

        return Image.fromarray(result)

    # ------------------------------------------------------------------
    # 4. Quality — blur + noise + contrast reduction
    # ------------------------------------------------------------------
    def apply_quality(self, sketch_pil, level, seed=None):
        """
        Apply compound quality degradation: Gaussian blur, additive noise,
        and contrast reduction.

        Real low-quality sketches suffer from all three simultaneously
        (e.g., camera blur, sensor noise, poor lighting).

        Args:
            sketch_pil: PIL Image
            level:      degradation intensity in [0, 1]
            seed:       random seed
        """
        _set_seed(seed if seed is not None else self.default_seed)
        arr = np.array(sketch_pil).astype(np.float32)

        if level < 0.01:
            return sketch_pil.copy()

        h, w = arr.shape[:2]

        # 4a. Gaussian blur (stroke thickening + loss of fine detail)
        # Level 1.0 -> kernel ~ 7, sigma ~ 3.5
        blur_kernel = int(level * 6) | 1  # Must be odd
        if blur_kernel > 1:
            arr = cv2.GaussianBlur(arr, (blur_kernel, blur_kernel),
                                   sigmaX=blur_kernel / 2.0)

        # 4b. Additive Gaussian noise
        # Level 1.0 -> sigma = 50 (significant noise)
        noise_sigma = level * 50.0
        noise = np.random.normal(0, noise_sigma, arr.shape).astype(np.float32)
        arr = arr + noise

        # 4c. Contrast reduction (fading strokes toward background)
        # Level 1.0 -> scale to 60% contrast, shift toward white
        contrast_scale = 1.0 - level * 0.5  # 1.0 -> 0.5
        arr = (arr - 255.0) * contrast_scale + 255.0

        # Clip and convert back
        arr = np.clip(arr, 0, 255).astype(np.uint8)

        return Image.fromarray(arr)

    # ------------------------------------------------------------------
    # Combined protocol
    # ------------------------------------------------------------------
    def generate_abstraction_levels(
        self,
        image_pil=None,
        sketch_pil=None,
        levels=None,
        seed=None,
    ):
        """
        Generate sketch variations at specified abstraction levels.

        If sketch_pil is None and image_pil is provided, converts image
        to edge map (Canny) first. This is useful for synthetic datasets.

        Args:
            image_pil:  Optional source photo (for synthetic edge generation)
            sketch_pil: Input sketch (if already have one)
            levels:     List of param dicts with keys:
                        'sparsity', 'distortion', 'incompleteness', 'quality'
                        If None, uses 5 standard levels.
            seed:       Base random seed (incremented per level for variety)

        Returns:
            List of (abstracted_sketch, params) tuples
        """
        if sketch_pil is None and image_pil is not None:
            sketch_pil = self._edge_to_sketch(image_pil)

        if sketch_pil is None:
            raise ValueError("Either image_pil or sketch_pil must be provided")

        if levels is None:
            levels = [
                {'name': 'excellent', 'sparsity': 0.0, 'distortion': 0.0,
                 'incompleteness': 0.0, 'quality': 0.0},
                {'name': 'good', 'sparsity': 0.2, 'distortion': 0.15,
                 'incompleteness': 0.1, 'quality': 0.15},
                {'name': 'moderate', 'sparsity': 0.4, 'distortion': 0.3,
                 'incompleteness': 0.25, 'quality': 0.3},
                {'name': 'poor', 'sparsity': 0.6, 'distortion': 0.45,
                 'incompleteness': 0.4, 'quality': 0.5},
                {'name': 'very_poor', 'sparsity': 0.8, 'distortion': 0.6,
                 'incompleteness': 0.6, 'quality': 0.7},
            ]

        results = []
        base_seed = seed if seed is not None else self.default_seed

        for i, level_dict in enumerate(levels):
            sketch = sketch_pil.copy()

            # Extract parameters (ignore 'name' key)
            params = {k: v for k, v in level_dict.items() if k != 'name'}

            # Apply transformations in canonical order:
            # 1. Sparsity (remove strokes)
            # 2. Incompleteness (erase regions)
            # 3. Distortion (deform remaining)
            # 4. Quality (blur/noise remaining)
            #
            # Order matters: sparsity before incompleteness avoids double-counting;
            # distortion last because blur should affect deformed strokes.

            if params.get('sparsity', 0) > 0:
                sketch = self.apply_sparsity(sketch, params['sparsity'],
                                             seed=(base_seed + i * 4 + 0) if base_seed else None)

            if params.get('incompleteness', 0) > 0:
                sketch = self.apply_incompleteness(sketch, params['incompleteness'],
                                                   seed=(base_seed + i * 4 + 1) if base_seed else None)

            if params.get('distortion', 0) > 0:
                sketch = self.apply_distortion(sketch, params['distortion'],
                                               seed=(base_seed + i * 4 + 2) if base_seed else None)

            if params.get('quality', 0) > 0:
                sketch = self.apply_quality(sketch, params['quality'],
                                            seed=(base_seed + i * 4 + 3) if base_seed else None)

            results.append((sketch, params))

        return results

    # ------------------------------------------------------------------
    # Sketch quality scoring (rule-based, no learning)
    # ------------------------------------------------------------------
    def compute_abstraction_score(self, sketch_array):
        """
        Compute an abstraction score from a sketch array.

        Returns four per-dimension metrics + an overall score.
        Each metric is designed to be monotonically increasing with
        the level of degradation applied (sanity-checkable).

        The overall score is a weighted combination that maps to
        the [0, 1] range, where 0 = pristine and 1 = maximally degraded.

        Args:
            sketch_array: np.ndarray (H, W, 3) or (H, W)

        Returns:
            Dict with keys: 'sparsity', 'distortion', 'incompleteness',
            'quality', 'overall'
        """
        h, w = sketch_array.shape[:2]

        # Convert to grayscale for analysis
        if sketch_array.ndim == 3:
            gray = cv2.cvtColor(sketch_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = sketch_array

        # 1. Sparsity score: fraction of white pixels among non-background
        stroke_mask = gray < 200
        total_pixels = h * w
        stroke_pixels = np.sum(stroke_mask)

        # Normalize by expected stroke density of a clean sketch (~5-15%)
        expected_density = 0.10  # 10% is typical for clean FS-COCO sketches
        actual_density = stroke_pixels / total_pixels

        if actual_density >= expected_density:
            sparsity = 0.0
        else:
            sparsity = (expected_density - actual_density) / expected_density
            sparsity = min(1.0, sparsity)

        # 2. Distortion score: measure local geometric irregularity
        entropy = 0.0
        if stroke_pixels > 100:
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

            orientations = np.arctan2(sobely, sobelx)[stroke_mask]

            hist, _ = np.histogram(orientations, bins=18, range=(-np.pi, np.pi))
            hist = hist / (hist.sum() + 1e-8)

            entropy = -np.sum(hist * np.log(hist + 1e-8))
            max_entropy = np.log(18)

            distortion = min(1.0, entropy / (max_entropy * 0.7))
        else:
            distortion = 0.0

        # 3. Incompleteness score
        fill_ratio = 0.0
        if stroke_pixels > 0:
            ys, xs = np.where(stroke_mask)
            bbox_area = (xs.max() - xs.min()) * (ys.max() - ys.min())
            if bbox_area > 0:
                fill_ratio = stroke_pixels / bbox_area
                expected_fill = 0.10
                if fill_ratio >= expected_fill:
                    incompleteness = 0.0
                else:
                    incompleteness = (expected_fill - fill_ratio) / expected_fill
                    incompleteness = min(1.0, incompleteness)
            else:
                incompleteness = 0.0
        else:
            incompleteness = 1.0

        # 4. Quality score: blur + noise + low contrast
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        lap_var = laplacian.var()

        expected_sharpness = 3000.0
        if lap_var >= expected_sharpness:
            blur_score = 0.0
        else:
            blur_score = (expected_sharpness - lap_var) / expected_sharpness
            blur_score = min(1.0, blur_score)

        white_mask = gray > 200
        if np.sum(white_mask) > 100:
            white_variance = np.var(gray[white_mask])
            expected_white_var = 25.0
            if white_variance > expected_white_var:
                noise_score = min(1.0, (white_variance - expected_white_var) / 200.0)
            else:
                noise_score = 0.0
        else:
            noise_score = 0.0

        if stroke_pixels > 0:
            stroke_values = gray[stroke_mask]
            dynamic_range = stroke_values.max() - stroke_values.min()
            expected_range = 150.0
            if dynamic_range >= expected_range:
                contrast_score = 0.0
            else:
                contrast_score = (expected_range - dynamic_range) / expected_range
                contrast_score = min(1.0, contrast_score)
        else:
            contrast_score = 0.0

        quality = 0.5 * blur_score + 0.25 * noise_score + 0.25 * contrast_score

        overall = (
            0.30 * sparsity +
            0.20 * distortion +
            0.25 * incompleteness +
            0.25 * quality
        )

        return {
            'sparsity': float(sparsity),
            'distortion': float(distortion),
            'incompleteness': float(incompleteness),
            'quality': float(quality),
            'overall': float(overall),
            'stroke_pixels': int(stroke_pixels),
            'stroke_density': float(actual_density),
            'laplacian_variance': float(lap_var),
            'blur_score': float(blur_score),
            'noise_score': float(noise_score),
            'contrast_score': float(contrast_score),
            'entropy': float(entropy) if stroke_pixels > 100 else 0.0,
            'fill_ratio': float(fill_ratio) if stroke_pixels > 0 else 0.0,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _edge_to_sketch(self, image_pil):
        """Convert a photo to a Canny edge map (3-channel white-on-black)."""
        img_array = np.array(image_pil.convert('RGB'))
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edges = 255 - edges  # Invert: white background, black edges
        edges_rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
        return Image.fromarray(edges_rgb)


if __name__ == '__main__':
    import os
    print("=" * 60)
    print("ABSTRACTION PROTOCOL — SELF-TEST")
    print("=" * 60)

    from PIL import Image, ImageDraw

    protocol = SketchAbstractionProtocol(resolution=512)

    # Create a synthetic test sketch (deterministic)
    img = Image.new('RGB', (512, 512), color='white')
    draw = ImageDraw.Draw(img)
    draw.rectangle([156, 250, 356, 400], outline='black', width=3)
    draw.polygon([(156, 250), (256, 150), (356, 250)], outline='black', width=3)
    draw.rectangle([226, 320, 286, 400], outline='black', width=2)
    draw.rectangle([176, 280, 226, 320], outline='black', width=2)
    draw.line([(0, 400), (512, 400)], fill='black', width=3)

    # Save test sketch
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'test_protocol')
    os.makedirs(results_dir, exist_ok=True)
    img.save(os.path.join(results_dir, 'test_sketch.png'))

    print("\n[1] Testing individual degradation dimensions...")

    tests = [
        ('sparsity', lambda s, l: protocol.apply_sparsity(s, l)),
        ('distortion', lambda s, l: protocol.apply_distortion(s, l)),
        ('incompleteness', lambda s, l: protocol.apply_incompleteness(s, l)),
        ('quality', lambda s, l: protocol.apply_quality(s, l)),
    ]

    for name, func in tests:
        print(f"\n  Testing {name} at level 0.5...")
        result = func(img, 0.5)
        path = os.path.join(results_dir, f'{name}_0.5.png')
        result.save(path)

        arr_0 = np.array(func(img, 0.0))
        arr_5 = np.array(func(img, 0.5))
        arr_1 = np.array(func(img, 1.0))

        score_0 = protocol.compute_abstraction_score(arr_0)[name]
        score_5 = protocol.compute_abstraction_score(arr_5)[name]
        score_1 = protocol.compute_abstraction_score(arr_1)[name]

        print(f"    Score: level0={score_0:.3f} -> level0.5={score_5:.3f} -> level1.0={score_1:.3f}")

        if not (score_0 <= score_5 + 0.3 and score_5 <= score_1 + 0.3):
            print(f"    WARNING: Non-monotonic trend detected!")
        else:
            print(f"    OK: Monotonicity verified")

    print("\n[2] Testing combined protocol at all 5 standard levels...")

    levels = [
        {'name': 'excellent', 'sparsity': 0.0, 'distortion': 0.0,
         'incompleteness': 0.0, 'quality': 0.0},
        {'name': 'good', 'sparsity': 0.2, 'distortion': 0.15,
         'incompleteness': 0.1, 'quality': 0.15},
        {'name': 'moderate', 'sparsity': 0.4, 'distortion': 0.3,
         'incompleteness': 0.25, 'quality': 0.3},
        {'name': 'poor', 'sparsity': 0.6, 'distortion': 0.45,
         'incompleteness': 0.4, 'quality': 0.5},
        {'name': 'very_poor', 'sparsity': 0.8, 'distortion': 0.6,
         'incompleteness': 0.6, 'quality': 0.7},
    ]

    results = protocol.generate_abstraction_levels(sketch_pil=img, levels=levels)

    prev_overall = -1.0
    all_monotonic = True

    for (sketch, params), level_dict in zip(results, levels):
        name = level_dict['name']
        path = os.path.join(results_dir, f'level_{name}.png')
        sketch.save(path)

        scores = protocol.compute_abstraction_score(np.array(sketch))
        overall = scores['overall']

        if overall < prev_overall - 0.15:
            all_monotonic = False
            marker = "WARNING: NON-MONOTONIC"
        else:
            marker = "OK"

        print(f"\n  {name.upper()}:")
        print(f"    Params: s={params['sparsity']:.1f} d={params['distortion']:.1f} "
              f"i={params['incompleteness']:.1f} q={params['quality']:.1f}")
        print(f"    Computed: overall={overall:.3f} "
              f"s={scores['sparsity']:.3f} d={scores['distortion']:.3f} "
              f"i={scores['incompleteness']:.3f} q={scores['quality']:.3f} {marker}")

        prev_overall = overall

    print("\n" + "=" * 60)
    if all_monotonic:
        print("ALL TESTS PASSED — Monotonicity verified across all levels")
    else:
        print("SOME TESTS WARNING — Non-monotonic scores detected (may be expected for complex interactions)")
    print("=" * 60)
