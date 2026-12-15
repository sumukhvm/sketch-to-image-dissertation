"""
Run the official Readout Guidance spatial-edge implementation on local sketches.

This is a bridge between the cloned google-research/readout_guidance repository
and this dissertation repo's ablation layout. It prepares edge-control images,
runs the official script_spatial path with the SDv1-5 edge readout head, and
writes each output to:

  results/ablation_study_full/<sketch>/<condition>/readout_guidance_weight_<w>/

The public Readout Guidance config uses small rg_weight values such as 2e-2.
For compatibility with the earlier normalized ablation labels, --readout-weights
are treated as normalized weights and multiplied by --max-rg-weight.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import torch
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
READOUT_ROOT = REPO_ROOT / "external" / "readout_guidance"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(READOUT_ROOT))

from run_rap_generation import DEFAULT_PROMPTS, load_sketch


GENERIC_PROMPT = "a high quality photorealistic image"


def collect_sketches(sketch=None, folder=None):
    paths = []
    if sketch:
        paths.append(Path(sketch))
    elif folder:
        for pattern in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
            paths.extend(sorted(Path(folder).glob(pattern)))
    return sorted(set(paths))


def load_prompt_map(path=None):
    if not path:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "prompts" in data:
        data = data["prompts"]
    return {str(key): str(value) for key, value in data.items()}


def choose_prompt(sketch_name, condition_mode, prompt_map):
    if condition_mode == "sketch_only":
        return GENERIC_PROMPT
    return prompt_map.get(
        sketch_name,
        DEFAULT_PROMPTS.get(sketch_name, f"a photorealistic image of {sketch_name}"),
    )


def scale_id(value):
    return f"{float(value):.2f}".replace(".", "_")


def choose_device(requested):
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def prepare_case_files(tmp_dir, sketch_name, condition_mode, sketch, prompt):
    control_root = tmp_dir / "controls" / sketch_name / condition_mode
    prompt_file = tmp_dir / "prompts" / f"{sketch_name}_{condition_mode}.json"
    control_root.mkdir(parents=True, exist_ok=True)
    prompt_file.parent.mkdir(parents=True, exist_ok=True)

    control_path = control_root / f"{sketch_name}.png"
    sketch.save(control_path)
    prompt_file.write_text(json.dumps({sketch_name: prompt}), encoding="utf-8")
    return control_root, prompt_file


def build_config(
    tmp_dir,
    sketch_name,
    condition_mode,
    control_root,
    prompt_file,
    actual_rg_weight,
    args,
):
    output_dir = tmp_dir / "raw" / sketch_name / condition_mode / f"rg_{scale_id(args.current_weight)}"
    config_path = tmp_dir / "configs" / f"{sketch_name}_{condition_mode}_{scale_id(args.current_weight)}.yaml"
    text = f"""model_path: runwayml/stable-diffusion-v1-5
control_type: edge
batch_size: {args.batch_size}
seed: {args.seed}
num_frames: 1
rg_kwargs:
  - head_type: spatial
    loss_rescale: 0.5
    aggregation_kwargs:
      aggregation_ckpt: {READOUT_ROOT / "weights" / "readout_sdv15_spatial_edge.pt"}
generation_kwargs:
  text_weight: {args.guidance}
  rg_weight: {actual_rg_weight}
  rg_ratio: [0.0, {args.rg_end}]
  eta: 0.0
  num_timesteps: {args.steps}
  num_recurrent_steps: {args.num_recurrent_steps}
  log_freq: -1
  negative_prompt: "poorly drawn, ugly, tiling, out of frame, blurry, bad art, bad anatomy, text, watermark"
output_dir: {output_dir}
prompt_file: {prompt_file}
control_root: {control_root}
"""
    write_text(config_path, text)
    return config_path, output_dir


def copy_result(raw_output_dir, sketch_name, out_dir, sketch, normalized_weight, actual_rg_weight, metadata):
    generated_candidates = sorted((raw_output_dir / sketch_name).glob("rg_*.png"))
    if not generated_candidates:
        raise FileNotFoundError(f"No Readout Guidance output found in {raw_output_dir / sketch_name}")

    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(generated_candidates[0], out_dir / "generated.png")
    sketch.save(out_dir / "input_sketch.png")
    sketch.save(out_dir / "condition_image.png")

    control = raw_output_dir / sketch_name / "control.png"
    if control.exists():
        shutil.copyfile(control, out_dir / "readout_control.png")

    metadata.update(
        {
            "status": "ok",
            "error": "",
            "base_method": "readout_guidance",
            "method": f"readout_guidance_weight_{scale_id(normalized_weight)}",
            "ablation_axis": "readout_guidance_weight",
            "ablation_value": float(normalized_weight),
            "ablation_label": f"Readout weight={float(normalized_weight):.2f}",
            "readout_rg_weight_actual": float(actual_rg_weight),
            "readout_source": "official_google_research_readout_guidance",
        }
    )
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def run_one(script_spatial, path, sketch_name, condition_mode, prompt, normalized_weight, args, tmp_dir, device):
    sketch = load_sketch(path, args.size)
    actual_rg_weight = float(normalized_weight) * args.max_rg_weight
    args.current_weight = normalized_weight

    control_root, prompt_file = prepare_case_files(tmp_dir, sketch_name, condition_mode, sketch, prompt)
    config_path, raw_output_dir = build_config(
        tmp_dir,
        sketch_name,
        condition_mode,
        control_root,
        prompt_file,
        actual_rg_weight,
        args,
    )

    out_dir = (
        Path(args.output)
        / sketch_name
        / condition_mode
        / f"readout_guidance_weight_{scale_id(normalized_weight)}"
    )
    metadata = {
        "sketch_name": sketch_name,
        "source_sketch": str(path),
        "condition_mode": condition_mode,
        "condition_definition": (
            "structure_only_with_generic_nonsemantic_prompt"
            if condition_mode == "sketch_only"
            else "structure_plus_semantic_text"
        ),
        "prompt": prompt,
        "steps": args.steps,
        "guidance": args.guidance,
        "seed": args.seed,
        "size": args.size,
        "readout_batch_size": args.batch_size,
        "readout_execution_mode": (
            "single_target_spatial" if args.batch_size == 1 else "official_paired_batch"
        ),
    }

    t0 = time.time()
    script_spatial.main(str(config_path), device=device)
    metadata["elapsed_sec"] = time.time() - t0
    copy_result(raw_output_dir, sketch_name, out_dir, sketch, normalized_weight, actual_rg_weight, metadata)
    return out_dir


def completed_output_exists(output_root, sketch_name, condition_mode, normalized_weight):
    out_dir = (
        Path(output_root)
        / sketch_name
        / condition_mode
        / f"readout_guidance_weight_{scale_id(normalized_weight)}"
    )
    image_path = out_dir / "generated.png"
    metadata_path = out_dir / "metadata.json"
    if not image_path.exists() or not metadata_path.exists():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return metadata.get("status") == "ok"


def main():
    parser = argparse.ArgumentParser(description="Run local official Readout Guidance edge ablation.")
    parser.add_argument("--sketch", type=str)
    parser.add_argument("--folder", type=str, default="input_sketches")
    parser.add_argument("--output", type=str, default="results/ablation_study_full")
    parser.add_argument("--prompt-map", type=str, default=None, help="JSON mapping sketch stems to text prompts")
    parser.add_argument("--conditions", nargs="+", default=["sketch_only", "sketch_text"], choices=["sketch_only", "sketch_text"])
    parser.add_argument("--readout-weights", nargs="+", type=float, default=[0.25, 0.50, 0.75])
    parser.add_argument("--max-rg-weight", type=float, default=0.02)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument(
        "--batch-size",
        type=int,
        choices=[1, 2],
        default=1,
        help=(
            "Use 1 for memory-efficient spatial guidance on Apple Silicon. "
            "Use 2 to reproduce the official paired baseline/guided batch."
        ),
    )
    parser.add_argument("--rg-end", type=float, default=0.5)
    parser.add_argument("--num-recurrent-steps", type=int, default=1)
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--force", action="store_true", help="Regenerate outputs even when completed files already exist")
    parser.add_argument("--keep-temp", action="store_true")
    args = parser.parse_args()

    weight_path = READOUT_ROOT / "weights" / "readout_sdv15_spatial_edge.pt"
    if not weight_path.exists():
        raise FileNotFoundError(f"Missing readout edge head: {weight_path}")

    os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "results" / "matplotlib_cache"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    paths = collect_sketches(args.sketch, args.folder)
    if not paths:
        raise FileNotFoundError("No sketches found.")
    prompt_map = load_prompt_map(args.prompt_map)

    device = choose_device(args.device)
    print(f"Running Readout Guidance on device={device}")

    import script_spatial

    tmp_obj = tempfile.TemporaryDirectory(prefix="readout_local_", dir=str(REPO_ROOT / "results"))
    tmp_dir = Path(tmp_obj.name)
    try:
        for path in paths:
            sketch_name = path.stem
            for condition_mode in args.conditions:
                prompt = choose_prompt(sketch_name, condition_mode, prompt_map)
                for weight in args.readout_weights:
                    print(f"\n[{sketch_name} / {condition_mode} / Readout weight={weight:.2f}]")
                    if not args.force and completed_output_exists(args.output, sketch_name, condition_mode, weight):
                        out_dir = (
                            Path(args.output)
                            / sketch_name
                            / condition_mode
                            / f"readout_guidance_weight_{scale_id(weight)}"
                        )
                        print(f"  skipped existing: {out_dir / 'generated.png'}")
                        continue
                    out_dir = run_one(
                        script_spatial,
                        path,
                        sketch_name,
                        condition_mode,
                        prompt,
                        weight,
                        args,
                        tmp_dir,
                        device,
                    )
                    print(f"  saved: {out_dir / 'generated.png'}")
    finally:
        if args.keep_temp:
            print(f"Keeping temp files: {tmp_dir}")
        else:
            tmp_obj.cleanup()

    print("\nReadout Guidance local run complete.")
    print(f"Outputs: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
