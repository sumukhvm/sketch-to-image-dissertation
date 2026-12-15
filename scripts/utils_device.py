"""
Cross-platform device and dtype utilities for sketch-to-image generation.
Handles CUDA (NVIDIA), MPS (Apple Silicon), and CPU backends.
"""
import torch
import os


def get_device(preferred="auto"):
    """
    Get the best available device.

    Args:
        preferred: 'auto', 'cuda', 'mps', or 'cpu'

    Returns:
        torch.device
    """
    if preferred == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    else:
        return torch.device(preferred)


def get_dtype(device, prefer_fp16=True):
    """
    Get appropriate dtype for the device.

    MPS (Apple Silicon) has limited fp16 support, so default to fp32.
    CUDA works best with fp16 for memory savings.
    CPU uses fp32.
    """
    device_str = str(device)

    if "cuda" in device_str and prefer_fp16:
        return torch.float16
    elif "mps" in device_str:
        return torch.float32
    else:
        return torch.float32


def optimize_pipeline_memory(pipeline, device):
    """Apply memory optimizations based on device type."""
    device_str = str(device)

    if "cuda" in device_str:
        try:
            pipeline.enable_xformers_memory_efficient_attention()
            print("Enabled xformers memory efficient attention")
        except Exception as e:
            print(f"xformers not available: {e}")
        _enable_vae_slicing(pipeline)

    elif "mps" in device_str:
        _enable_vae_slicing(pipeline)
        print("Enabled VAE slicing for MPS")

    else:
        _enable_vae_slicing(pipeline)

    return pipeline


def _enable_vae_slicing(pipeline):
    """Use the current Diffusers API while retaining old-version support."""
    vae = getattr(pipeline, "vae", None)
    if vae is not None and hasattr(vae, "enable_slicing"):
        vae.enable_slicing()
    elif hasattr(pipeline, "enable_vae_slicing"):
        pipeline.enable_vae_slicing()


def print_device_info():
    """Print information about available compute devices."""
    print("=" * 60)
    print("Device Information")
    print("=" * 60)

    if torch.cuda.is_available():
        print(f"CUDA available: Yes")
        print(f"  CUDA version: {torch.version.cuda}")
        print(f"  Device count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"  Device {i}: {props.name}")
            print(f"    Total memory: {props.total_memory / 1e9:.2f} GB")
    else:
        print("CUDA available: No")

    if torch.backends.mps.is_available():
        print(f"MPS (Apple Silicon) available: Yes")
        try:
            x = torch.randn(2, 2).to("mps")
            y = x @ x.T
            print(f"  MPS tensor test: Passed")
        except Exception as e:
            print(f"  MPS tensor test: Failed ({e})")
    else:
        print("MPS available: No")

    print(f"CPU available: Yes")
    print(f"  CPU threads: {torch.get_num_threads()}")

    device = get_device()
    dtype = get_dtype(device)
    print(f"\nRecommended device: {device}")
    print(f"Recommended dtype: {dtype}")
    print("=" * 60)


def set_mps_memory_limit(ratio=0.0):
    """Set MPS memory limit ratio. 0.0 = no limit."""
    if torch.backends.mps.is_available():
        os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = str(ratio)
        print(f"Set MPS high watermark ratio to {ratio}")


if __name__ == '__main__':
    print_device_info()
