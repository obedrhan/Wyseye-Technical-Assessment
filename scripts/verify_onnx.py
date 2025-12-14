from pathlib import Path
import argparse
import sys
import numpy as np
import torch

# ----------------------------------------------------------------
# Ensure project root is on Python import path
# ----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import model definitions
from src.models.unet import UNet
from src.models.resnet_seg import ResNetSeg

import onnxruntime as ort


def providers():
    """
    Return a list of ONNXRuntime execution providers, preferring CUDA
    if available, followed by CPU fallback.
    """
    avail = ort.get_available_providers()
    if "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


@torch.no_grad()
def torch_out(model, x: torch.Tensor) -> np.ndarray:
    """
    Run a PyTorch model in evaluation mode and return its output as a numpy array.
    """
    model.eval()
    return model(x).cpu().numpy()


def onnx_out(onnx_path: Path, x_np: np.ndarray) -> np.ndarray:
    """
    Create an ONNXRuntime session and run inference on the given input.
    Returns the model output as a numpy array.
    """
    sess = ort.InferenceSession(str(onnx_path), providers=providers())
    inp = sess.get_inputs()[0].name
    return sess.run(None, {inp: x_np})[0]


def main():
    """
    Compare the output of a PyTorch model vs its ONNX export.
    Uses random input, and prints shape differences and numerical differences.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["unet", "resnet"], required=True)
    ap.add_argument("--h", type=int, default=256)
    ap.add_argument("--w", type=int, default=256)
    ap.add_argument("--ckpt_dir", type=str, default="models/checkpoints")
    ap.add_argument("--onnx_dir", type=str, default="models")
    args = ap.parse_args()

    ckpt_dir = PROJECT_ROOT / args.ckpt_dir
    onnx_dir = PROJECT_ROOT / args.onnx_dir

    # Create a random tensor input of expected shape
    x = torch.randn(1, 3, args.h, args.w, dtype=torch.float32)
    x_np = x.numpy()

    # Determine model and corresponding checkpoint + ONNX file
    if args.model == "unet":
        model = UNet(in_channels=3, num_classes=6)
        ckpt = ckpt_dir / "unet_best.pt"
        onnx_path = onnx_dir / "unet_model.onnx"
    else:
        model = ResNetSeg(backbone="resnet18", num_classes=6, pretrained=False)
        ckpt = ckpt_dir / "resnet_best.pt"
        onnx_path = onnx_dir / "resnet_model.onnx"

    # Verify checkpoint and ONNX files exist
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
    if not onnx_path.exists():
        raise FileNotFoundError(f"Missing ONNX: {onnx_path}")

    # Load PyTorch weights
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))

    # Run PyTorch and ONNX outputs
    y_pt = torch_out(model, x)
    y_ox = onnx_out(onnx_path, x_np)

    # Compute absolute differences
    diff = np.abs(y_pt - y_ox)

    # Print verification diagnostics
    print("Providers:", providers())
    print("Torch shape:", y_pt.shape)
    print("ONNX  shape:", y_ox.shape)
    print(f"Max abs diff : {diff.max():.6e}")
    print(f"Mean abs diff: {diff.mean():.6e}")


if __name__ == "__main__":
    main()
