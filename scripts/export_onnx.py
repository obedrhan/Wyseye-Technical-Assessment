from pathlib import Path
import argparse
import sys
import torch

# project root
# Resolve the top-level project directory relative to this file
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    # Make sure the project root is in the Python import path
    sys.path.insert(0, str(PROJECT_ROOT))

# Import model definitions from your src folder
from src.models.unet import UNet
from src.models.resnet_seg import ResNetSeg


def export(model: torch.nn.Module, out_path: Path, h: int, w: int, dynamic_batch: bool):
    """
    Export a PyTorch model into ONNX format.

    Args:
        model: A PyTorch model instance.
        out_path: Path where the ONNX file will be written.
        h, w: Input height and width used to build a dummy input.
        dynamic_batch: If True, allow the ONNX model to accept dynamic batch size.
    """
    model.eval()  # Set model to evaluation mode

    # Create a dummy input tensor of shape [1, 3, h, w] for export tracing
    x = torch.randn(1, 3, h, w, dtype=torch.float32)

    # Optionally set dynamic axes for batch dimension
    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {"input": {0: "batch"}, "logits": {0: "batch"}}

    # Make sure the output directory exists
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Perform the ONNX export
    torch.onnx.export(
        model,
        x,
        str(out_path),
        export_params=True,         # Store trained parameter weights in the model
        opset_version=17,           # Use a specific ONNX opset version
        do_constant_folding=True,   # Enable constant folding optimization
        input_names=["input"],      # Name of input node
        output_names=["logits"],    # Name of output node
        dynamic_axes=dynamic_axes,  # Configure dynamic shapes if requested
    )

    # Inform the user that export was successful
    print(f"Exported ONNX -> {out_path}")


def main():
    # Build argument parser for command-line usage
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, default=256)
    ap.add_argument("--w", type=int, default=256)
    ap.add_argument("--dynamic_batch", action="store_true")
    ap.add_argument("--ckpt_dir", type=str, default="models/checkpoints")
    ap.add_argument("--out_dir", type=str, default="models")
    args = ap.parse_args()

    # Resolve checkpoint and output paths relative to project root
    ckpt_dir = PROJECT_ROOT / args.ckpt_dir
    out_dir = PROJECT_ROOT / args.out_dir

    # ---- UNet Export ----
    # Create model instance matching training architecture
    unet = UNet(in_channels=3, num_classes=6)

    # Find the best checkpoint selected during training
    unet_ckpt = ckpt_dir / "unet_best.pt"
    if not unet_ckpt.exists():
        # If the checkpoint is missing, raise an error
        raise FileNotFoundError(f"Missing: {unet_ckpt}")

    # Load weights into model
    # Using weights_only=True limits what torch.load can do,
    # avoiding loading arbitrary objects for security.
    unet.load_state_dict(
        torch.load(unet_ckpt, map_location="cpu", weights_only=True)
    )

    # Export to ONNX
    export(unet, out_dir / "unet_model.onnx", args.h, args.w, args.dynamic_batch)

    # ---- ResNetSeg Export ----
    # Create model for ResNet based segmentation
    # Note: pretrained=False because we load the custom-trained weights
    resnet = ResNetSeg(backbone="resnet18", num_classes=6, pretrained=False)

    # Locate best ResNet checkpoint
    resnet_ckpt = ckpt_dir / "resnet_best.pt"
    if not resnet_ckpt.exists():
        raise FileNotFoundError(f"Missing: {resnet_ckpt}")

    # Load the checkpoint
    resnet.load_state_dict(
        torch.load(resnet_ckpt, map_location="cpu", weights_only=True)
    )

    # Export ResNet to ONNX format
    export(resnet, out_dir / "resnet_model.onnx", args.h, args.w, args.dynamic_batch)

    # Print expected output artifacts for user confirmation
    print("\nExpected outputs:")
    print(" - models/unet_model.onnx")
    print(" - models/resnet_model.onnx")


if __name__ == "__main__":
    # Run the script entrypoint
    main()
