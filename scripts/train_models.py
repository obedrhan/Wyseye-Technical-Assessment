from pathlib import Path
import sys

# ----------------------------------------------------------------
# Ensure the project root is in Python import path
# ----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import the dataset preparation helper
from scripts.prepareDataset import run_from_app


def main():
    """
    Main entrypoint for training both UNet and ResNetSeg models.
    This function handles dataset preparation, model initialization,
    training, checkpoint saving, and summary printing.
    """
    import torch

    # ----------------------------------------------------------------
    # Checkpoint directory setup
    # ----------------------------------------------------------------
    ckpt_dir = PROJECT_ROOT / "models" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------------
    # GPU availability check
    # ----------------------------------------------------------------
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # ----------------------------------------------------------------
    # Dataset JSON paths
    # ----------------------------------------------------------------
    coco_root = PROJECT_ROOT / "data" / "coco"
    ann_dir = coco_root / "processed_custom_split"
    train_json = ann_dir / "instances_custom_train.json"
    val_json = ann_dir / "instances_custom_val.json"

    # ----------------------------------------------------------------
    # Task 1: Run dataset preparation if necessary
    # ----------------------------------------------------------------
    print(">>> Task1 (dataset preparation)")
    if not train_json.exists() or not val_json.exists():
        print(">>> Dataset not found -> running prepareDataset")
        # Use helper to create custom split JSONs programmatically
        run_from_app(
            min_bbox_area=1024,
            excluded_val_class="bicycle",
            seed=42,
            val_ratio=0.2,
            download=False,
            visualize=False,
        )
        print(">>> Task1 done")
    else:
        print(">>> Task1 skip (dataset already prepared)")

    # ----------------------------------------------------------------
    # Task 2: Import training dependencies
    # ----------------------------------------------------------------
    print(">>> Task2 imports")
    from src.datasets.coco_semantic import CocoSemanticConfig, CocoSemanticSegmentation
    from src.models.unet import UNet
    from src.models.resnet_seg import ResNetSeg
    from src.train import TrainConfig, fit
    print(">>> Task2 imports OK")

    # ----------------------------------------------------------------
    # Build train & val dataset objects
    # ----------------------------------------------------------------
    print(">>> Building datasets")
    image_size = (256, 256)

    train_ds = CocoSemanticSegmentation(CocoSemanticConfig(
        coco_root=coco_root,
        ann_path=train_json,
        image_size=image_size,
        # cache directory for mask precomputation
        mask_cache_dir=coco_root / "mask_cache" / "train",
    ))
    val_ds = CocoSemanticSegmentation(CocoSemanticConfig(
        coco_root=coco_root,
        ann_path=val_json,
        image_size=image_size,
        mask_cache_dir=coco_root / "mask_cache" / "val",
    ))
    print(f">>> Train size: {len(train_ds)} | Val size: {len(val_ds)}")

    # ----------------------------------------------------------------
    # Training configuration for each model
    # ----------------------------------------------------------------
    cfg_unet = TrainConfig(
        epochs=3,            # number of training epochs for UNet
        lr=1e-3,             # learning rate
        batch_size=8,        # smaller batch for UNet to avoid OOM
        num_workers=0,
        num_classes=6,
        use_amp=False,       # disable mixed precision here
    )
    cfg_res = TrainConfig(
        epochs=3,            # more epochs for ResNetSeg
        lr=1e-3,
        batch_size=16,
        num_workers=0,
        num_classes=6,
        use_amp=False,
    )

    # ----------------------------------------------------------------
    # Model A: UNet Training
    # ----------------------------------------------------------------
    print("\n=== Training Model A: UNet ===")
    model_a = UNet(in_channels=3, num_classes=6)
    hist_a = fit(
        model_a,
        train_ds,
        val_ds,
        cfg_unet,
        save_dir=ckpt_dir,
        name="unet",
    )

    # ----------------------------------------------------------------
    # Model B: ResNetSeg Training
    # ----------------------------------------------------------------
    print("\n=== Training Model B: ResNetSeg ===")
    model_b = ResNetSeg(backbone="resnet18", num_classes=6, pretrained=True)
    hist_b = fit(
        model_b,
        train_ds,
        val_ds,
        cfg_res,
        save_dir=ckpt_dir,
        name="resnet",
    )

    # ----------------------------------------------------------------
    # Print summary function for training history
    # ----------------------------------------------------------------
    def summarize(name, hist):
        """
        Print a summary for training results:
        - Best mIoU
        - Epoch index with best performance
        - Average epoch time
        """
        best_miou = max(hist["val_miou"])
        best_epoch = hist["val_miou"].index(best_miou) + 1
        avg_time = sum(hist["epoch_time"]) / len(hist["epoch_time"])

        print(f"\n--- {name} Summary ---")
        print(f"Best val mIoU : {best_miou:.4f} (epoch {best_epoch})")
        print(f"Avg epoch time: {avg_time:.1f}s")

    # Display summaries for both models
    summarize("UNet", hist_a)
    summarize("ResNetSeg", hist_b)

    # Print checkpoint location information
    print("\nCheckpoints saved under:", ckpt_dir)


if __name__ == "__main__":
    # Execute main only when this script is run directly
    main()
