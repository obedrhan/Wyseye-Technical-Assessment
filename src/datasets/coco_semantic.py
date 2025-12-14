from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from pycocotools.coco import COCO

# ----------------------------------------------------------------
# Mapping between class names and integer indices for segmentation
# ----------------------------------------------------------------
CLASS_TO_INDEX = {
    "background": 0,
    "person": 1,
    "bicycle": 2,
    "car": 3,
    "motorcycle": 4,
    "bus": 5,
}

# Mapping COCO category IDs to human-readable names
COCO_ID_TO_NAME = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus"}

# Convert COCO category IDs to contiguous index values for mask labels
COCO_ID_TO_INDEX = {cid: CLASS_TO_INDEX[name] for cid, name in COCO_ID_TO_NAME.items()}


# ----------------------------------------------------------------
# Configuration dataclass for CocoSemanticSegmentation
# ----------------------------------------------------------------
@dataclass
class CocoSemanticConfig:
    """
    Stores configuration settings for semantic segmentation dataset.

    Attributes:
        coco_root: Base COCO directory containing images and annotations
        ann_path: Path to processed COCO annotation JSON
        image_size: Output resolution of image/mask after resize
        ignore_crowd: Whether to ignore crowd annotations (iscrowd=1)
        overlap_policy: Strategy for overlapping segments
        mask_cache_dir: Optional directory to cache generated masks
    """
    coco_root: Path
    ann_path: Path
    image_size: Tuple[int, int] = (512, 512)  # height, width
    ignore_crowd: bool = True
    overlap_policy: str = "largest_area_wins"
    mask_cache_dir: Optional[Path] = None


# ----------------------------------------------------------------
# Semantic segmentation dataset implementing torch.utils.data.Dataset
# ----------------------------------------------------------------
class CocoSemanticSegmentation(Dataset):
    """
    A PyTorch Dataset that returns:
      (image tensor, semantic mask tensor)

    The image tensor is [3,H,W] with values in [0,1].
    The mask tensor is [H,W] with integer class labels from 0..5.
    """

    def __init__(self, cfg: CocoSemanticConfig):
        """
        Load COCO processed annotations and optionally set up a cache directory for masks.
        """
        self.cfg = cfg

        # Ensure mask cache directory exists if provided
        if self.cfg.mask_cache_dir is not None:
            self.cfg.mask_cache_dir.mkdir(parents=True, exist_ok=True)

        # Load annotation JSON with pycocotools
        self.coco = COCO(str(self.cfg.ann_path))

        # Read the list of images directly from the JSON
        with open(self.cfg.ann_path, "r") as f:
            import json
            data = json.load(f)

        self.images = data["images"]
        self.id_list = [img["id"] for img in self.images]
        self.img_by_id = {img["id"]: img for img in self.images}

    def __len__(self):
        """
        Return number of images in the dataset.
        """
        return len(self.id_list)

    def _load_image_path(self, img_info: Dict) -> Path:
        """
        Resolve the actual file path for an image.

        Uses "source_split" if available to differentiate between
        train2017 and val2017 directories.
        """
        source = img_info.get("source_split", None)
        fname = img_info["file_name"]

        if source == "train2017":
            return self.cfg.coco_root / "train2017" / fname
        elif source == "val2017":
            return self.cfg.coco_root / "val2017" / fname

        # fallback if no source is stored
        p = self.cfg.coco_root / "train2017" / fname
        if p.exists():
            return p
        return self.cfg.coco_root / "val2017" / fname

    def _resize(self, img: Image.Image, mask: np.ndarray):
        """
        Resize both image and mask to configured output size.

        Uses bilinear interpolation for images and nearest
        neighbor for masks to preserve integer labels.
        """
        H, W = self.cfg.image_size
        img_r = img.resize((W, H), resample=Image.BILINEAR)
        mask_r = Image.fromarray(mask.astype(np.uint8)).resize((W, H), resample=Image.NEAREST)

        # Convert to PyTorch tensors
        img_t = torch.from_numpy(np.array(img_r)).float().permute(2, 0, 1) / 255.0
        mask_t = torch.from_numpy(np.array(mask_r)).long()
        return img_t, mask_t

    def _build_semantic_mask(self, img_id: int, img_h: int, img_w: int) -> np.ndarray:
        """
        Create the initial full-resolution semantic mask for an image.

        Iterates over COCO annotations and writes class indices
        into a numpy array.
        """
        ann_ids = self.coco.getAnnIds(imgIds=[img_id])
        anns = self.coco.loadAnns(ann_ids)

        # Initialize mask with background (0)
        mask = np.zeros((img_h, img_w), dtype=np.uint8)

        # If overlap policy is "largest_area_wins", sort annotations so
        # larger segments override smaller ones
        if self.cfg.overlap_policy == "largest_area_wins":
            anns = sorted(anns, key=lambda a: float(a.get("area", 0.0)))

        for ann in anns:
            # Skip crowd regions if configured to ignore them
            if self.cfg.ignore_crowd and ann.get("iscrowd", 0) == 1:
                continue

            coco_cat = int(ann["category_id"])
            if coco_cat not in COCO_ID_TO_INDEX:
                # Skip categories we don’t handle
                continue

            cls_idx = COCO_ID_TO_INDEX[coco_cat]
            m = self.coco.annToMask(ann).astype(bool)
            mask[m] = cls_idx  # write label to mask

        return mask

    def __getitem__(self, idx: int):
        """
        Return the (image, semantic mask) pair at dataset index idx.
        """
        img_id = int(self.id_list[idx])
        img_info = self.img_by_id[img_id]

        # Load image from correct directory
        img_path = self._load_image_path(img_info)
        img = Image.open(img_path).convert("RGB")

        cache_path = None
        if self.cfg.mask_cache_dir is not None:
            # mask cache uses image id PNG files
            cache_path = self.cfg.mask_cache_dir / f"{img_id}.png"

        # Attempt to load mask from cache if available
        if cache_path is not None and cache_path.exists():
            sem = np.array(Image.open(cache_path), dtype=np.uint8)
        else:
            # Build the mask from COCO annotations
            w, h = img.size
            sem = self._build_semantic_mask(img_id, h, w)
            # Save mask to cache if enabled
            if cache_path is not None:
                Image.fromarray(sem.astype(np.uint8)).save(cache_path)

        # Resize both image and mask to target resolution
        img_t, mask_t = self._resize(img, sem)

        # Clamp mask values (effective safety)
        mask_t = mask_t.clamp(min=0, max=5)

        return img_t, mask_t
