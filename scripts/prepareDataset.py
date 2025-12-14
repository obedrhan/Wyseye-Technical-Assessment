"""
COCO 2017 5-class Instance Segmentation Dataset Preparation (Custom Split)

Purpose:
- Target classes: car, person, bicycle, motorcycle, bus
- Filter: remove small bbox area
- Keep images with at least 2 target classes
- Train/val split with seed
- Exclude one class from validation
- Save COCO-format JSONs
- Optionally visualize and plot class distributions

Run example:
python prepare_coco_5class.py --data_dir ./data/coco --min_bbox_area 1024 \
  --val_ratio 0.2 --excluded_val_class bicycle --seed 42
"""

import os
import json
import argparse
import numpy as np
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from tqdm import tqdm
import requests
import zipfile

from pycocotools.coco import COCO

from pathlib import Path

# ----------------------------------------------------------------
# Helper: Locate project root relative to this script
# ----------------------------------------------------------------
def get_project_root() -> Path:
    # The project root is one level above scripts/
    return Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------
# Target classes configuration
# ----------------------------------------------------------------
TARGET_CLASSES = ['car', 'person', 'bicycle', 'motorcycle', 'bus']
TARGET_CLASS_IDS = {
    'person': 1,
    'bicycle': 2,
    'car': 3,
    'motorcycle': 4,
    'bus': 6
}
# Reverse mapping from COCO category ids to names
ID_TO_NAME = {v: k for k, v in TARGET_CLASS_IDS.items()}


# ----------------------------------------------------------------
# Main Class: COCO Dataset Preparation
# ----------------------------------------------------------------
class COCODatasetPreparation:
    def __init__(
        self,
        data_dir='./data/coco',
        min_bbox_area=1024,
        excluded_val_class='bicycle',
        seed=42,
        val_ratio=0.2,
    ):
        """
        Initialize dataset preparation context.

        Args:
            data_dir: root path to COCO data
            min_bbox_area: filter threshold
            excluded_val_class: class to remove from val only
            seed: seed for deterministic split
            val_ratio: fraction of images to allocate to val
        """
        self.data_dir = Path(data_dir)
        self.min_bbox_area = int(min_bbox_area)
        self.excluded_val_class = excluded_val_class
        self.seed = int(seed)
        self.val_ratio = float(val_ratio)

        # deterministic random generator
        self.rng = np.random.RandomState(self.seed)

        # COCO structure
        self.annotations_dir = self.data_dir / 'annotations'
        self.train_img_dir = self.data_dir / 'train2017'
        self.val_img_dir = self.data_dir / 'val2017'

        # output directories for processed split
        self.output_dir = self.data_dir / 'processed_custom_split'
        self.viz_dir = self.output_dir / 'visualizations'
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.viz_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------
    # Optional: Download COCO
    # -------------------------
    def download_coco(self):
        """
        Downloads COCO train/val images and annotations if not present.
        """
        print("Downloading COCO 2017 dataset...")

        urls = {
            'train_images': 'http://images.cocodataset.org/zips/train2017.zip',
            'val_images': 'http://images.cocodataset.org/zips/val2017.zip',
            'annotations': 'http://images.cocodataset.org/annotations/annotations_trainval2017.zip'
        }

        for name, url in urls.items():
            zip_path = self.data_dir / f"{name}.zip"

            # skip if already exists
            if name == 'train_images' and self.train_img_dir.exists():
                print(f"{name} already exists, skipping.")
                continue
            if name == 'val_images' and self.val_img_dir.exists():
                print(f"{name} already exists, skipping.")
                continue
            if name == 'annotations' and self.annotations_dir.exists():
                print(f"{name} already exists, skipping.")
                continue

            self.data_dir.mkdir(parents=True, exist_ok=True)
            print(f"Downloading {name}...")
            self._download_file(url, zip_path)

            print(f"Extracting {name}...")
            with zipfile.ZipFile(zip_path, 'r') as zf:
                zf.extractall(self.data_dir)
            zip_path.unlink()
            print(f"{name} ready")

    def _download_file(self, url, destination):
        """
        Downloads a URL to a local file, shows a progress bar.
        """
        response = requests.get(url, stream=True)
        response.raise_for_status()
        total = int(response.headers.get('content-length', 0))
        chunk_size = 8192

        with open(destination, 'wb') as f, tqdm(total=total, unit='B', unit_scale=True) as pbar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))

    # -------------------------
    # Build unified pool of images + annotations
    # -------------------------
    def _load_coco_pair(self):
        """
        Loads COCO train and val annotation JSONs using pycocotools.
        Merges info/licenses so output JSONs can reference correct metadata.
        """
        ann_train = self.annotations_dir / 'instances_train2017.json'
        ann_val = self.annotations_dir / 'instances_val2017.json'
        if not ann_train.exists() or not ann_val.exists():
            raise FileNotFoundError("COCO annotations not found.")

        coco_train = COCO(str(ann_train))
        coco_val = COCO(str(ann_val))

        # load raw JSON content for info/licenses
        with open(ann_train, 'r') as f:
            raw_train = json.load(f)
        with open(ann_val, 'r') as f:
            raw_val = json.load(f)

        # merge info metadata
        merged_info = raw_train.get('info', {}) or raw_val.get('info', {})
        merged_licenses = raw_train.get('licenses', []) or raw_val.get('licenses', [])

        return coco_train, coco_val, merged_info, merged_licenses

    def _gather_pool(self, coco_train, coco_val):
        """
        Pools images and annotations globally:
        - ensures image ids do not collide by applying an offset for val
        - collects annotations from train+val
        Returns:
          pool_images: global_id -> image info
          pool_anns: list of (global_id, annotation dict, source_split)
        """
        target_cat_ids = [TARGET_CLASS_IDS[c] for c in TARGET_CLASSES]

        # collect train image ids
        train_img_ids = set()
        for cid in target_cat_ids:
            train_img_ids.update(coco_train.getImgIds(catIds=[cid]))

        # collect val image ids
        val_img_ids = set()
        for cid in target_cat_ids:
            val_img_ids.update(coco_val.getImgIds(catIds=[cid]))

        # create a safe offset so val ids won't collide with train
        max_train_id = max(train_img_ids) if train_img_ids else 0
        offset = max_train_id + 1_000_000

        pool_images = {}
        pool_anns = []

        # iterate train
        for img_id in train_img_ids:
            img = coco_train.loadImgs(img_id)[0].copy()
            img['source_split'] = 'train2017'
            img['source_image_id'] = img_id
            img['id'] = img_id
            pool_images[img['id']] = img

            ann_ids = coco_train.getAnnIds(imgIds=img_id, catIds=target_cat_ids)
            anns = coco_train.loadAnns(ann_ids)
            for ann in anns:
                pool_anns.append((img['id'], ann, 'train2017'))

        # iterate val
        for img_id in val_img_ids:
            img = coco_val.loadImgs(img_id)[0].copy()
            img['source_split'] = 'val2017'
            img['source_image_id'] = img_id
            img['id'] = img_id + offset  # apply global offset
            pool_images[img['id']] = img

            ann_ids = coco_val.getAnnIds(imgIds=img_id, catIds=target_cat_ids)
            anns = coco_val.loadAnns(ann_ids)
            for ann in anns:
                pool_anns.append((img['id'], ann, 'val2017'))

        return pool_images, pool_anns

    # -------------------------
    # Filtering logic
    # -------------------------
    def _filter_annotations(self, pool_images, pool_anns):
        """
        Filter collected annotations by:
        - keeping only target classes
        - enforcing a minimum bbox area threshold
        Returns:
          image_to_anns_after: filtered mapping
          stats_before: count of annotations before filtering
          stats_after: count after filtering
        """
        target_cat_ids = set(TARGET_CLASS_IDS.values())
        stats_before = defaultdict(int)
        stats_after = defaultdict(int)

        image_to_anns_before = defaultdict(list)
        for gid, ann, _src in pool_anns:
            if ann.get('category_id') in target_cat_ids:
                cname = ID_TO_NAME[ann['category_id']]
                stats_before[cname] += 1
                image_to_anns_before[gid].append(ann)

        image_to_anns_after = defaultdict(list)
        for gid, anns in image_to_anns_before.items():
            for ann in anns:
                bbox = ann.get('bbox', None)
                if not bbox or len(bbox) != 4:
                    continue
                # compute area and filter
                area = float(bbox[2]) * float(bbox[3])
                if area < self.min_bbox_area:
                    continue

                # do NOT mutate original, copy instead
                ann_new = ann.copy()
                ann_new['image_id'] = gid  # global id
                image_to_anns_after[gid].append(ann_new)

                cname = ID_TO_NAME[ann_new['category_id']]
                stats_after[cname] += 1

        return image_to_anns_after, stats_before, stats_after

    def _keep_images_with_at_least_2_classes(self, image_to_anns):
        """
        Enforce that image must contain at least 2 distinct classes
        after filtering to keep it in the final pool.
        """
        kept = {}
        for gid, anns in image_to_anns.items():
            if not anns:
                continue
            classes = {ID_TO_NAME[a['category_id']] for a in anns}
            if len(classes) >= 2:
                kept[gid] = anns
        return kept

    # -------------------------
    # Split train/val
    # -------------------------
    def _split_train_val(self, kept_image_to_anns):
        """
        Split remaining images into train and validation sets.

        This uses a deterministic shuffle based on the provided seed,
        and splits according to self.val_ratio.
        """
        img_ids = np.array(sorted(list(kept_image_to_anns.keys())), dtype=np.int64)
        self.rng.shuffle(img_ids)

        n_total = len(img_ids)
        n_val = int(round(n_total * self.val_ratio))
        # ensure at least one validation if more than 1
        n_val = max(1, n_val) if n_total > 1 else 0

        val_ids = set(img_ids[:n_val].tolist())
        train_ids = set(img_ids[n_val:].tolist())

        train_map = {gid: kept_image_to_anns[gid] for gid in train_ids}
        val_map = {gid: kept_image_to_anns[gid] for gid in val_ids}
        return train_map, val_map

    def _exclude_class_from_val(self, val_map):
        """
        Remove all annotations of the excluded class from the validation set only.
        After removal, enforce the >=2 class constraint again.
        """
        excluded = self.excluded_val_class

        new_val = {}
        for gid, anns in val_map.items():
            # drop annotations of excluded class
            filtered = [a for a in anns if ID_TO_NAME[a['category_id']] != excluded]
            if not filtered:
                continue
            classes = {ID_TO_NAME[a['category_id']] for a in filtered}
            if len(classes) >= 2:
                new_val[gid] = filtered

        return new_val

    # -------------------------
    # Write COCO JSON
    # -------------------------
    def _write_coco_json(self, out_path, pool_images, image_to_anns, info, licenses, remove_excluded_category=False):
        """
        Write a new COCO-format JSON annotation file for the given split.

        Arguments:
            out_path: where to write the JSON
            pool_images: global pool of images
            image_to_anns: mapping of global ids to annotations
            info: COCO info block (metadata)
            licenses: COCO licenses block
            remove_excluded_category: if True, skip the excluded class in categories
        """
        target_cat_ids = [TARGET_CLASS_IDS[c] for c in TARGET_CLASSES]

        categories = []
        for cid in target_cat_ids:
            cname = ID_TO_NAME[cid]
            if remove_excluded_category and cname == self.excluded_val_class:
                continue
            # minimal stable category record
            categories.append({"id": cid, "name": cname, "supercategory": "none"})

        images = []
        annotations = []
        ann_id = 1

        for gid, anns in image_to_anns.items():
            img = pool_images[gid].copy()
            img['id'] = gid  # global id retained
            images.append(img)

            for a in anns:
                a_new = a.copy()
                a_new['id'] = ann_id
                a_new['image_id'] = gid
                annotations.append(a_new)
                ann_id += 1

        coco_out = {
            "info": info if info is not None else {},
            "licenses": licenses if licenses is not None else [],
            "images": images,
            "annotations": annotations,
            "categories": categories,
        }

        # write JSON to disk
        with open(out_path, 'w') as f:
            json.dump(coco_out, f)
        return coco_out

    # -------------------------
    # Statistics helpers
    # -------------------------
    def _count_stats(self, image_to_anns):
        """
        Count annotations per class for a given split.
        """
        stats = defaultdict(int)
        for _gid, anns in image_to_anns.items():
            for a in anns:
                cname = ID_TO_NAME[a['category_id']]
                stats[cname] += 1
        return stats

    # -------------------------
    # Visualization utilities
    # -------------------------
    def visualize_samples(self, coco_json_path, num_samples=5):
        """
        Randomly visualize samples from a COCO JSON.
        Shows images with masks and bboxes overlaid.
        """
        coco = COCO(str(coco_json_path))
        with open(coco_json_path, 'r') as f:
            data = json.load(f)

        img_ids = [img['id'] for img in data['images']]
        if not img_ids:
            print(f"No images to visualize for {coco_json_path}")
            return

        # pick random subset to visualize
        pick = self.rng.choice(img_ids, size=min(num_samples, len(img_ids)), replace=False)

        for i, gid in enumerate(pick, start=1):
            img_info = coco.loadImgs([int(gid)])[0]
            src = img_info.get('source_split', None)
            fname = img_info['file_name']

            if src == 'train2017':
                img_path = self.train_img_dir / fname
            elif src == 'val2017':
                img_path = self.val_img_dir / fname
            else:
                # fallback if source info is missing
                img_path = self.train_img_dir / fname
                if not img_path.exists():
                    img_path = self.val_img_dir / fname

            if not img_path.exists():
                print(f"Missing image file: {img_path}")
                continue

            img = plt.imread(str(img_path))
            ann_ids = coco.getAnnIds(imgIds=[int(gid)])
            anns = coco.loadAnns(ann_ids)

            fig, ax = plt.subplots(1, 1, figsize=(10, 8))
            ax.imshow(img)
            ax.axis('off')
            ax.set_title(f"{Path(coco_json_path).stem} | {len(anns)} instances")

            colors = plt.cm.rainbow(np.linspace(0, 1, max(1, len(anns))))

            for ann, color in zip(anns, colors):
                # draw mask overlay
                try:
                    m = coco.annToMask(ann)
                    colored = np.zeros_like(img, dtype=np.float32)
                    if colored.ndim == 2:
                        continue
                    colored[..., 0] = m * color[0]
                    colored[..., 1] = m * color[1]
                    colored[..., 2] = m * color[2]
                    ax.imshow(colored, alpha=0.5)
                except Exception:
                    pass

                # draw bbox
                bbox = ann.get('bbox', None)
                if bbox and len(bbox) == 4:
                    rect = patches.Rectangle(
                        (bbox[0], bbox[1]), bbox[2], bbox[3],
                        linewidth=2, edgecolor=color, facecolor='none'
                    )
                    ax.add_patch(rect)
                    cname = ID_TO_NAME.get(ann['category_id'], str(ann['category_id']))
                    ax.text(
                        bbox[0], max(0, bbox[1] - 5),
                        cname,
                        color='white', fontsize=10,
                        bbox=dict(boxstyle='round', facecolor=color, alpha=0.7)
                    )

            out = self.viz_dir / f"{Path(coco_json_path).stem}_sample_{i}.png"
            plt.tight_layout()
            plt.savefig(out, dpi=150, bbox_inches='tight')
            plt.close()

        print(f"Visualizations saved to: {self.viz_dir}")

    def plot_statistics(self, stats_before, stats_after, out_path):
        """
        Plot before/after statistics for instance counts per class.
        """
        classes = TARGET_CLASSES

        def _bars(ax, stats, title):
            vals = [stats.get(c, 0) for c in classes]
            bars = ax.bar(classes, vals, alpha=0.8, edgecolor='black')
            ax.set_title(title)
            ax.set_ylabel("Instances")
            ax.grid(axis='y', alpha=0.3)
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width()/2, h, f"{int(h)}", ha='center', va='bottom', fontsize=9)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        _bars(axes[0], stats_before, "Before Filtering (pool)")
        _bars(axes[1], stats_after, "After Filtering (final)")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close()

    # -------------------------
    # Pipeline entry function
    # -------------------------
    def run(self, download=False, visualize=True, num_viz_samples=5):
        """
        Orchestrates the dataset preparation pipeline end-to-end:
        - optional download
        - build pool
        - filter
        - split
        - exclude class from val
        - save JSONs
        - plot statistics
        - optional visualizations
        """
        print("COCO 2017 5-class Preparation (Custom Split)")

        if download:
            self.download_coco()

        coco_train, coco_val, info, licenses = self._load_coco_pair()
        pool_images, pool_anns = self._gather_pool(coco_train, coco_val)

        image_to_anns, stats_before, stats_after_bbox = self._filter_annotations(pool_images, pool_anns)
        kept = self._keep_images_with_at_least_2_classes(image_to_anns)

        train_map, val_map = self._split_train_val(kept)
        val_map_excluded = self._exclude_class_from_val(val_map)

        stats_train = self._count_stats(train_map)
        stats_val = self._count_stats(val_map_excluded)

        # write final JSON files
        train_out = self.output_dir / "instances_custom_train.json"
        val_out = self.output_dir / "instances_custom_val.json"

        self._write_coco_json(
            train_out, pool_images, train_map, info, licenses,
            remove_excluded_category=False
        )
        self._write_coco_json(
            val_out, pool_images, val_map_excluded, info, licenses,
            remove_excluded_category=True
        )

        # write summary to disk
        summary_path = self.output_dir / "summary.txt"
        with open(summary_path, "w") as f:
            f.write("COCO 5-class custom split summary\n")
            f.write("=" * 60 + "\n")
            f.write(f"Target classes: {TARGET_CLASSES}\n")
            f.write(f"Min bbox area: {self.min_bbox_area}\n")
            f.write(f"Val ratio: {self.val_ratio}\n")
            f.write(f"Seed: {self.seed}\n")
            f.write(f"Excluded from val: {self.excluded_val_class}\n\n")

            f.write("DATASET OVERVIEW\n")
            f.write("-" * 60 + "\n")
            f.write(f"Pool images: {len(pool_images)}\n")
            f.write(f"After bbox filter images (with >=1 ann): {len([k for k,v in image_to_anns.items() if len(v)>0])}\n")
            f.write(f"After >=2 classes filter images: {len(kept)}\n")
            f.write(f"Train images: {len(train_map)}\n")
            f.write(f"Val images (after exclusion + >=2 classes): {len(val_map_excluded)}\n\n")

            f.write("Train instances per class:\n")
            for c in TARGET_CLASSES:
                f.write(f"  {c}: {stats_train.get(c,0)}\n")
            f.write("\nVal instances per class:\n")
            for c in TARGET_CLASSES:
                f.write(f"  {c}: {stats_val.get(c,0)}\n")

        print(f"\nJSONs written to: {self.output_dir}")
        print(f"Summary written to: {summary_path}")

        # plot stats
        stats_plot = self.output_dir / "class_distribution.png"
        self.plot_statistics(stats_before, stats_after_bbox, stats_plot)
        print(f"Statistics plot saved to: {stats_plot}")

        # optionally visualize
        if visualize:
            self.visualize_samples(train_out, num_samples=num_viz_samples)
            self.visualize_samples(val_out, num_samples=num_viz_samples)


# -------------------------
# Utility for import from training code
# -------------------------
def run_from_app(
    min_bbox_area=1024,
    excluded_val_class='bicycle',
    seed=42,
    val_ratio=0.2,
    download=False,
    visualize=False,
    num_viz_samples=5,
    data_dir=None,
):
    """
    Helper function to call dataset preparation from another script.
    This is how training code calls the pipeline programmatically.
    """
    project_root = get_project_root()

    if data_dir is None:
        data_dir = project_root / 'data' / 'coco'
    else:
        data_dir = Path(data_dir)

    preparer = COCODatasetPreparation(
        data_dir=str(data_dir),
        min_bbox_area=min_bbox_area,
        excluded_val_class=excluded_val_class,
        seed=seed,
        val_ratio=val_ratio,
    )
    preparer.run(download=download, visualize=visualize, num_viz_samples=num_viz_samples)


# -------------------------
# Main script entrypoint
# -------------------------
def main():
    """
    Command-line entrypoint for dataset preparation script.
    Parses arguments and runs the pipeline.
    """
    project_root = get_project_root()

    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default=str(project_root / 'data'/ 'coco'))
    parser.add_argument('--min_bbox_area', type=int, default=1024)
    parser.add_argument('--excluded_val_class', type=str, default='bicycle', choices=TARGET_CLASSES)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--val_ratio', type=float, default=0.2)
    parser.add_argument('--download', action='store_true', help='Download COCO if missing')
    parser.add_argument('--num_viz_samples', type=int, default=5)
    parser.add_argument('--no_visualize', action='store_true')

    args = parser.parse_args()

    prep = COCODatasetPreparation(
        data_dir=args.data_dir,
        min_bbox_area=args.min_bbox_area,
        excluded_val_class=args.excluded_val_class,
        seed=args.seed,
        val_ratio=args.val_ratio
    )
    # Run full pipeline with parsed options
    prep.run(download=args.download, visualize=not args.no_visualize, num_viz_samples=args.num_viz_samples)


# -------------------------
# Run script if executed
# -------------------------
if __name__ == '__main__':
    main()