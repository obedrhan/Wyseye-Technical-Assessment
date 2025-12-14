from dataclasses import dataclass
from typing import Dict, Tuple, Optional
from pathlib import Path
import time
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


# =========================
# Config
# =========================
@dataclass
class TrainConfig:
    epochs: int = 10
    lr: float = 1e-3
    batch_size: int = 8
    num_workers: int = 4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_classes: int = 6
    use_amp: bool = False   # 🔒 default kapalı (NaN güvenliği)


# =========================
# Metrics
# =========================
@torch.no_grad()
def compute_confusion_matrix(
    pred: torch.Tensor, target: torch.Tensor, num_classes: int
) -> torch.Tensor:
    pred = pred.view(-1)
    target = target.view(-1)
    k = (target >= 0) & (target < num_classes)
    inds = num_classes * target[k] + pred[k]
    cm = torch.bincount(inds, minlength=num_classes**2)
    return cm.reshape(num_classes, num_classes)


@torch.no_grad()
def compute_miou_from_cm(cm: torch.Tensor) -> float:
    tp = torch.diag(cm).float()
    fp = cm.sum(0).float() - tp
    fn = cm.sum(1).float() - tp
    denom = tp + fp + fn
    iou = torch.where(denom > 0, tp / denom, torch.zeros_like(denom))
    return float(iou.mean().item())


# =========================
# Train one epoch
# =========================
def train_one_epoch(
    model,
    loader,
    optimizer,
    cfg: TrainConfig,
    epoch: int,
    scaler: Optional[torch.amp.GradScaler],
) -> float:
    model.train()
    total_loss = 0.0
    n = 0

    use_amp = (cfg.device == "cuda") and cfg.use_amp

    pbar = tqdm(loader, desc=f"Train {epoch}/{cfg.epochs}", leave=False)
    for img, mask in pbar:
        img = img.to(cfg.device, non_blocking=True)
        mask = mask.to(cfg.device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(img)
            loss = F.cross_entropy(logits, mask)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        bs = img.size(0)
        total_loss += loss.item() * bs
        n += bs
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(1, n)


# =========================
# Evaluation
# =========================
@torch.no_grad()
def evaluate(model, loader, cfg: TrainConfig, epoch: int) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    n = 0
    cm_total = torch.zeros(
        (cfg.num_classes, cfg.num_classes),
        device=cfg.device,
        dtype=torch.int64,
    )

    pbar = tqdm(loader, desc=f"Val   {epoch}/{cfg.epochs}", leave=False)
    for img, mask in pbar:
        img = img.to(cfg.device, non_blocking=True)
        mask = mask.to(cfg.device, non_blocking=True)

        logits = model(img)
        loss = F.cross_entropy(logits, mask)

        pred = torch.argmax(logits, dim=1)
        cm_total += compute_confusion_matrix(pred, mask, cfg.num_classes)

        bs = img.size(0)
        total_loss += loss.item() * bs
        n += bs
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    miou = compute_miou_from_cm(cm_total)
    return total_loss / max(1, n), miou


# =========================
# Fit (with best checkpoint)
# =========================
def fit(
    model,
    train_ds,
    val_ds,
    cfg: TrainConfig,
    save_dir=None,
    name: str = "model",
) -> Dict:

    print("Training on device:", cfg.device)

    if save_dir is not None:
        save_dir = Path(save_dir)

    best_miou = -1.0
    model = model.to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    pin = (cfg.device == "cuda")

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        persistent_workers=(cfg.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        persistent_workers=(cfg.num_workers > 0),
    )

    use_amp = (cfg.device == "cuda") and cfg.use_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_miou": [],
        "epoch_time": [],
    }

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()

        tr_loss = train_one_epoch(
            model, train_loader, optimizer, cfg, epoch, scaler
        )
        va_loss, va_miou = evaluate(model, val_loader, cfg, epoch)

        dt = time.time() - t0
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["val_miou"].append(va_miou)
        history["epoch_time"].append(dt)

        # ---- best checkpoint ----
        if save_dir is not None and va_miou > best_miou:
            best_miou = va_miou
            save_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_dir / f"{name}_best.pt")

        print(
            f"[{epoch:03d}/{cfg.epochs}] "
            f"train_loss={tr_loss:.4f} "
            f"val_loss={va_loss:.4f} "
            f"val_mIoU={va_miou:.4f} "
            f"time={dt:.1f}s"
        )

    # ---- last checkpoint ----
    if save_dir is not None:
        torch.save(model.state_dict(), save_dir / f"{name}_last.pt")

    return history
