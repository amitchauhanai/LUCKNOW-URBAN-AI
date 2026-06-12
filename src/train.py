import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(os.path.dirname(__file__))
from config import CLASS_NAMES, NUM_CLASSES
from dataset import LucknowDataset, build_transforms, make_file_splits
from metrics import metrics_from_confusion_matrix, update_confusion_matrix
from models import build_model


def parse_args():
    p = argparse.ArgumentParser(description="Train LUCKNOW-URBAN-AI semantic segmentation models.")
    p.add_argument("--images", required=True, help="Directory containing RGB image tiles.")
    p.add_argument("--masks", required=True, help="Directory containing single-channel class-id masks.")
    p.add_argument("--architecture", default="segformer-b5", choices=["segformer-b5", "unet", "deeplabv3+", "mask2former"])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=6e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--balanced", action="store_true", help="Use weighted sampler to balance foreground-heavy tiles")
    p.add_argument("--use-focal", action="store_true", help="Use focal loss instead of cross-entropy")
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--encoder", default="resnet34", help="Encoder for U-Net/DeepLabV3+.")
    p.add_argument("--save-dir", default="experiments/segformer_b5")
    p.add_argument("--class-weights", nargs="*", type=float, help="Optional six class weights.")
    return p.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def forward_logits(model, images, target_hw):
    logits = model(images)
    if logits.shape[-2:] != target_hw:
        logits = F.interpolate(logits, size=target_hw, mode="bilinear", align_corners=False)
    return logits


def _count_classes_in_dir(mask_dir, files, num_classes):
    import numpy as _np
    counts = _np.zeros(num_classes, dtype=_np.int64)
    for f in files:
        mp = Path(mask_dir) / f
        if not mp.exists():
            matches = list(Path(mask_dir).glob(f"{Path(f).stem}.*"))
            mp = matches[0] if matches else mp
        try:
            m = _np.array(__import__('cv2').imread(str(mp), 0))
            if m is None:
                continue
            h = _np.bincount(m.flatten().astype(_np.int64), minlength=num_classes)
            counts += h[:num_classes]
        except Exception:
            continue
    return counts


class FocalLoss(torch.nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.weight = weight
        self.gamma = gamma

    def forward(self, logits, target):
        ce = torch.nn.functional.cross_entropy(logits, target, weight=self.weight, reduction='none')
        pt = torch.exp(-ce)
        loss = ((1 - pt) ** self.gamma) * ce
        return loss.mean()


def run_epoch(model, loader, device, criterion, optimizer=None):
    is_train = optimizer is not None
    model.train(is_train)
    hist = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    total_loss = 0.0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, masks in tqdm(loader, leave=False):
            images = images.to(device)
            masks = masks.to(device)

            logits = forward_logits(model, images, masks.shape[-2:])
            loss = criterion(logits, masks)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
            hist = update_confusion_matrix(hist, masks.detach().cpu().numpy(), preds, NUM_CLASSES)

    metrics = metrics_from_confusion_matrix(hist)
    metrics["loss"] = total_loss / max(len(loader.dataset), 1)
    return metrics, hist


def save_metrics_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["epoch", "train_loss", "val_loss", "val_pixel_accuracy", "val_miou", "val_macro_f1"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_class_table(path, metrics):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "class_name", "iou", "precision", "recall", "f1"])
        for i, name in enumerate(CLASS_NAMES):
            writer.writerow([i, name, metrics["iou"][i], metrics["precision"][i], metrics["recall"][i], metrics["f1"][i]])


def main():
    args = parse_args()
    set_seed(args.seed)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_files, val_files = make_file_splits(args.images, args.val_ratio, args.seed)

    image_size = (args.image_size, args.image_size)
    train_dataset = LucknowDataset(args.images, args.masks, image_size=image_size, transform=build_transforms(image_size, True), files=train_files)
    val_dataset = LucknowDataset(args.images, args.masks, image_size=image_size, transform=build_transforms(image_size, False), files=val_files)

    # Optionally use a weighted sampler to balance tiles
    if args.balanced:
        # compute per-image foreground fraction to upsample images with more foreground
        import numpy as _np
        weights = []
        for f in train_files:
            mp = Path(args.masks) / f
            if not mp.exists():
                # try other extensions
                matches = list(Path(args.masks).glob(f"{Path(f).stem}.*"))
                mp = matches[0] if matches else mp
            try:
                m = _np.array(__import__('cv2').imread(str(mp), 0))
                if m is None:
                    fg_frac = 0.0
                else:
                    fg_frac = 1.0 - (m.flatten() == 0).sum() / max(m.size, 1)
            except Exception:
                fg_frac = 0.0
            weights.append(1.0 / (fg_frac + 1e-6))
        from torch.utils.data import WeightedRandomSampler
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers, pin_memory=True)
    else:
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = build_model(args.architecture, NUM_CLASSES, encoder_name=args.encoder).to(device)
    # compute class weights from training masks if not provided
    if args.class_weights:
        weights = torch.tensor(args.class_weights, dtype=torch.float32, device=device)
    else:
        # estimate from train split
        counts = _count_classes_in_dir(args.masks, train_files, NUM_CLASSES)
        counts = np.array(counts, dtype=float)
        counts = counts + 1e-6
        inv = 1.0 / counts
        inv = inv / inv.mean()
        weights = torch.tensor(inv, dtype=torch.float32, device=device)

    if args.use_focal:
        criterion = FocalLoss(weight=weights, gamma=args.focal_gamma)
    else:
        criterion = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    best_miou = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}")
        train_metrics, _ = run_epoch(model, train_loader, device, criterion, optimizer)
        val_metrics, val_hist = run_epoch(model, val_loader, device, criterion)
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
            "val_pixel_accuracy": val_metrics["pixel_accuracy"],
            "val_miou": val_metrics["miou"],
            "val_macro_f1": val_metrics["macro_f1"],
        }
        history.append(row)
        print(
            f"train_loss={row['train_loss']:.4f} val_loss={row['val_loss']:.4f} "
            f"mIoU={row['val_miou']:.4f} macro_F1={row['val_macro_f1']:.4f}"
        )

        checkpoint = {
            "model_state": model.state_dict(),
            "architecture": args.architecture,
            "num_classes": NUM_CLASSES,
            "class_names": CLASS_NAMES,
            "epoch": epoch,
            "metrics": row,
        }
        torch.save(checkpoint, save_dir / "last.pth")
        if val_metrics["miou"] > best_miou:
            best_miou = val_metrics["miou"]
            torch.save(checkpoint, save_dir / "best.pth")
            np.savetxt(save_dir / "confusion_matrix.csv", val_hist.astype(int), fmt="%d", delimiter=",")
            save_class_table(save_dir / "class_metrics.csv", val_metrics)

        save_metrics_csv(save_dir / "history.csv", history)

    print(f"Best validation mIoU: {best_miou:.4f}")


if __name__ == "__main__":
    main()
