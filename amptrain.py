import os
import sqlite3
import warnings
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image, ImageFile
from tqdm import tqdm
from torchmetrics.classification import MultilabelAveragePrecision
import random
from collections import defaultdict
import torch.nn.functional as F


# Suppress PIL warnings (including palette/transparency warnings)
warnings.filterwarnings("ignore", category=UserWarning,
                        module="PIL.TiffImagePlugin")
warnings.filterwarnings("ignore", category=UserWarning, module="PIL.Image")
warnings.filterwarnings("ignore", category=UserWarning, module="PIL")
ImageFile.LOAD_TRUNCATED_IMAGES = True



class ResidualHead(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.norm = nn.LayerNorm(in_features)
        self.fc1 = nn.Linear(in_features, in_features)
        self.act = nn.GELU()
        self.drop = nn.Dropout(0.3)
        self.fc2 = nn.Linear(in_features, in_features)
        self.out = nn.Linear(in_features, num_classes)
        nn.init.xavier_uniform_(self.out.weight)

    def forward(self, x):
        x = self.norm(x)
        residual = x
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = x + residual
        return self.out(x)


class AsymmetricLoss(torch.nn.Module):
    def __init__(self, gamma_neg=4, gamma_pos=1, clip=0.05, eps=1e-8,
                 class_weights=None, smoothing=0.0):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps
        self.class_weights = class_weights
        self.smoothing = smoothing

    def forward(self, logits, targets):
        # Force float32 for stability (important for AMP)
        logits = logits.float()
        targets = targets.float()

        # Apply label smoothing if enabled
        if self.smoothing > 0:
            targets = targets * (1 - self.smoothing) + 0.5 * self.smoothing

        # Stable BCE with logits
        bce_loss = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none"
        )

        # Compute probabilities with clipping to avoid extreme focusing weights
        probs = torch.sigmoid(logits)
        probs = torch.clamp(probs, self.clip, 1 - self.clip)

        # Asymmetric focusing weights
        pos_weight = (1 - probs) ** self.gamma_pos
        neg_weight = probs ** self.gamma_neg

        # Combine weights depending on target
        asymmetric_weight = targets * pos_weight + (1 - targets) * neg_weight

        loss = asymmetric_weight * bce_loss

        # Optional class weighting
        if self.class_weights is not None:
            loss = loss * self.class_weights.to(loss.device)

        return loss.mean()

class MAPMeter:
    def __init__(self, num_classes, device):
        self.metric = MultilabelAveragePrecision(
            num_labels=num_classes,
            average="macro"
        ).to(device)

    def add(self, outputs, targets):
        probs = torch.sigmoid(outputs).detach().cpu()
        targets = targets.detach().cpu().int()
        self.metric.update(probs, targets)

    def compute(self):
        return self.metric.compute().item()

    def reset(self):
        self.metric.reset()


def sanitize_win_path(path):
    return path.replace("'", "").replace('"', '')


def load_classes(classes_file):
    with open(classes_file, 'r') as file:
        return [line.strip() for line in file if line.strip()]

def compute_and_save_class_stats(dataset, classes, save_path, max_weight=3.0):
    num_classes = len(classes)
    class_counts = torch.zeros(num_classes)
    total_samples = len(dataset.rows)

    print("Computing class frequency statistics (fast DB scan)...")

    class_to_idx = dataset.class_to_idx
    rows = dataset.rows  # local reference (faster)

    for _, tag_string in tqdm(rows, desc="Scanning tag strings"):
        tags = tag_string.split()
        idxs = [class_to_idx[tag] for tag in tags if tag in class_to_idx]
        if idxs:
            class_counts[idxs] += 1

    class_freq = class_counts / total_samples
    class_weights = torch.clamp(1.0 / (class_freq + 1e-6), max=max_weight)

    safe_freq = torch.clamp(class_freq, min=1e-4, max=1 - 1e-4)
    bias_init = torch.log(safe_freq / (1 - safe_freq)) + 0.2

    stats = {
        "class_freq": class_freq,
        "class_weights": class_weights,
        "bias_init": bias_init,
        "total_samples": total_samples
    }

    torch.save(stats, save_path)
    print(f"Saved class stats to {save_path}")
    return stats


def set_train_phase(model, phase, model_arch="resnet101"):
    # phase = 1 (head only), 2 (last block), 3 (full)

    for name, param in model.named_parameters():
        param.requires_grad = False

    # Always train head
    for name, param in model.named_parameters():
        if "fc" in name or "classifier" in name or "head" in name:
            param.requires_grad = True

    if phase >= 2:
        # Architecture-specific unfreezing
        last_block_patterns = {
            "resnet": ["layer4"],
            "convnext": ["features.7", "stages.3"],
            "swin": ["layers.3", "features.3"],
            "efficientnet": ["features.7", "blocks.6"]
        }

        for name, param in model.named_parameters():
            for patterns in last_block_patterns.values():
                if any(pattern in name for pattern in patterns):
                    param.requires_grad = True

    if phase >= 3:
        for param in model.parameters():
            param.requires_grad = True

def aggregate_metrics(tp, fp, fn, eps=1e-12):
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    return precision.mean().item(), recall.mean().item(), f1.mean().item()


def calculate_batch_metrics(outputs, labels):
    with torch.no_grad():
        preds = (torch.sigmoid(outputs) > 0.5).float()
        tp = (preds * labels).sum(dim=0)
        fp = (preds * (1 - labels)).sum(dim=0)
        fn = ((1 - preds) * labels).sum(dim=0)
        return tp, fp, fn


def aggregate_micro_metrics(tp, fp, fn, eps=1e-12):
    tp_sum = tp.sum()
    fp_sum = fp.sum()
    fn_sum = fn.sum()

    precision = tp_sum / (tp_sum + fp_sum + eps)
    recall = tp_sum / (tp_sum + fn_sum + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    return precision.item(), recall.item(), f1.item()


def compute_accuracy(preds, labels):
    return (preds == labels).float().sum().item() / labels.numel()


def detect_db_schema(db_path):
    with sqlite3.connect(db_path) as conn:
        c = conn.cursor()
        tables = {row[0] for row in c.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}

    if "posts" in tables:
        return "legacy"
    elif {"images", "labels", "image_labels"}.issubset(tables):
        return "new_normalized"
    elif {"images", "tags", "post_tags"}.issubset(tables):
        return "old_normalized"
    else:
        raise RuntimeError(
            f"Unknown database schema. Tables found: {tables}"
        )


class SQLiteDataset(Dataset):
    def __init__(self, dataset_root, db_filename, classes, transform=None):
        self.dataset_root = dataset_root
        self.db_path = os.path.join(dataset_root, db_filename)
        self.transform = transform
        self.classes = classes
        self.num_classes = len(classes)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        # Detect schema
        self.schema = detect_db_schema(self.db_path)
        print(f"Detected DB schema: {self.schema}")

        with sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()

            if self.schema == "legacy":
                # Old format – unchanged
                self.rows = c.execute(
                    "SELECT image_path, tag_string FROM posts"
                ).fetchall()

            elif self.schema == "old_normalized":
                # Previous normalized format (images, tags, post_tags)
                self.rows = c.execute("""
                    SELECT images.image_path,
                           GROUP_CONCAT(tags.tag, ' ')
                    FROM images
                    JOIN post_tags ON images.id = post_tags.post_id
                    JOIN tags ON post_tags.tag_id = tags.id
                    GROUP BY images.id
                """).fetchall()

            elif self.schema == "new_normalized":
                # Current prepare.py output (images, labels, image_labels)
                self.rows = c.execute("""
                    SELECT images.image_path,
                           GROUP_CONCAT(labels.label_name, ' ')
                    FROM images
                    JOIN image_labels ON images.id = image_labels.image_id
                    JOIN labels ON image_labels.label_id = labels.id
                    GROUP BY images.id
                """).fetchall()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        img_rel_path, tag_string = self.rows[idx]
        img_path = os.path.join(self.dataset_root, img_rel_path)

        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            print(f"Skipping corrupted image: {img_path}")
            return None

        if self.transform:
            image = self.transform(image)

        # Label encoding (unchanged)
        label_vector = torch.zeros(self.num_classes, dtype=torch.float32)
        for tag in tag_string.split():
            if tag in self.class_to_idx:
                label_vector[self.class_to_idx[tag]] = 1.0

        return image, label_vector


def collate_fn(batch):
    batch = [item for item in batch if item is not None]
    if not batch:
        return None, None
    images, labels = zip(*batch)
    return torch.stack(images), torch.stack(labels)


class TransformSubset(Dataset):
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, idx):
        x, y = self.subset[idx]
        return self.transform(x) if self.transform else x, y

    def __len__(self):
        return len(self.subset)


def cheap_multilabel_split(dataset, train_ratio=0.8):
    """
    Guarantees every class appears at least once in validation.
    """

    num_samples = len(dataset.rows)
    num_classes = len(dataset.classes)

    class_to_indices = defaultdict(list)

    # Build inverted index (very cheap, uses tag strings already loaded)
    for idx, (_, tag_string) in enumerate(dataset.rows):
        for tag in tag_string.split():
            if tag in dataset.class_to_idx:
                class_idx = dataset.class_to_idx[tag]
                class_to_indices[class_idx].append(idx)

    val_indices = set()

    # 1 Ensure at least one sample per class in validation
    for class_idx, indices in class_to_indices.items():
        if indices:
            chosen = random.choice(indices)
            val_indices.add(chosen)

    # 2 Fill remaining val set randomly
    desired_val_size = int(num_samples * (1 - train_ratio))

    remaining_indices = list(set(range(num_samples)) - val_indices)
    random.shuffle(remaining_indices)

    while len(val_indices) < desired_val_size and remaining_indices:
        val_indices.add(remaining_indices.pop())

    train_indices = list(set(range(num_samples)) - val_indices)
    val_indices = list(val_indices)

    return train_indices, val_indices


def initialize_fixed_split(dataset_root, db_filename, classes, train_ratio,
                           batch_size, num_workers, train_transform, val_transform,
                           split_dir):
    os.makedirs(split_dir, exist_ok=True)
    train_idx_path = os.path.join(split_dir, "train_idx.pt")
    val_idx_path   = os.path.join(split_dir, "val_idx.pt")

    dataset = SQLiteDataset(dataset_root, db_filename, classes)

    if os.path.exists(train_idx_path) and os.path.exists(val_idx_path):
        print("Loading existing train/val split indices...")
        train_indices = torch.load(train_idx_path, weights_only=True)
        val_indices = torch.load(val_idx_path, weights_only=True)

    else:
        print("Creating simple random split...")

        train_indices, val_indices = cheap_multilabel_split(
            dataset,
            train_ratio=train_ratio
        )

        torch.save(train_indices, train_idx_path)
        torch.save(val_indices, val_idx_path)

    train_subset = torch.utils.data.Subset(dataset, train_indices)
    val_subset   = torch.utils.data.Subset(dataset, val_indices)

    dataloaders = {
        'train': DataLoader(
            TransformSubset(train_subset, train_transform),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory_device='cuda' if torch.cuda.is_available() else '',
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2,
            collate_fn=collate_fn
        ),
        'val': DataLoader(
            TransformSubset(val_subset, val_transform),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory_device='cuda' if torch.cuda.is_available() else '',
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2,
            collate_fn=collate_fn
        )
    }

    return dataloaders, {'train': len(train_indices), 'val': len(val_indices)}, dataset


def load_model_and_prepare(model, optimizer, scheduler, model_path, new_lr=None):
    resume_epoch = 0

    if model_path and os.path.isfile(model_path):
        print(f"Resuming training from model: {model_path}")

        # Extract epoch from filename: model{epoch}-...
        try:
            resume_epoch = int(os.path.basename(model_path).split("model")[1].split("-")[0]) + 1
        except Exception:
            print("Could not parse epoch from filename, defaulting to epoch 0")
            resume_epoch = 0

        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)

        global_step = checkpoint.get("global_step", 0)
        print(f"Resuming from global_step={global_step}")

        # NEW unified checkpoint format
        if isinstance(checkpoint, dict) and "model" in checkpoint:
            model.load_state_dict(checkpoint["model"])
            print("Loaded model weights from unified checkpoint")

            if optimizer is not None and "optimizer" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer"])
                print("Loaded optimizer state")

            if scheduler is not None and "scheduler" in checkpoint:
                scheduler.load_state_dict(checkpoint["scheduler"])
                print("Loaded scheduler state")

        # Legacy checkpoint format (just state_dict)
        else:
            model.load_state_dict(checkpoint)
            print("Loaded legacy model state_dict")

        # Optional LR override
        if new_lr is not None and optimizer is not None:
            for pg in optimizer.param_groups:
                pg["lr"] = new_lr
            print(f"Overriding LR to {new_lr}")

    else:
        print("No valid model path provided. Starting training from scratch.")
        return 0, 0

    return resume_epoch, global_step


def train_model(model, criterion, optimizer, scheduler, num_epochs, start_epoch,
                dataloaders, dataset_sizes, classes, device, save_dir, start_step=0):
    global_step = start_step

    scaler = GradScaler(enabled=True)

    log_path = os.path.join(save_dir, "train_log.txt")

    if not os.path.exists(log_path):
        with open(log_path, "a") as f:
            f.write("epoch,phase,loss,micro_f1,macro_f1,map,precision,recall,avg_pred_tags,avg_true_tags,lr_head,lr_backbone\n")

    print(f"Initial LR: {[pg['lr'] for pg in optimizer.param_groups]}")

    for epoch in range(start_epoch, num_epochs):
        # Freeze schedule
        if epoch < 4:
            training_phase = 1  # Renamed from 'phase' to avoid confusion
        elif epoch < 9:
            training_phase = 2
        else:
            training_phase = 3

        set_train_phase(model, training_phase)
        print(f"\nTraining phase {training_phase}: "
              f"[{'head only' if training_phase == 1 else 'last block' if training_phase == 2 else 'full model'}]")
        print(f"Epoch {epoch}/{num_epochs - 1}\n-----------")

        for current_phase in ['train', 'val']:
            model.train() if current_phase == 'train' else model.eval()

            running_loss = 0.0
            total_tp = torch.zeros(len(classes), device=device)
            total_fp = torch.zeros(len(classes), device=device)
            total_fn = torch.zeros(len(classes), device=device)

            total_pred_tags = 0
            total_true_tags = 0
            total_samples = 0

            map_meter = MAPMeter(len(classes), torch.device("cpu")) if current_phase == "val" else None

            with tqdm(total=len(dataloaders[current_phase]),
                      desc=f'{current_phase} epoch {epoch}',
                      unit='batch') as pbar:

                for inputs, labels in dataloaders[current_phase]:
                    inputs, labels = inputs.to(device), labels.to(device)
                    optimizer.zero_grad()

                    with torch.set_grad_enabled(current_phase == 'train'):
                        with autocast(device_type='cuda'):
                            outputs = model(inputs)
                            loss = criterion(outputs.float(), labels.float())

                        if current_phase == 'train':
                            scaler.scale(loss).backward()

                            scaler.unscale_(
                                optimizer)  # This unscales the gradients for clipping
                            torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                           max_norm=1.0)

                            scaler.step(optimizer)
                            scaler.update()
                            scheduler.step()
                            global_step += 1

                    running_loss += loss.item() * inputs.size(0)

                    preds = (torch.sigmoid(outputs) > 0.5).float()

                    tp, fp, fn = calculate_batch_metrics(outputs, labels)
                    total_tp += tp
                    total_fp += fp
                    total_fn += fn

                    # tag density stats
                    total_pred_tags += preds.sum().item()
                    total_true_tags += labels.sum().item()
                    total_samples += inputs.size(0)

                    # mAP accumulation
                    if map_meter is not None:
                        map_meter.add(outputs.detach(), labels.detach())

                    pbar.update(1)

            epoch_loss = running_loss / dataset_sizes[current_phase]

            # Macro metrics (rare tag important)
            macro_precision, macro_recall, macro_f1 = aggregate_metrics(total_tp.cpu(), total_fp.cpu(), total_fn.cpu())

            # Micro metrics (common tag performance)
            micro_precision, micro_recall, micro_f1 = aggregate_micro_metrics(total_tp.cpu(), total_fp.cpu(), total_fn.cpu())

            # mAP
            if map_meter is not None:
                epoch_map = map_meter.compute()
                if epoch_map is None or epoch_map != epoch_map:
                    epoch_map = 0.0
                map_meter.reset()
            else:
                epoch_map = None

            # tag density
            avg_pred_tags = total_pred_tags / total_samples
            avg_true_tags = total_true_tags / total_samples

            lr_backbone = optimizer.param_groups[0]['lr']
            lr_head = optimizer.param_groups[1]['lr']

            map_str = f"{epoch_map:.4f}" if epoch_map is not None else "N/A"

            print(
                f"L {epoch_loss:.4f} | "
                f"MiF1 {micro_f1:.4f} | MaF1 {macro_f1:.4f} | mAP {map_str} | "
                f"Prec {macro_precision:.4f} | Rec {macro_recall:.4f} | "
                f"PT {avg_pred_tags:.2f} | TT {avg_true_tags:.2f}"
            )

            print(f"HLR {lr_head:.2e} | BLR {lr_backbone:.2e}")

            with open(log_path, "a") as f:
                fmt = lambda x: f"{x:.6f}"

                f.write(
                    f"{epoch},{current_phase},{fmt(epoch_loss)},{fmt(micro_f1)},{fmt(macro_f1)},"
                    f"{fmt(epoch_map) if epoch_map is not None else 'None'},{fmt(macro_precision)},{fmt(macro_recall)},"
                    f"{fmt(avg_pred_tags)},{fmt(avg_true_tags)},{lr_head:.2e},{lr_backbone:.2e}\n"
                )

            # Save checkpoint on validation
            if current_phase == 'val':
                map_file_str = f"{epoch_map:.4f}" if epoch_map is not None else "0.0000"
                filename = f"model{epoch}-loss{epoch_loss:.4f}-macroF1{macro_f1:.4f}-mAP{map_file_str}.pth"

                model_path = os.path.join(save_dir, filename)
                torch.save({
                    "epoch": epoch,
                    "classes": classes,
                    "global_step": global_step,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict()
                }, model_path)

    return model


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Train a multi-label image classification model using PyTorch.")
    parser.add_argument('--dataset_dir', type=str, required=True,
                        help='Path to dataset directory containing images and SQLite DB.')
    parser.add_argument('--db_filename', type=str, default='dataset.db',
                        help='SQLite DB filename (default: dataset.db).')
    parser.add_argument('--classes_file', type=str, required=True,
                        help='Text file with class labels (one per line).')
    parser.add_argument('--model', type=str, default='resnet101',
                        choices=["resnet50", "resnet101", "resnet152",
                                 "convnext_tiny", "convnext_small",
                                 "swin_v2_b", "swin_b", "efficientnet_v2_s", "maxvit_t"],
                        help='Model architecture to use.')
    parser.add_argument('--epochs', type=int, default=36,
                        help='Number of training epochs.')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate.')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size.')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                        help='Train/validation split ratio.')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of DataLoader workers.')
    parser.add_argument('--resume', type=str, default=None,
                        help='Optional model checkpoint to resume from.')
    parser.add_argument('--save_dir', type=str, required=True,
                        help='Directory for saving model checkpoints.')
    parser.add_argument('--input_size', type=int, nargs=2, default=[512, 512],
                        help='Image size as two integers: Resize and CenterCrop.')
    args = parser.parse_args()

    dataset_dir = sanitize_win_path(args.dataset_dir)
    os.makedirs(args.save_dir, exist_ok=True)

    if not os.path.exists(dataset_dir):
        raise FileNotFoundError(f"Dataset directory '{dataset_dir}' does not exist.")

    classes = load_classes(args.classes_file)
    print(f"Loaded {len(classes)} target classes.")

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

    train_transform = transforms.Compose([
        transforms.Resize((args.input_size[0], args.input_size[0])),
        transforms.RandomResizedCrop(args.input_size[0], scale=(0.75, 1.0),
                                     ratio=(0.75, 1.33)),
        transforms.RandomHorizontalFlip(0.05),       # originally 0.2
        # transforms.RandomVerticalFlip(p=0.2),     # originally ON
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
        # transforms.RandAugment(num_ops=2, magnitude=7),       # originally 2 9
        transforms.RandomApply(
            [transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 5))],
            p=0.1),
        transforms.ToTensor(),
        # transforms.RandomErasing(p=0.1, scale=(0.02, 0.33)),     # originally ON
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((args.input_size[0], args.input_size[0])),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    dataloaders, dataset_sizes, full_dataset = initialize_fixed_split(
        dataset_root=dataset_dir,
        db_filename=args.db_filename,
        classes=classes,
        train_ratio=args.train_ratio,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_transform=train_transform,
        val_transform=val_transform,
        split_dir=args.save_dir
    )

    print(f"Training samples: {dataset_sizes['train']}, Validation samples: {dataset_sizes['val']}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    stats_path = os.path.join(args.save_dir, "class_stats.pt")

    if os.path.exists(stats_path):
        print("Loading existing class stats...")
        class_stats = torch.load(stats_path, weights_only=True)
    else:
        print("No class stats found. Computing from scratch...")
        class_stats = compute_and_save_class_stats(
            full_dataset,
            classes,
            stats_path,
            max_weight=3.0
        )

    class_weights = class_stats["class_weights"].to(device)
    bias_init = class_stats["bias_init"].to(device)

    model_map = {
        "resnet50": models.resnet50(weights=models.ResNet50_Weights.DEFAULT),
        "resnet101": models.resnet101(weights=models.ResNet101_Weights.DEFAULT),
        "resnet152": models.resnet152(weights=models.ResNet152_Weights.DEFAULT),
        "convnext_tiny": models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT),
        "convnext_small": models.convnext_small(weights=models.ConvNeXt_Small_Weights.DEFAULT),
        "swin_v2_b": models.swin_v2_b(weights=models.Swin_V2_B_Weights.DEFAULT),
        "swin_b": models.swin_b(weights=models.Swin_B_Weights.DEFAULT),
        "efficientnet_v2_s": models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)
    }

    model_ft = model_map.get(args.model)
    if not model_ft:
        raise ValueError("Unsupported model type.")

    # -------------------------
    # Replace classification head
    # -------------------------

    if hasattr(model_ft, 'fc'):  # ResNet
        num_ftrs = model_ft.fc.in_features
        model_ft.fc = ResidualHead(num_ftrs, len(classes))

    elif hasattr(model_ft, 'head'):  # ConvNeXt / Swin / ViT-style
        num_ftrs = model_ft.head.in_features
        model_ft.head = nn.Linear(num_ftrs, len(classes))

    elif hasattr(model_ft, 'classifier'):  # EfficientNet / others
        if isinstance(model_ft.classifier, nn.Sequential):
            num_ftrs = model_ft.classifier[-1].in_features
            model_ft.classifier[-1] = nn.Linear(num_ftrs, len(classes))
        else:
            num_ftrs = model_ft.classifier.in_features
            model_ft.classifier = nn.Linear(num_ftrs, len(classes))

    # -------------------------
    # Bias initialization (robust)
    # -------------------------

    with torch.no_grad():
        final_layer = None

        if hasattr(model_ft, "fc") and isinstance(model_ft.fc, ResidualHead):
            final_layer = model_ft.fc.out  # <- THIS fixes your crash

        elif hasattr(model_ft, "fc") and isinstance(model_ft.fc, nn.Linear):
            final_layer = model_ft.fc

        elif hasattr(model_ft, "head") and isinstance(model_ft.head, nn.Linear):
            final_layer = model_ft.head

        elif hasattr(model_ft, "classifier"):
            if isinstance(model_ft.classifier, nn.Sequential):
                for layer in reversed(model_ft.classifier):
                    if isinstance(layer, nn.Linear):
                        final_layer = layer
                        break
            elif isinstance(model_ft.classifier, nn.Linear):
                final_layer = model_ft.classifier

        if final_layer is not None and final_layer.bias is not None:
            final_layer.bias.copy_(bias_init)

    model_ft = model_ft.to(device)

    criterion = AsymmetricLoss(
        gamma_neg=4,
        gamma_pos=1,
        clip=0.05,
        class_weights=class_weights,
        smoothing=0.1       # original:  smoothing=0.1     late stage:  smoothing=0.02
    )

    # Separate backbone and head parameters
    backbone_params = []
    head_params = []

    for name, param in model_ft.named_parameters():
        if "fc" in name or "classifier" in name or "head" in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    optimizer_ft = optim.AdamW([
        {"params": backbone_params, "lr": args.lr * 0.1},
        {"params": head_params, "lr": args.lr},
    ], weight_decay=0.01)

    steps_per_epoch = len(dataloaders['train'])

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer_ft,
        max_lr=[args.lr * 0.1, args.lr],  # backbone, head
        steps_per_epoch=steps_per_epoch,
        epochs=args.epochs,
        pct_start=0.15,  # warmup
        anneal_strategy='cos',
        div_factor=10.0,        # initial LR = max_lr / 25      -   25.0
        final_div_factor=100.0  # final LR = max_lr / 1e4       -   1000.0
    )

    resume_epoch = 0
    if args.resume is not None:
        resume_epoch, global_step = load_model_and_prepare(
            model_ft,
            optimizer_ft,
            scheduler,
            sanitize_win_path(args.resume),
            # comment out for exact LR restore
            # new_lr=args.lr
        )
    else:
        global_step = 0

    train_model(
        model=model_ft,
        criterion=criterion,
        optimizer=optimizer_ft,
        scheduler=scheduler,
        num_epochs=args.epochs,
        start_epoch=resume_epoch,
        start_step=global_step,
        dataloaders=dataloaders,
        dataset_sizes=dataset_sizes,
        classes=classes,
        device=device,
        save_dir=args.save_dir
    )


if __name__ == "__main__":
    main()