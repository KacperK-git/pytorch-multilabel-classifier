import os
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
from torchvision import transforms, models
import argparse
from torchmetrics.classification import MultilabelAveragePrecision
import numpy as np


from amptrain import (
    SQLiteDataset,
    collate_fn,
    load_classes,
    ResidualHead
)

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


def find_optimal_thresholds_streaming(model, dataloader, device, num_classes):
    import numpy as np
    from tqdm import tqdm
    import torch

    thresholds = np.linspace(0.02, 0.98, 97)
    num_t = len(thresholds)

    tp = np.zeros((num_classes, num_t))
    fp = np.zeros((num_classes, num_t))
    fn = np.zeros((num_classes, num_t))

    model.eval()

    with torch.inference_mode():
        for inputs, labels in tqdm(dataloader, desc="Streaming threshold search"):
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.cpu().numpy()

            with torch.autocast(device_type='cuda'):
                outputs = model(inputs)

            probs = torch.sigmoid(outputs).cpu().numpy()

            for i, t in enumerate(thresholds):
                preds = (probs >= t).astype(np.float32)

                tp[:, i] += (preds * labels).sum(axis=0)
                fp[:, i] += (preds * (1 - labels)).sum(axis=0)
                fn[:, i] += ((1 - preds) * labels).sum(axis=0)

    f1 = 2 * tp / (2 * tp + fp + fn + 1e-12)
    best_indices = np.argmax(f1, axis=1)

    return thresholds[best_indices]



def compute_calibration_metrics_streaming(model, dataloader, device, num_classes, n_bins=15):

    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    bin_conf_sum = torch.zeros(n_bins)
    bin_acc_sum = torch.zeros(n_bins)
    bin_count = torch.zeros(n_bins)

    brier_sum = 0.0
    total_samples = 0

    model.eval()

    with torch.inference_mode():
        for inputs, labels in tqdm(dataloader, desc="Streaming micro-calibration"):

            inputs = inputs.to(device)
            labels = labels.to(device)

            logits = model(inputs)
            probs = torch.sigmoid(logits)

            # Brier score
            brier_sum += torch.sum((probs - labels) ** 2).item()

            # Flatten predictions (micro)
            confidences = probs.flatten()
            accuracies = labels.flatten()

            for i in range(n_bins):
                in_bin = (confidences > bin_lowers[i]) & (confidences <= bin_uppers[i])

                count = in_bin.sum().item()
                if count > 0:
                    bin_conf_sum[i] += confidences[in_bin].sum().cpu()
                    bin_acc_sum[i] += accuracies[in_bin].sum().cpu()
                    bin_count[i] += count

            total_samples += confidences.numel()

    ece = 0.0

    for i in range(n_bins):
        if bin_count[i] > 0:
            avg_conf = bin_conf_sum[i] / bin_count[i]
            avg_acc = bin_acc_sum[i] / bin_count[i]

            ece += (bin_count[i] / total_samples) * torch.abs(avg_conf - avg_acc)

    brier = brier_sum / total_samples

    return float(ece), float(brier)


def compute_metrics(model, dataloader, device, thresholds, num_classes):

    tp = np.zeros(num_classes)
    fp = np.zeros(num_classes)
    fn = np.zeros(num_classes)

    total_loss = 0
    total_samples = 0
    total_pred_tags = 0
    total_true_tags = 0

    criterion = torch.nn.BCEWithLogitsLoss()

    map_meter = MAPMeter(num_classes, torch.device("cpu"))

    model.eval()

    with torch.inference_mode():
        for inputs, labels in tqdm(dataloader):

            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)

            loss = criterion(outputs, labels).item()
            total_loss += loss * inputs.size(0)
            total_samples += inputs.size(0)

            probs = torch.sigmoid(outputs).cpu().numpy()
            labels_np = labels.cpu().numpy()

            preds = probs >= thresholds

            tp += (preds * labels_np).sum(axis=0)
            fp += (preds * (1 - labels_np)).sum(axis=0)
            fn += ((1 - preds) * labels_np).sum(axis=0)

            total_pred_tags += preds.sum()
            total_true_tags += labels_np.sum()

            # mAP update
            map_meter.add(outputs.cpu(), labels.cpu())

    precision = tp.sum() / (tp.sum() + fp.sum() + 1e-12)
    recall = tp.sum() / (tp.sum() + fn.sum() + 1e-12)

    micro_f1 = 2 * precision * recall / (precision + recall + 1e-12)

    f1_per_class = 2 * tp / (2 * tp + fp + fn + 1e-12)
    macro_f1 = np.mean(f1_per_class)

    avg_pred_tags = total_pred_tags / total_samples
    avg_true_tags = total_true_tags / total_samples

    avg_loss = total_loss / total_samples

    map_score = map_meter.compute()

    return avg_loss, micro_f1, macro_f1, map_score, precision, recall, avg_pred_tags, avg_true_tags


def collect_predictions(model, dataloader, device):
    model.eval()
    all_probs = []
    all_labels = []

    with torch.inference_mode():
        for inputs, labels in tqdm(dataloader, desc="Running inference"):
            inputs = inputs.to(device, non_blocking=True)

            with torch.autocast(device_type='cuda'):
                outputs = model(inputs)

            probs = torch.sigmoid(outputs).cpu()

            all_probs.append(probs)
            all_labels.append(labels)

    return torch.cat(all_probs).numpy(), torch.cat(all_labels).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--db_filename", default="dataset.db")
    parser.add_argument("--classes_file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="resnet101")
    parser.add_argument("--batch_size", type=int, default=32)

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    classes = load_classes(args.classes_file)

    progress_file = args.output + ".progress.pt"

    if os.path.exists(progress_file):
        print("Resuming from progress file...")
        progress = torch.load(progress_file, weights_only=False)
    else:
        progress = {}

    val_transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    val_idx_path = os.path.join(args.dataset_dir, "val_idx.pt")
    val_indices = torch.load(val_idx_path, weights_only=False)

    dataset = SQLiteDataset(
        dataset_root=args.dataset_dir,
        db_filename=args.db_filename,
        classes=classes,
        transform=val_transform
    )

    val_dataset = torch.utils.data.Subset(dataset, val_indices)

    # full dataset loader (for thresholds + calibration)
    full_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=False,
        persistent_workers=False,
        prefetch_factor=2,
        collate_fn=collate_fn
    )

    # validation loader (for metrics only)
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=False,
        persistent_workers=False,
        prefetch_factor=2,
        collate_fn=collate_fn
    )

    # Load model
    model = models.resnet101()
    num_ftrs = model.fc.in_features
    model.fc = ResidualHead(num_ftrs, len(classes))

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.to(device)

    # --------------------------------------------------
    # 1. Collect predictions
    # --------------------------------------------------
    # probs, labels = collect_predictions(model, dataloader, device)

    # --------------------------------------------------
    # 2. Threshold search
    # --------------------------------------------------
    if "thresholds" not in progress:
        thresholds = find_optimal_thresholds_streaming(
            model, full_loader, device, len(classes)
        )
        progress["thresholds"] = thresholds
        torch.save(progress, progress_file)
    else:
        thresholds = progress["thresholds"]
        print("Loaded thresholds from progress file.")

    progress["thresholds"] = thresholds
    torch.save(progress, progress_file)

    # --------------------------------------------------
    # 3. Calibration metrics
    # --------------------------------------------------
    if "ece" not in progress:
        ece, brier = compute_calibration_metrics_streaming(
            model, full_loader, device, len(classes)
        )
        progress["ece"] = ece
        progress["brier"] = brier
        torch.save(progress, progress_file)
    else:
        ece = progress["ece"]
        brier = progress["brier"]
        print("Loaded calibration metrics from progress file.")

    progress["ece"] = ece
    progress["brier"] = brier
    torch.save(progress, progress_file)

    if "metrics" not in progress:
        L, MiF1, MaF1, mAP, Prec, Rec, PT, TT = compute_metrics(
            model, val_loader, device, thresholds, len(classes)
        )

        progress["metrics"] = {
            "loss": float(L),
            "micro_f1": float(MiF1),
            "macro_f1": float(MaF1),
            "map": float(mAP),
            "precision": float(Prec),
            "recall": float(Rec),
            "avg_pred_tags": float(PT),
            "avg_true_tags": float(TT),
        }

        torch.save(progress, progress_file)

    else:
        m = progress["metrics"]
        L = m["loss"]
        MiF1 = m["micro_f1"]
        MaF1 = m["macro_f1"]
        mAP = m["map"]
        Prec = m["precision"]
        Rec = m["recall"]
        PT = m["avg_pred_tags"]
        TT = m["avg_true_tags"]

        print("Loaded metrics from progress file.")

    print(
        f"L {L:.4f} | MiF1 {MiF1:.4f} | MaF1 {MaF1:.4f} | "
        f"mAP {mAP:.4f} | Prec {Prec:.4f} | Rec {Rec:.4f} | "
        f"PT {PT:.2f} | TT {TT:.2f}"
    )

    print(f"\nCalibration results:")
    print(f"ECE: {ece:.4f}")
    print(f"Brier score: {brier:.4f}")

    # --------------------------------------------------
    # 4. Save stripped inference model
    # --------------------------------------------------
    final_artifact = {
        "arch": args.model,
        "backbone": "resnet101",
        "model": model.state_dict(),
        "head_type": "ResidualHead",
        "head_config": {
            "type": "ResidualHead",
            "hidden_mult": 1.0,
            "dropout": 0.3
        },
        "input_size": 512,
        "classes": classes,
        "num_classes": len(classes),
        "thresholds": thresholds.tolist(),
        "threshold_search": {
            "start": 0.02,
            "end": 0.98,
            "points": 97
        },
        "activation": "sigmoid",
        "metrics": {
            "ece": float(ece),
            "brier": float(brier),
            "val": {
                "loss": float(L),
                "micro_f1": float(MiF1),
                "macro_f1": float(MaF1),
                "precision": float(Prec),
                "recall": float(Rec),
                "avg_pred_tags": float(PT),
                "avg_true_tags": float(TT)
            }
        },
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225]
    }

    torch.save(final_artifact, args.output)

    print(f"\nFinal inference model saved to {args.output}")


if __name__ == "__main__":
    main()
