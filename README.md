# Multi-Label Image Classification Pipeline

End-to-end pipeline for building, training, and deploying multi-label image classification models. Handles everything from raw image datasets to production-ready inference with per-class threshold optimization.

## Overview

This project provides a complete workflow for multi-label image labeling:

1. **Prepare** – Convert raw images and label files into an optimized SQLite-backed dataset
2. **Train** – Train a deep learning model with class balancing and progressive unfreezing
3. **Prune** – Filter and clean datasets by label frequency, whitelists, or blacklists
4. **Finalize** – Optimize per-class decision thresholds and export a deployment-ready model
5. **Inference** – Run predictions on single images or directories with optional targeted class queries

## Features

- **SQLite Dataset Storage** – Efficient normalized database schema for large-scale multi-label datasets
- **Asymmetric Loss** – Specialized loss function addressing positive/negative sample imbalance
- **Per-Class Thresholds** – F1-optimized decision boundaries computed individually for each class
- **Progressive Training** – Three-phase unfreezing strategy (head → last block → full model)
- **Mixed Precision** – Automatic Mixed Precision (AMP) for faster training with reduced memory
- **Resume Support** – All scripts support checkpointing and resuming from interruptions
- **Multi-Backend** – Configurable backbone architectures (ResNet, ConvNeXt, Swin, EfficientNet)

## Architecture

- **Backbone**: ResNet-101 (default, configurable)
- **Classification Head**: ResidualHead with LayerNorm, GELU activation, dropout, and residual connections
- **Loss Function**: AsymmetricLoss with class weights, label smoothing, and probability clipping
- **Optimizer**: AdamW with decoupled weight decay for backbone and head
- **Scheduler**: OneCycleLR with cosine annealing
- **Training Strategy**: 3-phase progressive unfreezing over 36 epochs

## Requirements

- Python 3.8+
- PyTorch 2.0+
- torchvision 0.15+
- torchmetrics
- Pillow
- tqdm

Install dependencies:

```bash
pip install torch torchvision torchmetrics pillow tqdm
```

**Hardware note:** Training uses Automatic Mixed Precision (AMP), which works on any CUDA-capable GPU but delivers meaningful speedups primarily on Tensor Core-enabled architectures (NVIDIA Volta, Turing, Ampere, or newer — i.e., compute capability 7.0+). For best results, an NVIDIA RTX 20-series or newer GPU is recommended. Older GPUs (e.g., Pascal GTX 10-series) will still run but may see only modest performance gains.

## Project Structure

```
.
├── prepare.py      # Dataset builder: images + labels → SQLite DB
├── prune.py        # Dataset filtering by frequency, whitelist, or blacklist
├── amptrain.py     # Training script with class balancing and AMP
├── finalize.py     # Threshold optimization and inference model export
└── test_model.py   # Interactive and batch inference tool
```

## Usage

### 1. Prepare Dataset

Convert a directory of images and a label file into an optimized dataset with SQLite database and WebP images.

**CSV format example (`labels.csv`):**

```
image_id,labels
img001.jpg,cat outdoor sunny
img002.jpg,dog indoor
img003.jpg,cat dog playful
```

**Command:**

```bash
python prepare.py \
  --images /path/to/raw/images \
  --labels labels.csv \
  --output ./dataset \
  --resize --size 512 512
```

**JSON format also supported:**

```bash
python prepare.py \
  --images /path/to/raw/images \
  --labels labels.json \
  --format json \
  --output ./dataset
```

Key options:
- `--resize --size W H` – Resize images to target dimensions
- `--label_delimiter` – Character separating multiple labels (default: space)
- `--filter --min-count N` – Exclude rare labels during preparation (optional; use `prune.py` for more control)

Output structure:

```
dataset/
├── images/          # Processed images (WebP format)
├── dataset.db       # SQLite database with normalized schema
├── classes.txt      # Class list (one per line)
└── label_frequencies.txt  # Label occurrence statistics
```

### 2. Prune Dataset

Filter an existing dataset to keep only relevant labels. Useful for removing rare labels, focusing on specific categories, or cleaning noisy annotations.

```bash
# Keep top 100 most frequent labels, minimum 50 occurrences each
python prune.py \
  --db ./dataset/dataset.db \
  --top-n 100 \
  --min-count 50 \
  --classes-out classes_filtered.txt \
  --label-stats-out label_frequencies_pruned.txt
```

```bash
# Use a whitelist to keep only specific labels
python prune.py \
  --db ./dataset/dataset.db \
  --whitelist allowed_labels.txt \
  --classes-out classes_whitelist.txt
```

```bash
# Combine whitelist, blacklist, and frequency filtering
python prune.py \
  --db ./dataset/dataset.db \
  --whitelist keep_these.txt \
  --blacklist remove_these.txt \
  --min-count 25 \
  --classes-out classes_curated.txt
```

The original database is backed up as `dataset.db.original`, and the pruned version replaces the original file. Images that lose all their labels are automatically removed from the dataset.

Whitelist/blacklist files are plain text (one label per line, `#` for comments):

```
# allowed_labels.txt
cat
dog
bird
outdoor
portrait
```

### 3. Train Model

Train a multi-label classifier with class-aware loss and progressive unfreezing.

```bash
python amptrain.py \
  --dataset_dir ./dataset \
  --classes_file ./dataset/classes.txt \
  --save_dir ./checkpoints \
  --model resnet101 \
  --epochs 36 \
  --batch_size 32 \
  --lr 1e-3
```

Key options:
- `--model` – Backbone architecture: `resnet50`, `resnet101`, `resnet152`, `convnext_tiny`, `swin_b`, `efficientnet_v2_s`
- `--epochs` – Total training epochs (phases: 4 head-only, 5 last-block, rest full model)
- `--resume` – Path to checkpoint for resuming training
- `--train_ratio` – Train/validation split ratio (default: 0.8)

Training produces checkpoint files in `--save_dir`:

```
checkpoints/
├── model4-loss0.1234-macroF10.5678-mAP0.3456.pth
├── model5-loss0.1100-macroF10.5890-mAP0.3678.pth
├── ...
├── train_idx.pt      # Train split indices
├── val_idx.pt        # Validation split indices
├── class_stats.pt    # Class frequency statistics
└── train_log.txt     # Training metrics log (CSV format)
```

### 4. Finalize Model

Optimize per-class decision thresholds and export a deployment-ready artifact.

```bash
python finalize.py \
  --checkpoint ./checkpoints/model34-loss0.0800-macroF10.7200-mAP0.5500.pth \
  --dataset_dir ./dataset \
  --classes_file ./dataset/classes.txt \
  --output model_final.pth
```

This performs:
1. **Threshold Search** – Finds optimal F1 threshold per class (scanning 0.02–0.98)
2. **Calibration** – Computes ECE and Brier score
3. **Metric Evaluation** – Full validation metrics (micro/macro F1, mAP, precision, recall)
4. **Export** – Single file containing model weights, thresholds, class list, and metadata

The exported artifact includes everything needed for inference:

```
{
    "model": state_dict,
    "classes": ["cat", "dog", ...],
    "thresholds": [0.32, 0.45, ...],
    "input_size": 512,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "metrics": { ... }
}
```

### 5. Run Inference

Predict labels on images using a finalized model.

**Single image (standard mode):**

```bash
python test_model.py \
  --model_file model_final.pth \
  --image photo.jpg
```

**Directory of images (standard mode):**

```bash
python test_model.py \
  --model_file model_final.pth \
  --image ./test_photos/
```

**Specific class query mode – check probabilities for only selected labels:**

```bash
python test_model.py \
  --model_file model_final.pth \
  --image ./test_photos/ \
  --specific_mode
```

In specific mode, you'll be prompted to enter class names, then shown probabilities only for those classes. When processing a directory, it computes statistics (mean, median, min, max, std, percentiles) across all images.

**Interactive mode (no `--image` flag):**

```bash
python test_model.py --model_file model_final.pth
# Then enter image paths interactively, type 'exit' to quit
```

## Training Details

### Progressive Unfreezing

| Phase | Epochs | Trainable Parameters |
|-------|--------|---------------------|
| 1     | 0–3    | Classification head only |
| 2     | 4–8    | Head + last backbone block |
| 3     | 9–35   | Full model |

### Asymmetric Loss

Handles extreme class imbalance by applying different focusing parameters:
- **Positive samples**: `γ_pos = 1` (moderate down-weighting of easy positives)
- **Negative samples**: `γ_neg = 4` (strong down-weighting of easy negatives)
- **Label smoothing**: 0.1 for regularization
- **Class weights**: Inverse frequency clamped to max 3.0×

### Class Statistics

Before training, class frequencies are computed and saved. These drive:
- **Bias initialization** – Output layer biases set to log(class_freq) for faster convergence
- **Class weights** – Inverse frequency weights in the loss function

## Model Checkpoint Format

Training checkpoints contain:

```
{
    "epoch": int,
    "classes": [...],
    "global_step": int,
    "model": state_dict,
    "optimizer": state_dict,
    "scheduler": state_dict
}
```

Finalized model artifacts add thresholds and calibration metrics for plug-and-play inference.

## Performance Metrics

During training, the following metrics are tracked per epoch:
- **Loss** – Binary cross-entropy with asymmetric weighting
- **Micro F1** – Global precision/recall balance (favors frequent classes)
- **Macro F1** – Per-class F1 averaged (favors rare class performance)
- **mAP** – Mean Average Precision (macro-averaged)
- **Precision / Recall** – Macro-averaged
- **Label Density** – Average predicted vs true labels per image

Calibration metrics (computed during finalization):
- **ECE** – Expected Calibration Error
- **Brier Score** – Mean squared error between probabilities and labels

## Tips

- **GPU Memory**: Reduce `--batch_size` if encountering OOM errors
- **Resuming**: All scripts track progress; interrupted runs can be safely restarted
- **Label Format**: Multi-word labels are supported; use a consistent delimiter
- **WebP Conversion**: Enabled by default in `prepare.py` for ~30-50% storage savings
- **Validation Split**: Uses stratified sampling ensuring every class appears in validation
- **Pruning**: Always backs up the original database before modifying

## TODO

- **Configuration Files** – Replace command-line arguments with YAML/JSON config files for dataset preparation, training, and inference. This will make experiments more reproducible and reduce human error.

- **Dynamic Training Schedule** – Externalize the training schedule (freezing phases, augmentations, loss parameters) into a separate configuration. This would allow defining precisely which settings change at which epoch without modifying the code.

- **Code Cleanup & Refactoring** – Reduce duplication, improve modularity, and add type hints. Extract shared utilities (e.g., model loading, checkpoint handling) into a common library.

- **Multi-GPU Support** – Add Distributed Data Parallel (DDP) training to scale to larger datasets and models.

- **Logging & Experiment Tracking** – Integrate a logging framework (e.g., TensorBoard, Weights & Biases) to replace print statements and plain-text logs.

- **Unit Tests & CI** – Add basic tests for data loading, transformations, and loss functions, along with a continuous integration pipeline.

- **Inference API** – Wrap the model in a lightweight REST API (e.g., FastAPI) for easier integration into other applications.
