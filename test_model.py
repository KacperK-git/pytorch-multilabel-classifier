import os
import argparse
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image, ImageFile
import warnings
import numpy as np
from torchvision import models


# Suppress PIL warnings
warnings.filterwarnings("ignore", category=UserWarning,
                        module="PIL.TiffImagePlugin")
ImageFile.LOAD_TRUNCATED_IMAGES = True

def clear_terminal():
    os.system('cls' if os.name == 'nt' else 'clear')


class ResidualHead(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.norm = nn.LayerNorm(in_features)
        self.fc1 = nn.Linear(in_features, in_features)
        self.act = nn.GELU()
        self.drop = nn.Dropout(0.3)
        self.fc2 = nn.Linear(in_features, in_features)
        self.out = nn.Linear(in_features, num_classes)

    def forward(self, x):
        x = self.norm(x)
        residual = x
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = x + residual
        return self.out(x)


def load_classes(classes_file):
    with open(classes_file, 'r', encoding='utf-8') as f:
        classes = [line.strip() for line in f if line.strip()]
    return classes


def make_transform(input_size):
    return transforms.Compose([
        transforms.Resize(input_size),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])


def strip_module_prefix(state_dict):
    new_state = {}
    for k, v in state_dict.items():
        new_key = k
        if k.startswith("module."):
            new_key = k[len("module."):]
        new_state[new_key] = v
    return new_state


def _init_conv(m):
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            nn.init.zeros_(m.bias)

def _init_bn(m):
    if isinstance(m, nn.BatchNorm2d):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)


class ConvBn(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride=1, padding=None, bn_gamma_initializer=None):
        super().__init__()
        if padding is None:
            if isinstance(kernel_size, tuple):
                padding = (kernel_size[0] // 2, kernel_size[1] // 2)
            else:
                padding = kernel_size // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.bn_gamma_initializer = bn_gamma_initializer
        _init_conv(self.conv)
        _init_bn(self.bn)
        if bn_gamma_initializer == "zeros":
            nn.init.zeros_(self.bn.weight)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x


class ConvBnRelu(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride=1, padding=None):
        super().__init__()
        if padding is None:
            if isinstance(kernel_size, tuple):
                padding = (kernel_size[0] // 2, kernel_size[1] // 2)
            else:
                padding = kernel_size // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        _init_conv(self.conv)
        _init_bn(self.bn)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class SqueezeExcitation(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc1 = nn.Conv2d(channels, channels // reduction, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(channels // reduction, channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
        _init_conv(self.fc1)
        _init_conv(self.fc2)

    def forward(self, x):
        s = torch.mean(x, dim=(2,3), keepdim=True)
        s = self.relu(self.fc1(s))
        s = self.sigmoid(self.fc2(s))
        return x * s


class ResnetBottleneckBlock(nn.Module):
    def __init__(self, in_ch, out_ch, inter_ch, activation=True, se=False):
        super().__init__()
        self.c1 = ConvBnRelu(in_ch, inter_ch, kernel_size=1)
        self.c2 = ConvBnRelu(inter_ch, inter_ch, kernel_size=3)
        self.c3 = ConvBn(inter_ch, out_ch, kernel_size=1, bn_gamma_initializer="zeros")
        self.se = SqueezeExcitation(out_ch) if se else None
        self.activation = activation
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        out = self.c1(x)
        out = self.c2(out)
        out = self.c3(out)
        if self.se is not None:
            out = self.se(out)
        out = out + identity
        if self.activation:
            out = self.relu(out)
        return out


class ResnetBottleneckIncBlock(nn.Module):
    def __init__(self, in_ch, out_ch, inter_ch, strides1x1=(1,1), strides2x2=(2,2), se=False):
        super().__init__()
        s1 = strides1x1[0]
        s2 = strides2x2[0]
        self.c1 = ConvBnRelu(in_ch, inter_ch, kernel_size=1, stride=s1)
        self.c2 = ConvBnRelu(inter_ch, inter_ch, kernel_size=3, stride=s2)
        self.c3 = ConvBn(inter_ch, out_ch, kernel_size=1, bn_gamma_initializer="zeros")
        self.se = SqueezeExcitation(out_ch) if se else None
        total_stride = s1 * s2
        self.shortcut = ConvBn(in_ch, out_ch, kernel_size=1, stride=total_stride)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.c1(x)
        out = self.c2(out)
        out = self.c3(out)
        if self.se is not None:
            out = self.se(out)
        s = self.shortcut(x)
        out = out + s
        out = self.relu(out)
        return out


class ModelResNet(nn.Module):
    def __init__(self, filter_sizes, repeat_sizes, output_dim, final_pool=True, se=False, longterm=False):
        super().__init__()
        assert len(filter_sizes) == len(repeat_sizes)
        in_ch = 3
        self.stem = nn.Sequential(
            ConvBnRelu(in_ch, filter_sizes[0] // 4, kernel_size=7, stride=2),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        self.layers = nn.ModuleList()
        curr_ch = filter_sizes[0] // 4
        for i in range(len(repeat_sizes)):
            out_ch = filter_sizes[i]
            inter_ch = out_ch // 4
            stride2 = (2,2) if i > 0 else (1,1)
            inc = ResnetBottleneckIncBlock(curr_ch, out_ch, inter_ch, strides1x1=(1,1), strides2x2=stride2, se=se)
            self.layers.append(inc)
            blocks = []
            if longterm:
                for j in range(repeat_sizes[i] - 1):
                    blocks.append(ResnetBottleneckBlock(out_ch, out_ch, inter_ch, activation=True, se=se))
                blocks.append(ResnetBottleneckBlock(out_ch, out_ch, inter_ch, activation=False, se=se))
            else:
                for j in range(repeat_sizes[i]):
                    blocks.append(ResnetBottleneckBlock(out_ch, out_ch, inter_ch, activation=True, se=se))
            self.layers.append(nn.Sequential(*blocks))
            curr_ch = out_ch

        self.class_conv = nn.Conv2d(curr_ch, output_dim, kernel_size=1, bias=True)
        nn.init.kaiming_normal_(self.class_conv.weight, mode='fan_out', nonlinearity='relu')
        if self.class_conv.bias is not None:
            nn.init.zeros_(self.class_conv.bias)

        self.longterm = longterm

    def forward(self, x):
        x = self.stem(x)
        for i in range(0, len(self.layers), 2):
            inc_block = self.layers[i]
            group = self.layers[i+1]
            x = inc_block(x)
            if self.longterm:
                y = x
                for blk in group:
                    y = blk(y)
                x = x + y
                x = nn.functional.relu(x, inplace=True)
            else:
                x = group(x)
        x = self.class_conv(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1,1))
        x = torch.flatten(x, 1)
        return x


def instantiate_torchvision_model(arch_name, num_classes, device=torch.device("cuda:0")):
    # Map common architecture factory names to torchvision callables
    # these strings must match the function names under torchvision.models
    arch = arch_name

    if not hasattr(models, arch):
        raise ValueError(f"torchvision.models has no attribute '{arch}'")

    # instantiate without loading any pretrained weights (weights=None) to avoid downloads
    try:
        model = getattr(models, arch)(weights=None)
    except TypeError:
        # older torchvision used pretrained arg
        model = getattr(models, arch)(pretrained=False)

    # replace final classifier / head similar to training scripts
    if hasattr(model, 'fc'):
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, num_classes)
    elif hasattr(model, 'head'):
        num_ftrs = model.head.in_features
        model.head = nn.Linear(num_ftrs, num_classes)
    elif hasattr(model, 'classifier'):
        # classifier can be nn.Sequential or Linear depending on model
        if isinstance(model.classifier, nn.Sequential):
            # replace last layer
            num_ftrs = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(num_ftrs, num_classes)
        else:
            # Single Linear
            num_ftrs = model.classifier.in_features
            model.classifier = nn.Linear(num_ftrs, num_classes)
    else:
        # if model uses a different API (rare), raise so auto-detection can try other candidates
        raise ValueError(f"Cannot replace classifier for torchvision model '{arch}' - unknown classifier attribute")

    return model.to(device)


# Factory functions
def create_resnet_152_pytorch(output_dim, se=False, longterm=False):
    filter_sizes = [256, 512, 1024, 2048]
    repeat_sizes = [2, 7, 35, 2]
    return ModelResNet(filter_sizes, repeat_sizes, output_dim, final_pool=True, se=se, longterm=longterm)

def create_resnet_custom_v4_pytorch(output_dim, se=False, longterm=False):
    filter_sizes = [256, 512, 1024, 1024, 1024, 2048]
    repeat_sizes = [2, 7, 10, 10, 10, 2]
    return ModelResNet(filter_sizes, repeat_sizes, output_dim, final_pool=False, se=se, longterm=longterm)

def create_resnet_custom_v1_pytorch(output_dim, se=False, longterm=False):
    filter_sizes = [256, 512, 1024, 2048, 4096]
    repeat_sizes = [2, 7, 35, 2, 2]
    return ModelResNet(filter_sizes, repeat_sizes, output_dim, final_pool=False, se=se, longterm=longterm)

def create_resnet_custom_v2_pytorch(output_dim, se=False, longterm=False):
    filter_sizes = [256, 512, 1024, 1024, 1024, 2048]
    repeat_sizes = [2, 7, 40, 16, 16, 6]
    return ModelResNet(filter_sizes, repeat_sizes, output_dim, final_pool=False, se=se, longterm=longterm)

def create_resnet_custom_v3_pytorch(output_dim, se=False, longterm=False):
    filter_sizes = [256, 512, 1024, 1024, 2048, 4096]
    repeat_sizes = [2, 7, 19, 19, 2, 2]
    return ModelResNet(filter_sizes, repeat_sizes, output_dim, final_pool=False, se=se, longterm=longterm)


def load_finalized_model(model_file, device=torch.device("cuda:0")):
    from torchvision import models

    artifact = torch.load(model_file, map_location="cuda:0", weights_only=False)

    if "model" not in artifact:
        raise ValueError("Not a finalized model artifact.")

    state_dict = strip_module_prefix(artifact["model"])
    classes = artifact["classes"]
    thresholds = torch.tensor(artifact["thresholds"], dtype=torch.float32)

    input_size = artifact.get("input_size", 512)
    mean = artifact.get("mean", [0.485, 0.456, 0.406])
    std = artifact.get("std", [0.229, 0.224, 0.225])

    num_classes = len(classes)

    # ✅ Force resnet101 (as used in finalize.py)
    model = models.resnet101(weights=None)

    in_features = model.fc.in_features
    model.fc = ResidualHead(in_features, num_classes)

    model.load_state_dict(state_dict, strict=True)

    model = model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    return model, classes, thresholds.to(device), transform, "resnet101"


def predict_image(model, image_path, classes, transform,
                  thresholds,
                  device=torch.device("cuda:0"),
                  top_k=50):

    image = Image.open(image_path).convert("RGB")
    x = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits)[0]

    selected = []

    for i in range(len(classes)):
        if probs[i] >= thresholds[i]:
            selected.append((i, probs[i].item()))

    if not selected and top_k:
        top_vals, top_idx = torch.topk(probs, min(top_k, probs.size(0)))
        selected = [(int(i), float(v)) for i, v in zip(top_idx.tolist(), top_vals.tolist())]

    selected.sort(key=lambda x: x[1], reverse=True)

    return [(classes[i], prob) for i, prob in selected]


def predict_specific_classes(model, image_path, classes, transform,
                             selected_class_names,
                             device=torch.device("cuda:0")):

    image = Image.open(image_path).convert("RGB")
    x = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits)[0]

    # Map class names - indices
    class_to_idx = {c: i for i, c in enumerate(classes)}

    results = []

    for name in selected_class_names:
        if name not in class_to_idx:
            print(f"[WARNING] Class not found: {name}")
            continue

        idx = class_to_idx[name]
        results.append((name, probs[idx].item()))

    return results


def collect_user_classes():
    print("\nEnter class names (press ENTER on empty line to finish):")

    selected = []

    while True:
        c = input("Class: ").strip()
        if c == "":
            break
        selected.append(c)

    print(f"Collected {len(selected)} classes.\n")
    return selected


def get_images_from_path(path):
    if os.path.isfile(path):
        return [path]

    if os.path.isdir(path):
        exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
        files = [
            os.path.join(path, f)
            for f in os.listdir(path)
            if f.lower().endswith(exts)
        ]
        return sorted(files)

    return []


def compute_metrics(all_results, selected_classes):
    # class -> list of probs
    stats = {c: [] for c in selected_classes}

    for image_result in all_results:
        for cls, prob in image_result:
            stats[cls].append(prob)

    print("\n=== METRICS ===")

    for cls in selected_classes:
        values = stats[cls]

        if not values:
            print(f"{cls}: no data")
            continue

        arr = np.array(values)

        print(f"\n{cls}:")
        print(f"  mean:   {arr.mean():.4f}")
        print(f"  median: {np.median(arr):.4f}")
        print(f"  min:    {arr.min():.4f}")
        print(f"  max:    {arr.max():.4f}")
        print(f"  std:    {arr.std():.4f}")
        print(f"  p25: {np.percentile(arr, 25):.4f}")
        print(f"  p75: {np.percentile(arr, 75):.4f}")
        all_vals = np.concatenate([np.array(v) for v in stats.values() if v])
        print("\n--- GLOBAL ---")
        print(f"mean: {all_vals.mean():.4f}")
        print(f"std:  {all_vals.std():.4f}")


# -------------------------
# CLI
# -------------------------
def main():
    parser = argparse.ArgumentParser(description="Test dd_custom_v4 / dd_resnet152 models on single images.")
    parser.add_argument("--model_file", type=str, required=True, help="Path to model .pth file (state_dict).")
    parser.add_argument("--classes_file", type=str, required=False, help="Classes file (one per line).")
    parser.add_argument("--image", type=str, default=None, help="Image path. If missing, run interactively.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability threshold for reporting classes.")
    parser.add_argument("--input_size", type=int, default=512, help="Input size (square). Must match training size.")
    parser.add_argument("--device", type=str, default=None, help="Device (e.g., cuda:0). Auto-detected if omitted.")
    parser.add_argument("--se", action="store_true", help="If model used SE blocks during training, enable this.")
    parser.add_argument("--longterm", action="store_true", help="If model used longterm shortcut during training, enable this.")
    parser.add_argument("--top_k_if_none", type=int, default=50, help="If no predictions exceed threshold, show top_k classes.")
    parser.add_argument("--specific_mode", action="store_true",
                        help="Enable mode to show only user-selected classes (ignores thresholds).")
    args = parser.parse_args()

    selected_classes = None

    if args.specific_mode:
        selected_classes = collect_user_classes()

    device = torch.device(args.device) if args.device else (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    print("Using device:", device)

    # Load finalized model artifact
    try:
        model, classes, thresholds, transform, arch = load_finalized_model(
            args.model_file,
            device=device
        )
    except Exception as e:
        print("Error loading finalized model:", e)
        return

    print(f"Model loaded as: {arch}")
    print(f"Loaded {len(classes)} classes from model file.")

    print(f"Model loaded as: {arch}")

    if args.image:
        paths = get_images_from_path(args.image)

        if not paths:
            print("No valid images found.")
            return

        # SPECIFIC MODE (batch + metrics)
        if args.specific_mode:
            if len(paths) == 1:
                preds = predict_specific_classes(
                    model,
                    paths[0],
                    classes,
                    transform,
                    selected_classes,
                    device=device
                )

                clear_terminal()
                print(f"Image: {paths[0]}")
                print("Predicted classes (label:prob):")
                for lbl, prob in preds:
                    print(f"{lbl}: {prob:.2f}")

            else:
                all_results = []

                for p in paths:
                    preds = predict_specific_classes(
                        model,
                        p,
                        classes,
                        transform,
                        selected_classes,
                        device=device
                    )
                    all_results.append(preds)

                clear_terminal()
                print(f"Processed {len(paths)} images.\n")

                compute_metrics(all_results, selected_classes)

        else:
            # NORMAL MODE (loop)
            for p in paths:
                preds = predict_image(
                    model,
                    p,
                    classes,
                    transform,
                    thresholds=thresholds,
                    device=device,
                    top_k=args.top_k_if_none
                )

                print(f"\nImage: {p}")
                if preds:
                    print("Predicted classes (label:prob):")
                    for lbl, prob in preds:
                        print(f"{lbl}: {prob:.2f}")
                else:
                    print("No predictions above threshold.")
        if preds:
            clear_terminal()
            print("Predicted classes (label:prob):")
            for lbl, p in preds:
                print(f"{lbl}: {p:.2f}")
        else:
            print("No predictions above threshold.")
    else:
        # interactive
        while True:
            path = input("Image path (or 'exit'): ").strip().strip('"').strip(
                "'")

            if path.lower() in ("exit", "quit"):
                break

            if not path:
                continue

            paths = get_images_from_path(path)

            if not paths:
                print("No valid images found:", path)
                continue

            if args.specific_mode:
                # SINGLE IMAGE
                if len(paths) == 1:
                    preds = predict_specific_classes(
                        model,
                        paths[0],
                        classes,
                        transform,
                        selected_classes,
                        device=device
                    )

                    clear_terminal()
                    print(f"Image: {paths[0]}")
                    print("Predicted classes (label:prob):")
                    for lbl, prob in preds:
                        print(f"{lbl}: {prob:.2f}")

                # DIRECTORY - metrics mode
                else:
                    all_results = []

                    for p in paths:
                        preds = predict_specific_classes(
                            model,
                            p,
                            classes,
                            transform,
                            selected_classes,
                            device=device
                        )
                        all_results.append(preds)

                    clear_terminal()
                    print(f"Processed {len(paths)} images.\n")

                    compute_metrics(all_results, selected_classes)

            else:
                for p in paths:
                    preds = predict_image(
                        model,
                        p,
                        classes,
                        transform,
                        thresholds=thresholds,
                        device=device,
                        top_k=args.top_k_if_none
                    )

                    print(f"\nImage: {p}")
                    if preds:
                        print("Predicted classes (label:prob):")
                        for lbl, prob in preds:
                            print(f"{lbl}: {prob:.2f}")
                    else:
                        print("No predictions above threshold.")


if __name__ == "__main__":
    main()
