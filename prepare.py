import os
import argparse
import csv
import json
import sqlite3
import hashlib
from collections import Counter
from PIL import Image, ImageFile
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import warnings

# Suppress PIL warnings
warnings.filterwarnings("ignore", category=UserWarning, module="PIL")
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None


# ========================== Configuration ==========================

WEBP_QUALITY = 95          # Quality when converting to WebP (1-100)
FORCE_WEBP_EXT = True      # Convert all images to WebP (saves space)
MAX_WORKERS = 4            # Parallel image processing threads
BATCH_SIZE = 1000          # DB commit batch size



def parse_args():
    parser = argparse.ArgumentParser(
        description="Build a multi-label image dataset from raw images and a label file."
    )
    # Input
    parser.add_argument("--images", "-i", required=True,
                        help="Directory containing original images")
    parser.add_argument("--labels", "-l", required=True,
                        help="Path to label file (CSV or JSON)")
    parser.add_argument("--output", "-o", required=True,
                        help="Output directory for the processed dataset")

    # Label file format
    parser.add_argument("--format", choices=["csv", "json"], default="csv",
                        help="Format of the label file (default: csv)")
    parser.add_argument("--image_col", default="image_id",
                        help="Column name for image filename (CSV only)")
    parser.add_argument("--label_col", default="labels",
                        help="Column name for labels (CSV only)")
    parser.add_argument("--label_delimiter", default=" ",
                        help="Delimiter for multiple labels in a cell (default: space)")

    # Image processing
    parser.add_argument("--resize", action="store_true",
                        help="Enable image resizing")
    parser.add_argument("--size", type=int, nargs=2, metavar=('W', 'H'),
                        help="Target size (width height) when resizing")

    # Label filtering
    parser.add_argument("--filter", action="store_true",
                        help="Enable label filtering (whitelist/blacklist/top-n/min-count)")
    parser.add_argument("--whitelist", type=str,
                        help="Text file with allowed labels (one per line)")
    parser.add_argument("--blacklist", type=str,
                        help="Text file with excluded labels (one per line)")
    parser.add_argument("--top-n", type=int,
                        help="Keep only the N most frequent labels")
    parser.add_argument("--min-count", type=int, default=1,
                        help="Minimum number of images a label must appear in")

    # Output files
    parser.add_argument("--classes-out", default="classes.txt",
                        help="Output file for class list (relative to output dir)")
    parser.add_argument("--freq-out", default="label_frequencies.txt",
                        help="Output file for label frequencies")

    return parser.parse_args()



def load_label_file(args):
    """Load image - list of labels mapping from CSV or JSON."""
    data = {}
    if args.format == "csv":
        with open(args.labels, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                raise ValueError("CSV file has no header row")

            # Try to find the image column
            image_col = args.image_col
            if image_col not in reader.fieldnames:
                # Try common alternatives
                alternatives = ["ImageID", "image_id", "image", "id", "filename"]
                found = None
                for alt in alternatives:
                    if alt in reader.fieldnames:
                        found = alt
                        break
                if found:
                    print(f"Warning: column '{args.image_col}' not found, using '{found}' instead.")
                    image_col = found
                else:
                    raise KeyError(f"Image column not found. Available columns: {reader.fieldnames}")

            # Try to find the label column
            label_col = args.label_col
            if label_col not in reader.fieldnames:
                alternatives = ["Labels", "labels", "tag", "tags", "label"]
                found = None
                for alt in alternatives:
                    if alt in reader.fieldnames:
                        found = alt
                        break
                if found:
                    print(f"Warning: column '{args.label_col}' not found, using '{found}' instead.")
                    label_col = found
                else:
                    raise KeyError(f"Label column not found. Available columns: {reader.fieldnames}")

            for row in reader:
                img_name = row[image_col].strip()
                labels_str = row[label_col].strip()
                if not img_name or not labels_str:
                    continue
                # Split using the specified delimiter
                labels = [l.strip() for l in labels_str.split(args.label_delimiter) if l.strip()]
                data[img_name] = labels
    elif args.format == "json":
        with open(args.labels, "r", encoding="utf-8") as f:
            entries = json.load(f)
            for entry in entries:
                # Try to get image name from various possible keys
                img_name = entry.get("image") or entry.get(args.image_col) or entry.get("ImageID") or entry.get("id")
                if not img_name:
                    continue
                labels_raw = entry.get("labels") or entry.get(args.label_col) or entry.get("Labels")
                if not labels_raw:
                    continue
                if isinstance(labels_raw, str):
                    labels = [l.strip() for l in labels_raw.split(args.label_delimiter) if l.strip()]
                elif isinstance(labels_raw, list):
                    labels = [str(l).strip() for l in labels_raw if str(l).strip()]
                else:
                    continue
                data[str(img_name)] = labels
    else:
        raise ValueError("Unsupported label format")
    return data


def load_set_from_file(path):
    """Load a set of labels from a text file (one per line)."""
    if not path or not os.path.exists(path):
        return set()
    with open(path, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip() and not line.startswith("#")}


def compute_label_frequencies(label_map):
    counter = Counter()
    for labels in label_map.values():
        counter.update(labels)
    return counter


def filter_labels_by_frequency(counter, top_n=None, min_count=1):
    """Return set of labels that satisfy top_n and/or min_count."""
    if top_n is None and min_count <= 1:
        return set(counter.keys())
    # Sort by frequency descending
    sorted_labels = [label for label, _ in counter.most_common()]
    kept = set()
    for label in sorted_labels:
        if counter[label] < min_count:
            break
        kept.add(label)
        if top_n and len(kept) >= top_n:
            break
    return kept


def apply_whitelist_blacklist(kept, whitelist, blacklist):
    """Add whitelist labels, remove blacklist labels (whitelist overrides)."""
    if whitelist:
        kept |= whitelist
    if blacklist:
        kept -= blacklist
    return kept


def compute_image_sha256(image_path):
    """Return SHA-256 hash of the image file content."""
    hasher = hashlib.sha256()
    with open(image_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def process_and_save_image(src_path, dst_dir, resize_enabled, target_size):
    """
    Copy or resize an image to dst_dir.
    Returns (new_filename, success).
    """
    try:
        # Check source validity
        if not os.path.exists(src_path) or os.path.getsize(src_path) == 0:
            return None, False
        with Image.open(src_path) as img:
            img.verify()          # Quick integrity check
        # Re-open after verify (PIL needs a fresh handle)
        with Image.open(src_path) as img:
            # Determine output extension
            if FORCE_WEBP_EXT:
                ext = ".webp"
            else:
                orig_ext = os.path.splitext(src_path)[1].lower()
                ext = orig_ext if orig_ext in (".jpg", ".jpeg", ".png", ".webp") else ".jpg"

            # Generate unique filename based on content hash
            file_hash = compute_image_sha256(src_path)
            new_filename = f"{file_hash}{ext}"
            dst_path = os.path.join(dst_dir, new_filename)

            # If file already exists, skip processing (but still count as success)
            if os.path.exists(dst_path):
                return new_filename, True

            # Resize if requested
            if resize_enabled and target_size:
                target_w, target_h = target_size
                # Only resize if dimensions differ
                if img.size != (target_w, target_h):
                    img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
                    # If converting to WebP, save with quality
                # else: keep original image data

            # Save the image
            if FORCE_WEBP_EXT:
                # Convert to RGB if necessary
                if img.mode not in ("RGB", "RGBA"):
                    img = img.convert("RGB")
                img.save(dst_path, format="WEBP", quality=WEBP_QUALITY, method=6)
            else:
                # Keep original format as much as possible
                img.save(dst_path, quality=95, optimize=True)
            return new_filename, True
    except Exception as e:
        print(f"Error processing {src_path}: {e}")
        return None, False



def init_db(db_path):
    """Create tables for images, labels, and image-label mapping."""
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS images (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_path TEXT UNIQUE
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS labels (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            label_name TEXT UNIQUE
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS image_labels (
            image_id INTEGER,
            label_id INTEGER,
            FOREIGN KEY(image_id) REFERENCES images(id),
            FOREIGN KEY(label_id) REFERENCES labels(id),
            PRIMARY KEY (image_id, label_id)
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS processed_files (
            source_path TEXT PRIMARY KEY
        )
    """)
    conn.commit()
    return conn


def build_dataset(args, label_map, kept_labels):
    """Main processing loop with checkpointing."""
    os.makedirs(args.output, exist_ok=True)
    images_dir = os.path.join(args.output, "images")
    os.makedirs(images_dir, exist_ok=True)

    db_path = os.path.join(args.output, "dataset.db")
    conn = init_db(db_path)
    c = conn.cursor()

    # Load already processed source images
    c.execute("SELECT source_path FROM processed_files")
    processed_sources = {row[0] for row in c.fetchall()}

    # Prepare label id mapping
    label_to_id = {}
    for label in sorted(kept_labels):
        c.execute("INSERT OR IGNORE INTO labels (label_name) VALUES (?)", (label,))
        conn.commit()
        c.execute("SELECT id FROM labels WHERE label_name = ?", (label,))
        label_to_id[label] = c.fetchone()[0]

    # Collect all image files from images directory
    image_extensions = (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".webp")
    all_images = []
    for root, _, files in os.walk(args.images):
        for f in files:
            if f.lower().endswith(image_extensions):
                full_path = os.path.join(root, f)
                rel_path = os.path.relpath(full_path, args.images)
                all_images.append((full_path, rel_path))

    # Filter to those that have labels and are not yet processed
    pending = []
    for full_path, rel_path in all_images:
        if full_path in processed_sources:
            continue
        basename = os.path.basename(full_path)
        key = None
        if basename in label_map:
            key = basename
        elif rel_path in label_map:
            key = rel_path
        elif full_path in label_map:
            key = full_path
        else:
            stem = os.path.splitext(basename)[0]
            if stem in label_map:
                key = stem
        if key is None:
            continue   # No labels for this image, skip
        labels_for_image = [lbl for lbl in label_map[key] if lbl in kept_labels]
        if not labels_for_image:
            continue
        pending.append((full_path, labels_for_image))

    print(f"Found {len(pending)} images to process (out of {len(all_images)} total, {len(processed_sources)} already done)")

    if not pending:
        conn.close()
        return

    # Process images in parallel
    results = []   # list of (image_path, labels, new_filename)
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {}
        for src_path, _ in pending:
            futures[executor.submit(process_and_save_image, src_path, images_dir, args.resize, args.size)] = src_path

        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing images"):
            src_path = futures[future]
            try:
                new_filename, success = future.result()
                if not success:
                    continue
                labels = next(lbl for path, lbl in pending if path == src_path)
                results.append((src_path, labels, new_filename))
            except Exception as e:
                print(f"Error processing {src_path}: {e}")

    # Insert into database in batches
    image_batch = []
    image_label_batch = []
    processed_batch = []

    for src_path, labels, new_filename in results:
        rel_image_path = os.path.join("images", new_filename)
        # Insert image
        c.execute("INSERT INTO images (image_path) VALUES (?)", (rel_image_path,))
        image_id = c.lastrowid
        # Insert image-label relations
        for label in labels:
            label_id = label_to_id[label]
            image_label_batch.append((image_id, label_id))
        # Mark source as processed
        processed_batch.append((src_path,))

        # Commit periodically
        if len(image_label_batch) >= BATCH_SIZE:
            c.executemany("INSERT OR IGNORE INTO image_labels VALUES (?, ?)", image_label_batch)
            c.executemany("INSERT OR IGNORE INTO processed_files VALUES (?)", processed_batch)
            conn.commit()
            image_label_batch.clear()
            processed_batch.clear()

    # Final commit
    if image_label_batch:
        c.executemany("INSERT OR IGNORE INTO image_labels VALUES (?, ?)", image_label_batch)
        c.executemany("INSERT OR IGNORE INTO processed_files VALUES (?)", processed_batch)
        conn.commit()

    # Create indexes for performance
    c.execute("CREATE INDEX IF NOT EXISTS idx_image_labels_image ON image_labels(image_id)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_image_labels_label ON image_labels(label_id)")
    conn.close()
    print(f"Database saved to {db_path}")


def write_statistics(output_dir, label_counter, kept_labels, freq_filename, classes_filename):
    """Write label frequencies and class list."""
    freq_path = os.path.join(output_dir, freq_filename)
    class_path = os.path.join(output_dir, classes_filename)

    # Write frequencies (all labels, sorted)
    with open(freq_path, "w", encoding="utf-8") as f:
        for label, count in label_counter.most_common():
            f.write(f"{label}\t{count}\n")
    print(f"Label frequencies saved to {freq_path}")

    # Write final class list (kept labels, sorted)
    with open(class_path, "w", encoding="utf-8") as f:
        for label in sorted(kept_labels):
            f.write(label + "\n")
    print(f"Class list ({len(kept_labels)} labels) saved to {class_path}")



def main():
    args = parse_args()

    # 1. Load image - labels mapping
    print("Loading label file...")
    label_map = load_label_file(args)
    print(f"Loaded {len(label_map)} image-label entries")

    # 2. Compute label frequencies
    label_counter = compute_label_frequencies(label_map)
    print(f"Total distinct labels: {len(label_counter)}")

    # 3. Determine which labels to keep (filtering)
    if args.filter:
        kept = filter_labels_by_frequency(label_counter, args.top_n, args.min_count)
        whitelist = load_set_from_file(args.whitelist) if args.whitelist else set()
        blacklist = load_set_from_file(args.blacklist) if args.blacklist else set()
        kept = apply_whitelist_blacklist(kept, whitelist, blacklist)
        print(f"Keeping {len(kept)} labels after filtering")
    else:
        kept = set(label_counter.keys())
        print(f"Keeping all {len(kept)} labels (filtering disabled)")

    if not kept:
        print("No labels kept. Exiting.")
        return

    # 4. Build the dataset (copy/resize images, create DB)
    build_dataset(args, label_map, kept)

    # 5. Write statistics
    write_statistics(args.output, label_counter, kept, args.freq_out, args.classes_out)

    print("Done!")


if __name__ == "__main__":
    main()