import os
import sqlite3
import argparse
from collections import Counter



def parse_args():
    p = argparse.ArgumentParser(
        description="Prune multi-label dataset DB and generate filtered class list"
    )
    p.add_argument("--db", help="Input SQLite DB (will be replaced by pruned version, original renamed to .original)")
    p.add_argument("--whitelist", help="Whitelist labels file (one per line)")
    p.add_argument("--blacklist", help="Blacklist labels file (one per line)")
    p.add_argument("--top-n", type=int, help="Keep only top N most frequent labels")
    p.add_argument("--min-count", type=int, default=1,
                   help="Minimum occurrences per label (default: 1)")
    p.add_argument("--label-stats-out", default="label_frequencies.txt",
                   help="Output file for label statistics")
    p.add_argument("--classes-out", default="classes.txt",
                   help="Output file for final class list")
    return p.parse_args()



def prompt_if_none(value, prompt, cast=str):
    if value is not None:
        return value
    while True:
        raw = input(prompt).strip()
        if raw == "":
            return None
        try:
            return cast(raw)
        except Exception:
            print("Invalid input.")


def load_label_file(path):
    if not path or not os.path.exists(path):
        return set()
    with open(path, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip() and not line.startswith("#")}


def get_label_counts(db_path):
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    query = """
        SELECT l.label_name, COUNT(il.image_id)
        FROM labels l
        JOIN image_labels il ON l.id = il.label_id
        GROUP BY l.id
    """
    c.execute(query)
    counter = Counter()
    for label_name, cnt in c.fetchall():
        counter[label_name] = cnt
    conn.close()
    return counter


def write_label_stats(counter, out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        for label, cnt in counter.most_common():
            f.write(f"{label}\t{cnt}\n")



def create_pruned_db(src_db, dst_db, kept_labels):
    conn_src = sqlite3.connect(src_db)
    c_src = conn_src.cursor()

    conn_dst = sqlite3.connect(dst_db)
    c_dst = conn_dst.cursor()

    # Create schema
    c_dst.execute("""
        CREATE TABLE images (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_path TEXT UNIQUE
        )
    """)
    c_dst.execute("""
        CREATE TABLE labels (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            label_name TEXT UNIQUE
        )
    """)
    c_dst.execute("""
        CREATE TABLE image_labels (
            image_id INTEGER,
            label_id INTEGER,
            FOREIGN KEY(image_id) REFERENCES images(id),
            FOREIGN KEY(label_id) REFERENCES labels(id),
            PRIMARY KEY (image_id, label_id)
        )
    """)
    conn_dst.commit()

    # Insert kept labels
    label_name_to_new_id = {}
    for label in sorted(kept_labels):
        c_dst.execute("INSERT INTO labels (label_name) VALUES (?)", (label,))
        label_name_to_new_id[label] = c_dst.lastrowid
    conn_dst.commit()

    # Get all images and their labels from source
    query = """
        SELECT i.id, i.image_path, l.label_name
        FROM images i
        JOIN image_labels il ON i.id = il.image_id
        JOIN labels l ON il.label_id = l.id
    """
    c_src.execute(query)
    rows = c_src.fetchall()

    # Group by image path
    image_to_labels = {}
    for img_id, img_path, label_name in rows:
        image_to_labels.setdefault(img_path, []).append(label_name)

    # Process each image
    removed_images = 0
    kept_images = 0
    batch_size = 1000
    image_label_batch = []

    for img_path, labels in image_to_labels.items():
        # Keep only labels that are in kept_labels
        valid_labels = [lbl for lbl in labels if lbl in kept_labels]
        if not valid_labels:
            removed_images += 1
            continue

        kept_images += 1
        # Insert image
        c_dst.execute("INSERT INTO images (image_path) VALUES (?)", (img_path,))
        image_id = c_dst.lastrowid

        # Prepare image-label relations
        for lbl in valid_labels:
            label_id = label_name_to_new_id[lbl]
            image_label_batch.append((image_id, label_id))

        # Commit in batches
        if len(image_label_batch) >= batch_size:
            c_dst.executemany(
                "INSERT OR IGNORE INTO image_labels (image_id, label_id) VALUES (?, ?)",
                image_label_batch
            )
            conn_dst.commit()
            image_label_batch.clear()

    if image_label_batch:
        c_dst.executemany(
            "INSERT OR IGNORE INTO image_labels (image_id, label_id) VALUES (?, ?)",
            image_label_batch
        )
        conn_dst.commit()

    conn_src.close()
    conn_dst.close()

    print(f"Kept {kept_images} images, removed {removed_images} images.")
    print(f"Kept {len(kept_labels)} labels.")


def optimize_db(db_path):
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("CREATE INDEX IF NOT EXISTS idx_image_path ON images(image_path)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_label_name ON labels(label_name)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_image_labels_image ON image_labels(image_id)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_image_labels_label ON image_labels(label_id)")
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA synchronous=NORMAL")
    c.execute("PRAGMA cache_size=-1000000")
    conn.commit()
    conn.execute("VACUUM")
    conn.close()



def main():
    args = parse_args()

    db_path = args.db
    if db_path is None:
        db_path = input("Input DB path: ").strip().replace('"', '').replace("'", "")
        if not db_path:
            print("No database path provided. Exiting.")
            return
    if not os.path.exists(db_path):
        print(f"Database not found: {db_path}")
        return

    # Count label frequencies
    print("Counting label frequencies...")
    counter = get_label_counts(db_path)
    print(f"Total unique labels: {len(counter)}")

    # Ask for cutoffs if not provided
    top_n = args.top_n
    if top_n is None:
        top_n = prompt_if_none(None, "Keep top N labels (0 = all): ", int)
        if top_n is None:
            top_n = 0
    min_count = args.min_count
    if min_count is None:
        min_count = prompt_if_none(None, "Minimum count M (default 1): ", int)
        if min_count is None:
            min_count = 1

    # Load whitelist/blacklist
    whitelist = load_label_file(args.whitelist)
    blacklist = load_label_file(args.blacklist)

    # Compute kept labels based on frequency
    kept = set()
    for label, cnt in counter.most_common():
        if cnt < min_count:
            break
        kept.add(label)
        if top_n and len(kept) >= top_n:
            break

    # Apply whitelist/blacklist (whitelist overrides blacklist)
    if whitelist:
        kept |= whitelist
    if blacklist:
        kept -= blacklist

    print(f"Final class count: {len(kept)}")

    # Write classes and stats (in the same directory as the input DB)
    db_dir = os.path.dirname(os.path.abspath(db_path)) or "."
    label_stats_path = os.path.join(db_dir, args.label_stats_out)
    classes_path = os.path.join(db_dir, args.classes_out)

    with open(classes_path, "w", encoding="utf-8") as f:
        for lbl in sorted(kept):
            f.write(lbl + "\n")
    print(f"Classes written to {classes_path}")

    write_label_stats(counter, label_stats_path)
    print(f"Label statistics written to {label_stats_path}")

    # Backup original DB by renaming it with .original suffix
    backup_path = db_path + ".original"
    if os.path.exists(backup_path):
        print(f"Warning: Backup already exists at {backup_path}. Overwriting.")
        os.remove(backup_path)
    os.rename(db_path, backup_path)
    print(f"Original DB renamed to {backup_path}")

    # Create pruned database with the original name
    print("Pruning database...")
    create_pruned_db(backup_path, db_path, kept)
    optimize_db(db_path)
    print(f"Pruned database saved to {db_path} (original name)")
    print("Done.")


if __name__ == "__main__":
    main()