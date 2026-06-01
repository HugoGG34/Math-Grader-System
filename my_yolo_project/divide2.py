#!/usr/bin/env python3
"""
split_obb_dataset.py

用途：
  将 processed2 (images + labels) 划分为 newdata/{train,val,test}/{images,labels}
  并生成 data.yaml 与 split_stats.csv

默认针对你的路径（可通过参数覆盖）：
  src_images: ./processed2/images
  src_labels: ./processed2/labels
  out_dir:    ./newdata

示例：
  python split_obb_dataset.py
  python split_obb_dataset.py --train 0.8 --val 0.1 --test 0.1 --seed 0 --prefer_originals
"""

import os
import shutil
import random
import argparse
import glob
import csv
from collections import defaultdict

def list_images_labels(img_dir, lbl_dir):
    exts = ('*.jpg','*.jpeg','*.png','*.bmp','*.tif','*.tiff')
    images = []
    for e in exts:
        images.extend(glob.glob(os.path.join(img_dir, e)))
    images = sorted(images)
    image_basenames = {os.path.splitext(os.path.basename(p))[0]: p for p in images}
    labels = glob.glob(os.path.join(lbl_dir, '*.txt'))
    labels = sorted(labels)
    label_basenames = {os.path.splitext(os.path.basename(p))[0]: p for p in labels}
    matched = []
    unmatched_imgs = []
    unmatched_lbls = []
    for name, ip in image_basenames.items():
        if name in label_basenames:
            matched.append((name, ip, label_basenames[name]))
        else:
            unmatched_imgs.append(ip)
    for name, lp in label_basenames.items():
        if name not in image_basenames:
            unmatched_lbls.append(lp)
    return matched, unmatched_imgs, unmatched_lbls

def ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def parse_obb_label_file(lbl_path):
    """读取 OBB label 文件，返回每行类别列表（class index strings）"""
    classes = []
    bbox_count = 0
    if not os.path.exists(lbl_path):
        return classes, 0
    with open(lbl_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 9:
                classes.append(parts[0])
                bbox_count += 1
    return classes, bbox_count

def write_data_yaml(out_dir, train_rel, val_rel, test_rel, names):
    data_yaml = {
        'train': train_rel,
        'val': val_rel,
        'test': test_rel,
        'nc': len(names),
        'names': {i: n for i,n in enumerate(names)}
    }
    import yaml
    out_yaml_path = os.path.join(out_dir, 'data.yaml')
    with open(out_yaml_path, 'w') as f:
        yaml.dump(data_yaml, f, sort_keys=False)
    return out_yaml_path

def split_and_copy(matched, out_dir, train_rate, val_rate, test_rate, seed, prefer_originals=False, orig_token='_orig'):
    random.seed(seed)
    # matched: list of (name, img_path, label_path)
    names = [m[0] for m in matched]
    # classify originals vs augmented by token
    originals = [m for m in matched if (orig_token in m[0] or '_aug' not in m[0])]
    augeds = [m for m in matched if m not in originals]

    total = len(matched)
    n_train = int(train_rate * total)
    n_val = int(val_rate * total)
    n_test = total - n_train - n_val

    # If prefer_originals, sample val+test from originals if possible
    val_test_needed = n_val + n_test
    selected_val_test = []
    if prefer_originals and len(originals) >= val_test_needed:
        random.shuffle(originals)
        selected_val_test = originals[:val_test_needed]
        remaining_pool = [m for m in matched if m not in selected_val_test]
        random.shuffle(remaining_pool)
        train = remaining_pool[:n_train]
        rest = remaining_pool[n_train:]
        # split rest to val/test based on needed counts
        val = selected_val_test[:n_val]
        test = selected_val_test[n_val:n_val+n_test]
        # if not enough val/test from originals-edge case handled above
    else:
        # simple shuffle entire matched set
        random.shuffle(matched)
        train = matched[:n_train]
        val = matched[n_train:n_train+n_val]
        test = matched[n_train+n_val:]
        return train, val, test  # no prefer_original seam

    # if we reach here, we used selective originals
    # ensure val/test filled, else fill from remaining pool
    if len(val) < n_val:
        need = n_val - len(val)
        val.extend(rest[:need])
        rest = rest[need:]
    if len(test) < n_test:
        need = n_test - len(test)
        test.extend(rest[:need])
        rest = rest[need:]
    return train, val, test

def copy_subset(subset, dst_root):
    img_dst = os.path.join(dst_root, 'images')
    lbl_dst = os.path.join(dst_root, 'labels')
    ensure_dir(img_dst); ensure_dir(lbl_dst)
    counts = {'images':0, 'labels':0, 'bbox':0}
    for name, ip, lp in subset:
        new_ip = os.path.join(img_dst, os.path.basename(ip))
        new_lp = os.path.join(lbl_dst, os.path.basename(lp))
        shutil.copy2(ip, new_ip)
        shutil.copy2(lp, new_lp)
        counts['images'] += 1
        counts['labels'] += 1
        # count bboxes
        _, bcount = parse_obb_label_file(new_lp)
        counts['bbox'] += bcount
    return counts

def aggregate_class_counts(subset):
    cls_counts = defaultdict(int)
    for name, ip, lp in subset:
        classes, bcount = parse_obb_label_file(lp)
        for c in classes:
            cls_counts[int(c)] += 1
    return cls_counts

def detect_names_from_labels(matched):
    # scan all labels, collect present classes, return sorted name list "class_0",...
    class_set = set()
    for name, ip, lp in matched:
        classes, _ = parse_obb_label_file(lp)
        for c in classes:
            try:
                class_set.add(int(float(c)))
            except:
                pass
    if not class_set:
        return ['object']  # fallback
    maxc = max(class_set)
    names = []
    for i in range(maxc+1):
        if i in class_set:
            names.append(f'class_{i}')
        else:
            names.append(f'class_{i}')
    return names

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src_images', type=str, default='./processed2/images')
    parser.add_argument('--src_labels', type=str, default='./processed2/labels')
    parser.add_argument('--out_dir', type=str, default='./divided_data3')
    parser.add_argument('--train', type=float, default=0.8)
    parser.add_argument('--val', type=float, default=0.1)
    parser.add_argument('--test', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--prefer_originals', action='store_true', help='prefer original (non-_aug) files for val/test')
    parser.add_argument('--orig_token', type=str, default='_orig', help='token indicating original images if used')
    args = parser.parse_args()

    assert abs(args.train + args.val + args.test - 1.0) < 1e-6, "train+val+test must sum to 1.0"

    matched, unmatched_imgs, unmatched_lbls = list_images_labels(args.src_images, args.src_labels)
    print(f"Found {len(matched)} matched image/label pairs")
    if unmatched_imgs:
        print(f"Warning: {len(unmatched_imgs)} images without labels (will be ignored). Example:", unmatched_imgs[:5])
    if unmatched_lbls:
        print(f"Warning: {len(unmatched_lbls)} labels without images (will be ignored). Example:", unmatched_lbls[:5])

    train_set, val_set, test_set = split_and_copy(matched, args.out_dir, args.train, args.val, args.test, args.seed, args.prefer_originals, args.orig_token)

    # prepare directories and copy files
    train_dir = os.path.join(args.out_dir, 'train')
    val_dir = os.path.join(args.out_dir, 'val')
    test_dir = os.path.join(args.out_dir, 'test')
    for d in [train_dir, val_dir, test_dir]:
        ensure_dir(os.path.join(d, 'images'))
        ensure_dir(os.path.join(d, 'labels'))

    print("Copying train set...")
    train_counts = copy_subset(train_set, train_dir)
    print("Copying val set...")
    val_counts = copy_subset(val_set, val_dir)
    print("Copying test set...")
    test_counts = copy_subset(test_set, test_dir)

    # detect class names (simple)
    names = detect_names_from_labels(matched)
    data_yaml_path = write_data_yaml(args.out_dir,
                                    os.path.join('train','images'),
                                    os.path.join('val','images'),
                                    os.path.join('test','images'),
                                    names)
    print("Wrote data.yaml to", data_yaml_path)

    # write stats csv
    stats_csv = os.path.join(args.out_dir, 'split_stats.csv')
    with open(stats_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['subset','n_images','n_labels','n_bboxes'])
        writer.writerow(['train', train_counts['images'], train_counts['labels'], train_counts['bbox']])
        writer.writerow(['val', val_counts['images'], val_counts['labels'], val_counts['bbox']])
        writer.writerow(['test', test_counts['images'], test_counts['labels'], test_counts['bbox']])
    print("Saved split stats to", stats_csv)

    # class-wise counts
    for subset_name, subset in [('train', train_set), ('val', val_set), ('test', test_set)]:
        cls_counts = aggregate_class_counts(subset)
        print(f"Class counts for {subset_name} (class:count):", dict(cls_counts))

    print("Done. Output structure:")
    print(args.out_dir)
    print("  - train/images  train/labels")
    print("  - val/images    val/labels")
    print("  - test/images   test/labels")
    print("Use the generated data.yaml for training (paths are relative to the data.yaml location).")

if __name__ == '__main__':
    main()
