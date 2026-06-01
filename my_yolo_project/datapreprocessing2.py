#!/usr/bin/env python3
"""
augment_obb_dataset.py - variant with hardcoded default paths for your environment.

Defaults:
  src_images: /workspace/yolo-label/images
  src_labels: /workspace/yolo-label/labels
  out_dir:    processed2

You may still override via CLI if needed.

Example:
  python augment_obb_dataset.py
  python augment_obb_dataset.py --aug_per_image 2 --workers 4
"""

import os
import cv2
import numpy as np
import random
import glob
import argparse
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import csv

# --------------------- utils ---------------------
def ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def imread_unicode(path):
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img

def imwrite_unicode(path, img):
    ext = os.path.splitext(path)[1]
    is_success, enc = cv2.imencode(ext, img)
    if is_success:
        enc.tofile(path)
        return True
    else:
        return cv2.imwrite(path, img)

def yolo_to_corners(xc, yc, w, h, img_w, img_h):
    cx = float(xc) * img_w
    cy = float(yc) * img_h
    bw = float(w) * img_w
    bh = float(h) * img_h
    xmin = cx - bw/2.0
    ymin = cy - bh/2.0
    xmax = cx + bw/2.0
    ymax = cy + bh/2.0
    corners = np.array([
        [xmin, ymin],
        [xmax, ymin],
        [xmax, ymax],
        [xmin, ymax]
    ], dtype=np.float32)
    return corners

def corners_to_normalized_line(corners, img_w, img_h):
    xs = corners[:,0] / img_w
    ys = corners[:,1] / img_h
    vals = []
    for x,y in zip(xs, ys):
        x = float(np.clip(x, 0.0, 1.0))
        y = float(np.clip(y, 0.0, 1.0))
        vals.append(f"{x:.6f}")
        vals.append(f"{y:.6f}")
    return " ".join(vals)

def to_3x3(M):
    M3 = np.eye(3, dtype=np.float32)
    M3[0:2,:] = M
    return M3

def transform_points(points, M3):
    pts = points.reshape(-1,1,2).astype(np.float32)
    dst = cv2.perspectiveTransform(pts, M3)
    return dst.reshape(-1,2)

def minimal_rotated_box_from_points(points):
    rect = cv2.minAreaRect(points.astype(np.float32))
    box = cv2.boxPoints(rect)
    return box.astype(np.float32)

# ------------------ random transform generator ------------------
def random_geometric_M(img_w, img_h, max_rotate=25, max_shear=0.12, perspective=0.03, scale_var=0.18):
    angle = random.uniform(-max_rotate, max_rotate)
    scale = 1.0 + random.uniform(-scale_var, scale_var)
    Mrot = cv2.getRotationMatrix2D((img_w/2.0, img_h/2.0), angle, scale)
    M = to_3x3(Mrot)

    pts1 = np.float32([[0,0],[img_w-1,0],[0,img_h-1]])
    dx = random.uniform(-max_shear*img_w, max_shear*img_w)
    dy = random.uniform(-max_shear*img_h, max_shear*img_h)
    pts2 = np.float32([[dx,dy],[img_w-1+dx*0.3, dy*0.15],[dx*0.15, img_h-1+dy*0.3]])
    Maff = cv2.getAffineTransform(pts1, pts2)
    Maff3 = to_3x3(Maff)
    M = Maff3 @ M

    margin = int(min(img_w, img_h) * perspective)
    src = np.float32([[0,0],[img_w-1,0],[img_w-1,img_h-1],[0,img_h-1]])
    dst = src + np.float32([
        [random.uniform(-margin, margin), random.uniform(-margin, margin)],
        [random.uniform(-margin, margin), random.uniform(-margin, margin)],
        [random.uniform(-margin, margin), random.uniform(-margin, margin)],
        [random.uniform(-margin, margin), random.uniform(-margin, margin)]
    ])
    Mper = cv2.getPerspectiveTransform(src, dst)
    M = Mper @ M

    return M

# ------------------ per-image processing ------------------
def process_one(params):
    img_path = params['img_path']
    label_path = params['label_path']
    out_img_dir = params['out_img_dir']
    out_label_dir = params['out_label_dir']
    aug_per_image = params['aug_per_image']
    keep_original = params['keep_original']
    max_rotate = params['max_rotate']
    max_shear = params['max_shear']
    perspective = params['perspective']
    scale_var = params['scale_var']
    min_box_area_px = params['min_box_area_px']
    seed = params['seed']
    debug_idx = params.get('debug_idx', -1)

    if seed is not None:
        random.seed(seed + abs(hash(img_path)) % 1000000)

    base = os.path.splitext(os.path.basename(img_path))[0]
    img = imread_unicode(img_path)
    if img is None:
        return {'img': img_path, 'ok': False, 'reason': 'read_fail'}
    h, w = img.shape[:2]

    labels = []
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls = parts[0]
                    try:
                        xc, yc, bw, bh = map(float, parts[1:5])
                        labels.append((cls, xc, yc, bw, bh))
                    except:
                        continue

    original_boxes = len(labels)
    produced = 0
    dropped_boxes_total = 0

    if keep_original:
        out_img_path = os.path.join(out_img_dir, f"{base}_orig.jpg")
        out_label_path = os.path.join(out_label_dir, f"{base}_orig.txt")
        imwrite_unicode(out_img_path, img)
        out_lines = []
        for cls, xc, yc, bw, bh in labels:
            corners = yolo_to_corners(xc, yc, bw, bh, w, h)
            box_pts = minimal_rotated_box_from_points(corners)
            line = f"{cls} " + corners_to_normalized_line(box_pts, w, h)
            out_lines.append(line)
        with open(out_label_path, 'w') as f:
            for ln in out_lines:
                f.write(ln + "\n")

    for i in range(aug_per_image):
        M = random_geometric_M(w, h, max_rotate=max_rotate, max_shear=max_shear,
                               perspective=perspective, scale_var=scale_var)
        warped = cv2.warpPerspective(img, M, (w,h), flags=cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=(255,255,255))
        out_lines = []
        dropped = 0
        for cls, xc, yc, bw, bh in labels:
            corners = yolo_to_corners(xc, yc, bw, bh, w, h)
            try:
                corners_t = transform_points(corners, M)
            except Exception:
                dropped += 1
                continue
            corners_t[:,0] = np.clip(corners_t[:,0], 0, w-1)
            corners_t[:,1] = np.clip(corners_t[:,1], 0, h-1)
            xs = corners_t[:,0]; ys = corners_t[:,1]
            bbox_w = xs.max() - xs.min()
            bbox_h = ys.max() - ys.min()
            area = bbox_w * bbox_h
            if bbox_w < 2 or bbox_h < 2 or area < (min_box_area_px):
                dropped += 1
                continue
            box_pts = minimal_rotated_box_from_points(corners_t)
            line = f"{cls} " + corners_to_normalized_line(box_pts, w, h)
            out_lines.append(line)

        if len(out_lines) == 0:
            dropped_boxes_total += dropped
            continue

        out_img_path = os.path.join(out_img_dir, f"{base}_aug{i}.jpg")
        out_label_path = os.path.join(out_label_dir, f"{base}_aug{i}.txt")
        imwrite_unicode(out_img_path, warped)
        with open(out_label_path, 'w') as f:
            for ln in out_lines:
                f.write(ln + "\n")
        produced += 1
        dropped_boxes_total += dropped

        if debug_idx is not None and debug_idx >= 0 and i == 0 and debug_idx > 0:
            vis = warped.copy()
            for ln in out_lines:
                parts = ln.split()
                cls = parts[0]
                coords = list(map(float, parts[1:]))
                pts = np.array(coords, dtype=np.float32).reshape(4,2)
                pts_px = np.zeros_like(pts)
                pts_px[:,0] = pts[:,0] * w
                pts_px[:,1] = pts[:,1] * h
                pts_px = pts_px.astype(np.int32)
                cv2.polylines(vis, [pts_px], True, (0,255,0), 2)
                cv2.putText(vis, str(cls), tuple(pts_px[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
            vis_path = os.path.join(out_img_dir, f"{base}_aug{i}_vis.jpg")
            imwrite_unicode(vis_path, vis)

    return {
        'img': img_path,
        'ok': True,
        'original_boxes': original_boxes,
        'produced_images': produced,
        'dropped_boxes': int(dropped_boxes_total)
    }

# ------------------ main ------------------
def main():
    default_src_images = "/workspace/my_yolo_project/divided_data1/train/images"
    default_src_labels = "/workspace/my_yolo_project/divided_data1/train/labels"
    default_out_dir = "/workspace/my_yolo_project/divided_data5/train"

    parser = argparse.ArgumentParser(description="Generate geometric-augmented dataset and OBB labels")
    parser.add_argument('--src_images', type=str, default=default_src_images, help='source images folder')
    parser.add_argument('--src_labels', type=str, default=default_src_labels, help='source labels folder (YOLO AABB)')
    parser.add_argument('--out_dir', type=str, default=default_out_dir, help='output root folder')
    default_workers = 8
    parser.add_argument('--aug_per_image', type=int, default=2, help='how many augmented variants per image')
    parser.add_argument('--keep_original', action='store_true', help='also export original image with OBB labels')
    parser.add_argument('--workers', type=int, default=default_workers, help=f'parallel workers (default {default_workers})')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--max_rotate', type=float, default=25.0, help='max rotation degrees')
    parser.add_argument('--max_shear', type=float, default=0.12, help='max shear fraction')
    parser.add_argument('--perspective', type=float, default=0.03, help='perspective perturbation fraction')
    parser.add_argument('--scale_var', type=float, default=0.18, help='scale variation fraction')
    parser.add_argument('--min_box_area_px', type=float, default=16.0, help='min bbox area in pixels after transform (drop otherwise)')
    parser.add_argument('--debug', type=int, default=0, help='save debug visualizations for first N images (0 disable)')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    out_img_dir = os.path.join(args.out_dir, 'images')
    out_label_dir = os.path.join(args.out_dir, 'labels')
    ensure_dir(out_img_dir)
    ensure_dir(out_label_dir)

    img_patterns = []
    for ext in ('*.jpg','*.jpeg','*.png','*.bmp','*.tif','*.tiff'):
        img_patterns += glob.glob(os.path.join(args.src_images, ext))
    img_patterns = sorted(img_patterns)
    if len(img_patterns) == 0:
        print("No images found in", args.src_images)
        return

    tasks = []
    for idx, img_path in enumerate(img_patterns):
        base = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(args.src_labels, base + '.txt')
        tasks.append({
            'img_path': img_path,
            'label_path': label_path,
            'out_img_dir': out_img_dir,
            'out_label_dir': out_label_dir,
            'aug_per_image': args.aug_per_image,
            'keep_original': args.keep_original,
            'max_rotate': args.max_rotate,
            'max_shear': args.max_shear,
            'perspective': args.perspective,
            'scale_var': args.scale_var,
            'min_box_area_px': args.min_box_area_px,
            'seed': args.seed,
            'debug_idx': args.debug if idx < args.debug else -1
        })

    results = []
    if args.workers and args.workers > 0:
        workers = min(args.workers, cpu_count())
        print(f"Running with {workers} workers over {len(tasks)} images...")
        with Pool(workers) as p:
            for r in tqdm(p.imap_unordered(process_one, tasks), total=len(tasks)):
                results.append(r)
    else:
        print(f"Running single-process over {len(tasks)} images...")
        for t in tqdm(tasks):
            r = process_one(t)
            results.append(r)

    total_input = len(results)
    total_ok = sum(1 for r in results if r.get('ok'))
    total_failed = total_input - total_ok
    total_orig_boxes = sum(r.get('original_boxes',0) for r in results)
    total_produced_images = sum(r.get('produced_images',0) for r in results)
    total_dropped_boxes = sum(r.get('dropped_boxes',0) for r in results)

    print("Done.")
    print(f"images processed: {total_input}, ok: {total_ok}, failed: {total_failed}")
    print(f"original boxes: {total_orig_boxes}, produced augmented images: {total_produced_images}, dropped boxes: {total_dropped_boxes}")

    stats_csv = os.path.join(args.out_dir, 'stats.csv')
    with open(stats_csv, 'w', newline='') as csvf:
        writer = csv.writer(csvf)
        writer.writerow(['img','ok','original_boxes','produced_images','dropped_boxes'])
        for r in results:
            writer.writerow([r.get('img'), r.get('ok'), r.get('original_boxes',0), r.get('produced_images',0), r.get('dropped_boxes',0)])
    print("Saved stats to", stats_csv)
    print("Output images / labels in", args.out_dir)

if __name__ == '__main__':
    main()
