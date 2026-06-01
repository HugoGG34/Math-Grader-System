#!/usr/bin/env python3
"""
convert_to_obb.py

用途：
  将 val/test 的标签（单文件 YOLO AABB .txt 或单 CSV 注释），
  转换为 YOLO-OBB 四点格式：class x1 y1 x2 y2 x3 y3 x4 y4 (归一化)

用法示例：
  python convert_to_obb.py \
    --images /workspace/divided_data3/val/images \
    --labels /workspace/divided_data3/val/labels \
    --out_dir /workspace/divided_data3/val_obb

  python convert_to_obb.py --csv /workspace/divided_data3/train/labels.csv --images_root /workspace/divided_data3/ --out_dir /workspace/divided_data3/train_obb

说明：
  - 如果输入是 per-image .txt（YOLO AABB 格式），请使用 --images 和 --labels 参数。
  - 如果输入是单 CSV 文件（含 image_path,cls,x,y,w,h 或 image, x1,y1,x2,y2...），使用 --csv 与 --images_root。
  - 输出：out_dir/images (copy of images optional) not created; out_dir/labels contains OBB txt files.
"""
import os, sys, argparse, glob, csv
import numpy as np
import cv2
from tqdm import tqdm

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def read_image_size(img_path):
    im = cv2.imread(img_path)
    if im is None:
        return None
    h,w = im.shape[:2]
    return w,h

def aabb_to_4pts_norm(xc, yc, w, h, img_w, img_h):
    # xc,yc,w,h are normalized (0..1)
    cx = float(xc) * img_w
    cy = float(yc) * img_h
    bw = float(w) * img_w
    bh = float(h) * img_h
    xmin = cx - bw/2.0
    ymin = cy - bh/2.0
    xmax = cx + bw/2.0
    ymax = cy + bh/2.0
    # corners: TL, TR, BR, BL (clockwise)
    corners = np.array([[xmin,ymin],[xmax,ymin],[xmax,ymax],[xmin,ymax]], dtype=np.float32)
    # get minAreaRect then boxPoints for stable ordering (rotated rect)
    rect = cv2.minAreaRect(corners)
    box = cv2.boxPoints(rect)  # shape (4,2)
    # normalize
    xs = box[:,0] / img_w
    ys = box[:,1] / img_h
    # flatten in order (x1 y1 x2 y2 ...)
    out = []
    for x,y in zip(xs, ys):
        # clamp
        x = float(np.clip(x, 0.0, 1.0))
        y = float(np.clip(y, 0.0, 1.0))
        out.append(x); out.append(y)
    return out  # list of 8 floats

def convert_txt_folder(images_dir, labels_dir, out_dir):
    ensure_dir(out_dir)
    ensure_dir(os.path.join(out_dir, 'labels'))
    img_map = {}
    # build image basename -> path map
    for ext in ('*.jpg','*.jpeg','*.png','*.bmp','*.tif','*.tiff'):
        for p in glob.glob(os.path.join(images_dir, ext)):
            img_map[os.path.splitext(os.path.basename(p))[0]] = p
    lbl_files = glob.glob(os.path.join(labels_dir, '*.txt'))
    stats = {'total_files':len(lbl_files), 'converted_files':0, 'empty_files':0, 'missing_images':0}
    for p in tqdm(sorted(lbl_files), desc="Converting txt labels"):
        base = os.path.splitext(os.path.basename(p))[0]
        img_path = img_map.get(base, None)
        if img_path is None:
            stats['missing_images'] += 1
            # skip or warn
            continue
        img_size = read_image_size(img_path)
        if img_size is None:
            stats['missing_images'] += 1
            continue
        img_w, img_h = img_size
        out_lines = []
        with open(p, 'r') as f:
            lines = [ln.strip() for ln in f.readlines() if ln.strip()]
        if len(lines) == 0:
            stats['empty_files'] += 1
            # create empty label file in output (optional) - we'll create empty to be explicit
            open(os.path.join(out_dir, 'labels', base + '.txt'), 'w').close()
            continue
        for ln in lines:
            toks = ln.split()
            if len(toks) < 5:
                # skip bad line
                continue
            cls = toks[0]
            try:
                xc, yc, bw, bh = map(float, toks[1:5])
            except:
                continue
            pts = aabb_to_4pts_norm(xc, yc, bw, bh, img_w, img_h)
            if pts is None:
                continue
            line_out = cls + ' ' + ' '.join([f"{v:.6f}" for v in pts])
            out_lines.append(line_out)
        with open(os.path.join(out_dir, 'labels', base + '.txt'), 'w') as fo:
            for ol in out_lines:
                fo.write(ol + '\n')
        stats['converted_files'] += 1
    return stats

def convert_csv(csv_path, images_root, out_dir, csv_has_corners=False, csv_cols=None):
    """
    csv_has_corners: if True, CSV lines contain x1,y1,x2,y2,x3,y3,x4,y4 (normalized or pixel),
                     else CSV is assumed to contain cx,cy,w,h (normalized) for AABB.
    csv_cols: optionally provide column names mapping if header exists; otherwise infer common patterns.
    """
    ensure_dir(out_dir); ensure_dir(os.path.join(out_dir,'labels'))
    stats = {'rows':0, 'imgs':set(), 'written_files':0, 'errors':0}
    # read csv
    with open(csv_path, newline='') as cf:
        reader = csv.reader(cf)
        header = next(reader)
        # try to infer if header has 'image' or 'img' or 'path'
        header_lower = [h.lower() for h in header]
        # try to find indices
        def find_any(keys):
            for k in keys:
                if k in header_lower:
                    return header_lower.index(k)
            return -1
        img_idx = find_any(['image','img','image_path','path','filename'])
        cls_idx = find_any(['class','cls','label'])
        # heuristics for coordinates: if header contains x1,y1.. then interpret as corners
        has_x1 = 'x1' in header_lower
        if has_x1:
            # assume x1..x4,y1..y4 order or x1,y1,x2,y2...
            use_corners = True
        else:
            use_corners = False
        # we'll fallback to assuming columns after cls are cx,cy,w,h if not corners
        # process first row already read
        reader_rows = [header] + list(reader)  # include header as a row to inspect header logic, will be skipped if header used
    # Re-open to properly iterate skipping header
    with open(csv_path, newline='') as cf:
        reader = csv.reader(cf)
        first = next(reader)
        # determine if first row is header (non-numeric in some columns)
        non_numeric = False
        for v in first:
            try:
                float(v)
            except:
                non_numeric = True
                break
        # reset iterator
        cf.seek(0)
        if non_numeric:
            reader = csv.DictReader(cf)
            use_dict = True
        else:
            use_dict = False
            reader = csv.reader(cf)
            next(reader)  # advance past header if present
        # Now iterate rows
        for row in reader:
            stats['rows'] += 1
            try:
                if use_dict:
                    d = row
                    # infer keys
                    # image
                    key_img = None
                    for k in ['image','img','image_path','path','filename']:
                        if k in d:
                            key_img = k; break
                    if key_img is None:
                        # try first column
                        img_path = list(d.values())[0]
                    else:
                        img_path = d[key_img]
                    # class
                    key_cls = None
                    for k in ['class','cls','label']:
                        if k in d:
                            key_cls = k; break
                    cls = d[key_cls] if key_cls else list(d.values())[1]
                    # coords: choose either corners or aabb
                    if 'x1' in d:
                        pts = [float(d['x1']), float(d['y1']), float(d['x2']), float(d['y2']), float(d['x3']), float(d['y3']), float(d['x4']), float(d['y4'])]
                        is_corners = True
                    else:
                        xc = float(d.get('xc', d.get('x_center', d.get('cx', d.get('center_x')))))
                        yc = float(d.get('yc', d.get('y_center', d.get('cy', d.get('center_y')))))
                        bw = float(d.get('w', d.get('width')))
                        bh = float(d.get('h', d.get('height')))
                        is_corners = False
                else:
                    # row is list
                    # expected: [image, cls, xc, yc, w, h] or [image, cls, x1,y1,...]
                    if len(row) < 2:
                        continue
                    img_path = row[0]
                    cls = row[1]
                    rest = row[2:]
                    if len(rest) >= 8:
                        nums = list(map(float, rest[:8]))
                        pts = nums
                        is_corners = True
                    elif len(rest) >= 4:
                        xc, yc, bw, bh = map(float, rest[:4])
                        is_corners = False
                    else:
                        continue
                # normalize path
                if not os.path.isabs(img_path):
                    img_abs = os.path.join(images_root, img_path) if (images_root := images_root) else img_path
                else:
                    img_abs = img_path
                # ensure image exists
                if not os.path.exists(img_abs):
                    stats['errors'] += 1
                    continue
                w,h = read_image_size(img_abs)
                if is_corners:
                    # if csv gave pixel coords maybe >1; try to detect if normalized (0..1) or px ( >1 )
                    xs = pts[0::2]; ys = pts[1::2]
                    # detect normalization by max value
                    if max(xs) > 1.5 or max(ys) > 1.5:
                        # treat as px, normalize
                        xs_n = [x / w for x in xs]
                        ys_n = [y / h for y in ys]
                    else:
                        xs_n = xs; ys_n = ys
                    pairs = []
                    for x,y in zip(xs_n, ys_n):
                        pairs.append(f"{float(x):.6f}"); pairs.append(f"{float(y):.6f}")
                    out_line = cls + ' ' + ' '.join(pairs)
                else:
                    pts8 = aabb_to_4pts_norm(xc, yc, bw, bh, w, h)
                    out_line = cls + ' ' + ' '.join([f"{v:.6f}" for v in pts8])
                # write to label file with same basename as image
                base = os.path.splitext(os.path.basename(img_abs))[0]
                lbl_p = os.path.join(out_dir, 'labels', base + '.txt')
                with open(lbl_p, 'a') as lf:
                    lf.write(out_line + '\n')
                stats['imgs'].add(base)
            except Exception as e:
                stats['errors'] += 1
                continue
    stats['written_files'] = len(stats['imgs'])
    return stats

def validate_output_labels(lbl_dir):
    problems = []
    for p in glob.glob(os.path.join(lbl_dir, '*.txt')):
        with open(p) as f:
            lines = [ln.strip() for ln in f.readlines() if ln.strip()]
        if len(lines) == 0:
            problems.append(('empty', p))
            continue
        for ln in lines:
            toks = ln.split()
            if len(toks) != 9:
                problems.append(('bad_line', p, ln))
    return problems

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--images', help='images dir for txt -> obb (per-image txt format)', default=None)
    parser.add_argument('--labels', help='labels dir for txt -> obb (per-image txt format)', default=None)
    parser.add_argument('--csv', help='single CSV annotation file (alternative to per-image txt)', default=None)
    parser.add_argument('--images_root', help='images root for CSV mode (to resolve relative image paths)', default=None)
    parser.add_argument('--out_dir', help='output root for obb labels', required=True)
    args = parser.parse_args()

    ensure_dir(args.out_dir); ensure_dir(os.path.join(args.out_dir,'labels'))

    if args.csv:
        if not args.images_root:
            print("CSV mode requires --images_root to resolve image paths.")
            sys.exit(1)
        stats = convert_csv(args.csv, args.images_root, args.out_dir)
        print("CSV->OBB stats:", stats)
    else:
        if not args.images or not args.labels:
            print("Per-image txt mode requires --images and --labels")
            sys.exit(1)
        stats = convert_txt_folder(args.images, args.labels, args.out_dir)
        print("TXT->OBB stats:", stats)

    print("Validating output labels ...")
    problems = validate_output_labels(os.path.join(args.out_dir,'labels'))
    if problems:
        print("Found problems in converted labels (examples):")
        for p in problems[:20]:
            print(p)
    else:
        print("All converted labels appear to have 9 tokens/line (OBB).")
    print("Done. Output labels are in:", os.path.join(args.out_dir,'labels'))
