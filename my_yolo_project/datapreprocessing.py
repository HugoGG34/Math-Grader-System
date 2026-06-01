#!/usr/bin/env python3
# yolo_preprocess_and_sync_labels.py
# 依赖: opencv-python, numpy
# pip install opencv-python numpy

import os
import cv2
import glob
import numpy as np
from typing import Optional, Tuple, List

# ========== 配置区（按需修改） ==========
SRC_ROOT = "/workspace/divided_data/train"            # 源数据根目录，包含 images/ 和 labels/
SRC_IMAGES = os.path.join(SRC_ROOT, "images")
SRC_LABELS = os.path.join(SRC_ROOT, "labels")

OUT_ROOT = "divided_data2/train"
OUT_IMAGES = os.path.join(OUT_ROOT, "images")
OUT_LABELS = os.path.join(OUT_ROOT, "labels")

# 预处理参数（可按需修改）
DENIOSE_METHOD = None   # "gaussian" | "nonlocal" | "fastnl" | None
USE_GAMMA = 1.2               # None 表示不做 gamma
USE_CLAHE = False
BINARYZATION = False          # 是否做自适应二值化
BINARY_PARAMS = {"blockSize": 21, "C": 10, "method": "gaussian"}
AUTO_PERSPECTIVE = False       # 是否尝试自动检测四点并做透视校正
AUTO_DESKEW = True            # 是否做 deskew（旋转矫正）
MORPH_OP = None          # 'closing'|'opening'|None
MORPH_KERNEL = (3,3)

# 当 bbox 变换后归一化宽或高小于该阈值则丢弃（防止产生极小 bbox）
MIN_BOX_NORM = 0.005

# 支持的图片后缀
IMG_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")

# =========================================

os.makedirs(OUT_IMAGES, exist_ok=True)
os.makedirs(OUT_LABELS, exist_ok=True)

# ------------- 工具函数：yolo <-> bbox --------------
def yolo_to_bbox_abs(x_center, y_center, w, h, img_w, img_h):
    cx = x_center * img_w
    cy = y_center * img_h
    bw = w * img_w
    bh = h * img_h
    xmin = cx - bw/2.0
    ymin = cy - bh/2.0
    xmax = cx + bw/2.0
    ymax = cy + bh/2.0
    return xmin, ymin, xmax, ymax

def bbox_abs_to_yolo(xmin, ymin, xmax, ymax, img_w, img_h):
    bw = xmax - xmin
    bh = ymax - ymin
    cx = xmin + bw/2.0
    cy = ymin + bh/2.0
    return (cx / img_w, cy / img_h, bw / img_w, bh / img_h)

def bbox_to_corners(xmin, ymin, xmax, ymax):
    return np.array([
        [xmin, ymin],
        [xmax, ymin],
        [xmax, ymax],
        [xmin, ymax]
    ], dtype=np.float32)  # (4,2)

def corners_to_bbox(corners):
    xs = corners[:,0]
    ys = corners[:,1]
    xmin = xs.min()
    ymin = ys.min()
    xmax = xs.max()
    ymax = ys.max()
    return xmin, ymin, xmax, ymax

# 将 2x3 affine 转为 3x3（用于 perspectiveTransform）
def affine_to_3x3(M2x3: np.ndarray) -> np.ndarray:
    M3 = np.eye(3, dtype=np.float32)
    M3[0:2, :] = M2x3
    return M3

# 使用 cv2.perspectiveTransform 统一变换点集（points: Nx2)
def transform_points(points: np.ndarray, M3x3: np.ndarray) -> np.ndarray:
    pts = points.reshape(-1,1,2).astype(np.float32)
    dst = cv2.perspectiveTransform(pts, M3x3)
    return dst.reshape(-1,2)

# ========== 图像预处理函数（复用你要的功能） ==========
def denoise_gaussian(img: np.ndarray, ksize=(3,3)):
    return cv2.GaussianBlur(img, ksize, 0)

def denoise_nonlocal(img: np.ndarray, h=10.0, t=7, s=21):
    if img.ndim == 2 or img.shape[2] == 1:
        return cv2.fastNlMeansDenoising(img, None, h, t, s)
    else:
        return cv2.fastNlMeansDenoisingColored(img, None, h, h, t, s)

def adjust_gamma(img: np.ndarray, gamma=1.0):
    invGamma = 1.0 / float(gamma)
    table = np.clip(((np.arange(256) / 255.0) ** invGamma) * 255.0, 0, 255).astype('uint8')
    return cv2.LUT(img, table)

def clahe_bgr(img: np.ndarray, clipLimit=2.0, tileGridSize=(8,8)):
    if img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1):
        clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)
        return clahe.apply(img if img.ndim==2 else img[:,:,0])
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)
    l2 = clahe.apply(l)
    lab2 = cv2.merge((l2,a,b))
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

def adaptive_binarize(img: np.ndarray, blockSize=15, C=9, method='gaussian'):
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if blockSize % 2 == 0:
        blockSize += 1
    if method == 'gaussian':
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, blockSize, C)
    else:
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, blockSize, C)

def detect_largest_quad(img: np.ndarray, approx_eps=0.02) -> Optional[np.ndarray]:
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    edged = cv2.Canny(blur, 50, 150)
    contours, _ = cv2.findContours(edged, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, approx_eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4,2).astype(np.float32)
    return None

def four_point_transform(image: np.ndarray, pts: np.ndarray):
    # order points
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxW = max(int(widthA), int(widthB))
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxH = max(int(heightA), int(heightB))
    dst = np.array([[0,0],[maxW-1,0],[maxW-1,maxH-1],[0,maxH-1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxW, maxH), flags=cv2.INTER_CUBIC)
    return warped, M

def order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4,2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def deskew_image(img: np.ndarray, canny1=50, canny2=150):
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, canny1, canny2)
    coords = np.column_stack(np.where(edges > 0))
    if coords.shape[0] < 10:
        return img, None
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = 90 + angle
    (h, w) = img.shape[:2]
    M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)  # 2x3
    rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    M3 = affine_to_3x3(M.astype(np.float32))
    return rotated, M3

def morphological(img: np.ndarray, op='closing', kernel_size=(3,3), iterations=1):
    k = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
    if op == 'closing':
        return cv2.morphologyEx(img, cv2.MORPH_CLOSE, k, iterations=iterations)
    elif op == 'opening':
        return cv2.morphologyEx(img, cv2.MORPH_OPEN, k, iterations=iterations)
    elif op == 'erode':
        return cv2.erode(img, k, iterations=iterations)
    elif op == 'dilate':
        return cv2.dilate(img, k, iterations=iterations)
    else:
        raise ValueError("invalid morph op")

# ========== 主处理（带 label 同步） ==========
def process_single_image(img_path: str):
    fname = os.path.basename(img_path)
    name, _ = os.path.splitext(fname)
    label_path = os.path.join(SRC_LABELS, name + ".txt")
    out_img_path = os.path.join(OUT_IMAGES, fname)
    out_label_path = os.path.join(OUT_LABELS, name + ".txt")

    img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"[WARN] failed to read {img_path}")
        return

    orig_h, orig_w = img.shape[:2]
    # 读取原始 labels
    labels = []
    if os.path.exists(label_path):
        with open(label_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls = parts[0]
                    x_c, y_c, w, h = map(float, parts[1:5])
                    labels.append((cls, x_c, y_c, w, h))

    # ---------- 1) 去噪 ----------
    if DENIOSE_METHOD == "gaussian":
        img = denoise_gaussian(img)
    elif DENIOSE_METHOD in ("nonlocal", "fastnl"):
        img = denoise_nonlocal(img)

    # ---------- 2) Gamma / CLAHE ----------
    if USE_GAMMA is not None:
        img = adjust_gamma(img, USE_GAMMA)
    if USE_CLAHE:
        img = clahe_bgr(img)

    # ---------- 3) 自动透视（如果启用且检测到四角） ----------
    transform_M = np.eye(3, dtype=np.float32)  # 3x3 cumulative transform from original to current
    if AUTO_PERSPECTIVE:
        quad = detect_largest_quad(img)
        if quad is not None:
            img, M_pers = four_point_transform(img, quad)
            # M_pers maps original coords -> warped coords
            transform_M = M_pers @ transform_M  # post-multiply
            # update image size
            curr_h, curr_w = img.shape[:2]
        else:
            curr_h, curr_w = img.shape[:2]
    else:
        curr_h, curr_w = img.shape[:2]

    # ---------- 4) deskew（旋转） ----------
    if AUTO_DESKEW:
        img_rot, M3 = deskew_image(img)
        if M3 is not None:
            img = img_rot
            # accumulate transform: M3 maps previous coords -> rotated coords
            transform_M = M3 @ transform_M
            curr_h, curr_w = img.shape[:2]

    # ---------- 5) 二值化 ----------
    if BINARYZATION:
        params = BINARY_PARAMS
        img = adaptive_binarize(img, params.get("blockSize",15), params.get("C",9), params.get("method","gaussian"))

    # ---------- 6) 形态学 ----------
    if MORPH_OP is not None:
        img = morphological(img, op=MORPH_OP, kernel_size=MORPH_KERNEL)

    # ---------- 7) 根据累计 transform 更新 labels ----------
    new_labels: List[Tuple[str,float,float,float,float]] = []
    if labels:
        # 对每个 bbox：转为四角点 -> 用 transform_M 变换 -> 得到新的 bbox -> 规范化
        for cls, xc, yc, nw, nh in labels:
            xmin, ymin, xmax, ymax = yolo_to_bbox_abs(xc, yc, nw, nh, orig_w, orig_h)
            corners = bbox_to_corners(xmin, ymin, xmax, ymax)  # (4,2)
            # transform points
            try:
                corners_t = transform_points(corners, transform_M)
            except Exception as e:
                # 如果出错（极少），跳过该框
                print(f"[WARN] transform fail for {fname} bbox: {e}")
                continue
            # 计算新 bbox
            nxmin, nymin, nxmax, nymax = corners_to_bbox(corners_t)
            # clip 到图像
            nxmin = max(0.0, min(nxmin, curr_w-1))
            nymin = max(0.0, min(nymin, curr_h-1))
            nxmax = max(0.0, min(nxmax, curr_w-1))
            nymax = max(0.0, min(nymax, curr_h-1))
            if nxmax <= nxmin or nymax <= nymin:
                continue
            # 归一化
            ncx, ncy, nw_n, nh_n = bbox_abs_to_yolo(nxmin, nymin, nxmax, nymax, curr_w, curr_h)
            # 丢弃极小的 box
            if nw_n < MIN_BOX_NORM or nh_n < MIN_BOX_NORM:
                continue
            new_labels.append((cls, ncx, ncy, nw_n, nh_n))

    # ---------- 8) 保存图像与 label ----------
    # 为了兼容 Windows 路径和中文文件名，使用 imencode + tofile
    ext = os.path.splitext(fname)[1]
    is_success, encimg = cv2.imencode(ext, img)
    if is_success:
        encimg.tofile(out_img_path)
    else:
        cv2.imwrite(out_img_path, img)

    # 写 labels
    with open(out_label_path, "w") as f:
        for cls, xc, yc, w, h in new_labels:
            f.write(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

    print(f"[OK] processed {fname}, labels: {len(labels)} -> {len(new_labels)}")

# ========== 批处理 ==========
def main():
    img_files = []
    for ext in IMG_EXTS:
        img_files.extend(glob.glob(os.path.join(SRC_IMAGES, ext)))
    img_files = sorted(img_files)
    if not img_files:
        print("No images found in", SRC_IMAGES)
        return
    for p in img_files:
        process_single_image(p)

if __name__ == "__main__":
    main()
