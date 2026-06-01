# evaluate2.py
import cv2
import json
import time
import numpy as np
import os
import argparse
from tqdm import tqdm
from main import MathGraderSystem
from sympy import sympify, simplify

# ================= 配置默认值 =================
DEFAULT_YOLO = "/workspace/my_yolo_project/runs/obb/train2/weights/best.pt"
DEFAULT_OCR = "/workspace/PaddleOCR/inference/math_rec"
DEFAULT_DICT = "/workspace/PaddleOCR/ppocr/utils/dict/my_dict.txt"
DEFAULT_LABEL = "/workspace/PaddleOCR/dataset/rec_train_label.txt"
# =============================================

def normalize_text(text):
    """尽量把 OCR/GT 文本规范化为更容易比较的形式"""
    if text is None:
        return ""
    text = str(text)
    # 半角/全角常见替换
    text = text.replace(" ", "")
    text = text.replace("×", "*").replace("x", "*").replace("X", "*")
    text = text.replace("÷", "/")
    # 去掉不可见字符
    text = text.strip()
    return text

def semantically_equal(a_str, b_str):
    """
    使用 SymPy 判断两个数学表达/等式是否语义相等。
    逻辑：
      1) 如果两者都包含 '='，按左右两边分别 sympify 后比较（左右两边都相等则通过）
      2) 否则尝试对整个字符串 sympify 后比较（表达式相等）
      3) 若 sympify 失败，退回到严格字符串相等比较
    """
    a = normalize_text(a_str)
    b = normalize_text(b_str)

    # Helper to try sympify safely
    def try_sym(expr):
        try:
            return sympify(expr, rational=True)
        except Exception:
            return None

    try:
        if "=" in a and "=" in b:
            a_l, a_r = a.split("=", 1)
            b_l, b_r = b.split("=", 1)
            a_l_sym = try_sym(a_l)
            a_r_sym = try_sym(a_r)
            b_l_sym = try_sym(b_l)
            b_r_sym = try_sym(b_r)
            if a_l_sym is not None and a_r_sym is not None and b_l_sym is not None and b_r_sym is not None:
                # 左右两边均语义相等
                return simplify(a_l_sym - b_l_sym) == 0 and simplify(a_r_sym - b_r_sym) == 0
            # 如果左右边不能都 sympify，则退到整体比较
        # 整体表达式比较
        a_sym = try_sym(a)
        b_sym = try_sym(b)
        if a_sym is not None and b_sym is not None:
            return simplify(a_sym - b_sym) == 0
    except Exception:
        pass

    # 最后回退到字符串比较
    return a == b

class Evaluator:
    def __init__(self, system, label_file, score_thresh=0.85):
        self.system = system
        self.label_file = label_file
        self.score_thresh = float(score_thresh)

    def resolve_image_path(self, original_path):
        """智能路径查找"""
        if os.path.exists(original_path):
            return original_path
        filename = os.path.basename(original_path)
        candidates = [
            os.path.join(os.path.dirname(self.label_file), filename),
            os.path.join("/workspace/PaddleOCR/dataset/images", filename),
            os.path.join("./dataset/images", filename),
            os.path.join("./images", filename)
        ]
        for p in candidates:
            if os.path.exists(p):
                return p
        return None

    def run(self):
        if not os.path.exists(self.label_file):
            print(f"❌ 错误: 找不到标签文件 {self.label_file}")
            return

        with open(self.label_file, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]

        stats = {
            "total_images": 0,
            "total_gt": 0,
            "total_det": 0,   # 注意：此处语义为 main.py 的 total_count（经过 OCR & judge 过滤后的检测数）
            "correct": 0,
            "time": 0.0
        }
        bad_cases = []

        print(f"🚀 开始评估，共 {len(lines)} 张图片...")
        print(f"阈值 score_thresh = {self.score_thresh}（与 main.py 的行为保持一致）")

        for line in tqdm(lines):
            try:
                parts = line.split("\t", 1)
                if len(parts) < 2:
                    continue
                raw_path, json_data = parts[0], parts[1]
                gt_data = json.loads(json_data)
                gt_list = [normalize_text(item.get('transcription', "")) for item in gt_data]
            except Exception:
                continue

            img_path = self.resolve_image_path(raw_path)
            if img_path is None:
                # 无法找到图像，跳过
                continue

            stats["total_images"] += 1
            stats["total_gt"] += len(gt_list)

            frame = cv2.imread(img_path)
            if frame is None:
                continue

            start_t = time.time()

            # YOLO 推理（与 main.py 一致）
            try:
                results = self.system.yolo_model.predict(frame, conf=0.25, iou=0.5, verbose=False)[0]
            except Exception as e:
                # 若推理报错，跳过这张图
                print(f"YOLO 推理失败: {e}")
                continue

            detected_texts = []

            if getattr(results, "obb", None) is not None:
                for obb in results.obb:
                    try:
                        points = obb.xyxyxyxy.cpu().numpy()[0]
                    except Exception:
                        # 兼容不同返回结构
                        try:
                            points = np.array(obb).reshape(-1, 2)
                        except Exception:
                            continue

                    # 裁剪 & 矫正
                    try:
                        crop_img = self.system.crop_and_rectify(frame, points, padding=0.15)
                    except Exception:
                        # 若裁剪失败则跳过该框
                        continue

                    # 与 main.py 保持一致：对小图做放大
                    h, w = crop_img.shape[:2]
                    if h < 64:
                        crop_img = cv2.resize(crop_img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

                    try:
                        ocr_res = self.system.ocr_model.ocr(crop_img, det=False, rec=True, cls=False)
                        if not (ocr_res and ocr_res[0]):
                            continue
                        text, score = ocr_res[0][0]

                        # 跟 main.py 一致：score < thresh 跳过
                        if score < self.score_thresh:
                            continue

                        # 使用 main.py 的判分函数（保持一致）
                        is_correct, correct_ans, err_msg = self.system.judge_equation(text)

                        # main.py 中会把 "非算式","格式错","无法计算" 等直接跳过，不计入 total_count
                        if err_msg in ["非算式", "格式错", "无法计算"]:
                            continue

                        # 到这里，main.py 会把此目标计入 total_count（即被“检测到”）
                        stats["total_det"] += 1

                        # 将识别文本记录下来（归一化）
                        detected_texts.append(normalize_text(text))

                    except Exception:
                        # 单框异常忽略，继续下一个框
                        continue

            stats["time"] += (time.time() - start_t)

            # 逐条语义匹配 GT 与检测结果（使用 semantically_equal）
            current_detected_copy = detected_texts.copy()
            for gt in gt_list:
                matched = False
                for i, det in enumerate(current_detected_copy):
                    if semantically_equal(det, gt):
                        stats["correct"] += 1
                        matched = True
                        # 避免一条检测匹配多个 GT，移除已匹配项
                        current_detected_copy.pop(i)
                        break
                if not matched:
                    bad_cases.append({
                        "img": os.path.basename(img_path),
                        "exp": gt,
                        "act": detected_texts
                    })

        # 打印并保存报告
        self.print_report(stats, bad_cases)

    def print_report(self, stats, bad_cases):
        recall = stats["correct"] / stats["total_gt"] if stats["total_gt"] > 0 else 0.0
        precision = stats["correct"] / stats["total_det"] if stats["total_det"] > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        fps = stats["total_images"] / stats["time"] if stats["time"] > 0 else 0.0

        print("\n" + "="*60)
        print("📊 最终模型评估报告")
        print("="*60)
        print(f"图片总数: {stats['total_images']}")
        print(f"GT 总数:   {stats['total_gt']}")
        print(f"检出总数:  {stats['total_det']}  (注意：语义为 main.py 的 total_count，即通过 OCR & judge 过滤后的检测数)")
        print("-" * 60)
        print(f"✅ Recall:    {recall*100:.2f}%")
        print(f"🎯 Precision: {precision*100:.2f}%")
        print(f"⚖️  F1-Score:  {f1:.4f}")
        print(f"⚡ FPS:        {fps:.2f}")
        print("="*60)

        out_file = "results_eval.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump({
                "metrics": {
                    "recall": recall,
                    "precision": precision,
                    "f1": f1,
                    "fps": fps,
                    "total_images": stats["total_images"],
                    "total_gt": stats["total_gt"],
                    "total_det": stats["total_det"],
                },
                "bad_cases": bad_cases[:100]
            }, f, ensure_ascii=False, indent=2)
        print(f"详细错误报告已保存至: {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--yolo", type=str, default=DEFAULT_YOLO)
    parser.add_argument("--ocr_dir", type=str, default=DEFAULT_OCR)
    parser.add_argument("--dict", type=str, default=DEFAULT_DICT)
    parser.add_argument("--label", type=str, default=DEFAULT_LABEL)
    parser.add_argument("--score_thresh", type=float, default=0.85,
                        help="OCR 置信度阈值（默认 0.85），与 main.py 保持一致")
    args = parser.parse_args()

    print("正在加载系统...")
    system = MathGraderSystem(args.yolo, args.ocr_dir, args.dict)

    evaluator = Evaluator(system, args.label, score_thresh=args.score_thresh)
    evaluator.run()
