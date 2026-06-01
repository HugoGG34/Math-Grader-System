import cv2
import numpy as np
from ultralytics import YOLO
from paddleocr import PaddleOCR
import os
import re
from sympy import sympify, simplify

class MathGraderSystem:
    def __init__(self, yolo_path, ocr_model_dir, ocr_dict_path):
        # 1. 初始化 YOLO
        print("正在加载 YOLO 模型...")
        self.yolo_model = YOLO(yolo_path)

        # 2. 初始化 PaddleOCR
        print("正在加载 OCR 模型...")
        self.ocr_model = PaddleOCR(
            rec_model_dir=ocr_model_dir,
            rec_char_dict_path=ocr_dict_path,
            rec_image_shape="3, 48, 320",
            rec_algorithm="SVTR_LCNet",
            use_angle_cls=False,
            use_gpu=True,
            lang='ch',
            show_log=False
        )

    def crop_and_rectify(self, img, box_points, padding=0.15):
        """ 透视变换矫正 """
        box_points = np.array(box_points, dtype="float32")
        rect = cv2.minAreaRect(box_points)
        center, (w, h), angle = rect

        if w < h:
            w, h = h, w
            angle += 90

        w_pad = w * (1 + padding)
        h_pad = h * (1 + padding * 2)

        rect_ordered = np.zeros((4, 2), dtype="float32")
        s = box_points.sum(axis=1)
        rect_ordered[0] = box_points[np.argmin(s)]
        rect_ordered[2] = box_points[np.argmax(s)]
        diff = np.diff(box_points, axis=1)
        rect_ordered[1] = box_points[np.argmin(diff)]
        rect_ordered[3] = box_points[np.argmax(diff)]

        dst_pts = np.array([
            [0, 0],
            [w_pad - 1, 0],
            [w_pad - 1, h_pad - 1],
            [0, h_pad - 1]
        ], dtype="float32")

        M = cv2.getPerspectiveTransform(rect_ordered, dst_pts)
        warped = cv2.warpPerspective(img, M, (int(w_pad), int(h_pad)))
        return warped

    def judge_equation(self, text):
        """ 
        核心判分引擎 
        返回: (is_correct, correct_val, err_msg)
        只有 err_msg 为 None 时，才会被后续逻辑保留。
        """
        text = text.replace(" ", "")
        # 统一符号
        text = text.replace("×", "*").replace("x", "*").replace("X", "*").replace("÷", "/")
        
        # 1. 基础结构检查
        if "=" not in text:
            return False, None, "非算式(无等号)"
        
        try:
            parts = text.split("=")
            lhs_str = parts[0]
            rhs_str = parts[-1]
            if not rhs_str: return False, None, "未作答"
            if not lhs_str: return False, None, "格式错"
        except ValueError:
            return False, None, "格式错"

        # 2. 【正则过滤】必须是二元运算 (数字+符号+数字)
        # 过滤掉 -5=... 或 /2=... 等情况
        binary_op_pattern = r'[\d\)]\s*[\+\-\*\/]\s*[\d\(]'
        if not re.search(binary_op_pattern, lhs_str):
            return False, None, "非二元算式(过滤)"

        # 3. SymPy 计算
        try:
            correct_val = sympify(lhs_str, rational=True)
            student_val = sympify(rhs_str, rational=True)
        except Exception:
            return False, None, "无法解析"

        # 4. 判分
        try:
            diff = simplify(correct_val - student_val)
            is_correct = (diff == 0)
            return is_correct, correct_val, None  # 成功，err_msg 为 None
        except Exception:
            return False, correct_val, "格式误"

    def detect_and_grade(self, frame):
        """
        返回经过严格过滤的有效算式列表
        """
        results = self.yolo_model.predict(frame, conf=0.25, iou=0.5, verbose=False)[0]
        detected_items = []

        if results.obb is None:
            return detected_items

        for obb in results.obb:
            points = obb.xyxyxyxy.cpu().numpy()[0]
            crop_img = self.crop_and_rectify(frame, points, padding=0.15)

            # 图片太小进行放大
            h, w = crop_img.shape[:2]
            if h < 64:
                crop_img = cv2.resize(crop_img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

            try:
                ocr_res = self.ocr_model.ocr(crop_img, det=False, rec=True, cls=False)
                if ocr_res and ocr_res[0]:
                    text, score = ocr_res[0][0]
                    
                    if score < 0.60: continue
                    if len(text) < 3: continue

                    # 判分
                    is_correct, correct_ans, err_msg = self.judge_equation(text)

                    # 【过滤逻辑】
                    # 如果有 err_msg（比如非算式、无法计算），直接跳过，不加入列表
                    if err_msg is not None:
                        continue
                    
                    # 只有合法的算式才加入
                    detected_items.append({
                        "text": text,
                        "points": points,
                        "is_correct": is_correct,
                        "correct_ans": correct_ans
                    })
            except Exception:
                pass
        
        return detected_items