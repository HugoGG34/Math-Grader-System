import cv2
import numpy as np
from ultralytics import YOLO
from paddleocr import PaddleOCR
import os
from sympy import sympify, simplify
from sympy.core.numbers import Float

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
        核心判分引擎 (SymPy 版)
        """
        text = text.replace(" ", "")
        
        if "=" not in text:
            return False, None, "非算式"
        
        try:
            parts = text.split("=")
            lhs_str = parts[0]
            rhs_str = parts[-1]
            if not rhs_str: 
                return False, None, "未作答"
        except ValueError:
            return False, None, "格式错"

        lhs_expr_str = lhs_str.replace("×", "*").replace("x", "*").replace("X", "*").replace("÷", "/")
        rhs_expr_str = rhs_str.replace("×", "*").replace("x", "*").replace("X", "*").replace("÷", "/")

        # 简单的合法性检查
        valid_chars = set("0123456789.+-*/()")
        if not all(c in valid_chars for c in lhs_expr_str):
             pass 

        # 计算标准答案
        try:
            # rational=True 保证了内部计算的绝对精确（0.1变成1/10）
            correct_val = sympify(lhs_expr_str, rational=True)
            student_val = sympify(rhs_expr_str, rational=True)
        except Exception:
            return False, None, "无法计算"

        # 判分
        try:
            diff = simplify(correct_val - student_val)
            is_correct = (diff == 0)
            return is_correct, correct_val, None
        except Exception:
            return False, correct_val, "答案格式误"

    def run(self, image_path):
        frame = cv2.imread(image_path)
        if frame is None:
            print("图片读取失败")
            return
        
        display_img = frame.copy()
        results = self.yolo_model.predict(frame, conf=0.25, iou=0.5)[0]

        if results.obb is None:
            print("未检测到算式")
            return

        print(f"检测到 {len(results.obb)} 个目标，开始识别...")

        correct_count = 0
        total_count = 0

        for obb in results.obb:
            points = obb.xyxyxyxy.cpu().numpy()[0]
            crop_img = self.crop_and_rectify(frame, points, padding=0.15)

            # 超分辨率放大
            h, w = crop_img.shape[:2]
            if h < 64:
                scale = 2.0
                crop_img = cv2.resize(crop_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

            try:
                ocr_res = self.ocr_model.ocr(crop_img, det=False, rec=True, cls=False)
                
                if ocr_res and ocr_res[0]:
                    text, score = ocr_res[0][0]
                    
                    if score < 0.85:
                        continue
                    
                    is_correct, correct_ans, err_msg = self.judge_equation(text)

                    if err_msg in ["非算式", "格式错", "无法计算"]:
                        continue
                    
                    total_count += 1
                    
                    pts = points.astype(np.int32).reshape((-1, 1, 2))
                    
                    if is_correct:
                        correct_count += 1
                        color = (0, 255, 0)
                        label = f"{text}"
                        print(f"[正确] {text}")
                    else:
                        color = (0, 0, 255)
                        if correct_ans is not None:
                            # --- 核心修改：根据题目类型决定显示格式 ---
                            
                            # 1. 获取等号左边（题目部分）
                            lhs_text = text.split("=")[0]
                            
                            # 2. 判断逻辑：如果题目里有小数点 "."
                            if "." in lhs_text:
                                # 强制转为浮点数显示 (Decimal Mode)
                                # :g 格式化会自动去掉无用的尾零 (例如 1.50 -> 1.5)
                                ans_str = f"{float(correct_ans):g}"
                            else:
                                # 否则保持 SymPy 原样 (Fraction/Integer Mode)
                                # SymPy 会自动把 1/2 显示为 "1/2"
                                ans_str = str(correct_ans)
                                
                            label = f"{text} X Ans:{ans_str}"
                            print(f"[错误] {text} | 正确答案应为: {ans_str}")
                        else:
                            label = f"{text} ?" 
                            print(f"[异常] {text} | {err_msg}")

                    cv2.polylines(display_img, [pts], isClosed=True, color=color, thickness=2)
                    
                    text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    text_w, text_h = text_size
                    text_pos_x = pts[0][0][0]
                    text_pos_y = pts[0][0][1] - 10
                    
                    cv2.rectangle(display_img, (text_pos_x, text_pos_y - text_h - 5), 
                                  (text_pos_x + text_w, text_pos_y + 5), (255, 255, 255), -1)
                    
                    cv2.putText(display_img, label, (text_pos_x, text_pos_y), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            except Exception as e:
                print(f"处理出错: {e}")

        if total_count > 0:
            score_acc = int((correct_count / total_count) * 100)
            summary = f"Score: {score_acc} ({correct_count}/{total_count})"
        else:
            summary = "No Equations"
            
        cv2.putText(display_img, summary, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 0, 0), 3)

        save_path = "result_graded.jpg"
        cv2.imwrite(save_path, display_img)
        print(f"批改完成！得分: {correct_count}/{total_count}")
        print(f"结果已保存为 {save_path}")

if __name__ == "__main__":
    YOLO_PATH = "/workspace/my_yolo_project/runs/obb/train2/weights/best.pt" 
    OCR_DIR = "/workspace/PaddleOCR/inference/math_rec"
    DICT_PATH = "/workspace/PaddleOCR/ppocr/utils/dict/my_dict.txt" 
    TEST_IMG = "/workspace/PaddleOCR/dataset/images/121.jpg"

    system = MathGraderSystem(YOLO_PATH, OCR_DIR, DICT_PATH)
    system.run(TEST_IMG)