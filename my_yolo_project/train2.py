import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO
 
if __name__ == '__main__':
    model = YOLO('ultralytics/cfg/models/11/yolo11-obb.yaml')
    #model.load('yolov11.pt') 
    model.train(data='data_obb.yaml',
                cache=True,
                imgsz=640,
                epochs=40,
                batch=16,
                close_mosaic=10,
                device='0',
                optimizer='auto',
                amp= True,
                workers=8
                )
 
 