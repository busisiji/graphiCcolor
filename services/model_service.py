# services/model_service.py

import logging
import os

from ultralytics import YOLO
dir = os.path.dirname(os.path.abspath(__file__))
logger = logging.getLogger(__name__)

class ModelManager:
    def __init__(self):
        self.shape_model = None
        self.is_loaded = False

    def load_shape_model(self, model_path=os.path.join(dir,'../best.onnx')):
        """
        加载形状检测模型（支持.pt和.onnx格式）
        """
        try:
            # 检查是否为ONNX模型
            if model_path.endswith('.onnx'):
                self.shape_model = YOLO(model_path, task='detect')
            else:
                self.shape_model = YOLO(model_path)
            self.is_loaded = True
            logger.info(f"形状检测模型加载成功: {model_path}")
            return True
        except Exception as e:
            logger.error(f"形状检测模型加载失败: {e}")
            self.is_loaded = False
            return False


    def detect_shapes(self, image_path, iou=0.24, conf=0.8):
        """
        使用加载的模型检测形状（支持.pt和.onnx格式）
        """
        if not self.is_loaded or self.shape_model is None:
            raise RuntimeError("模型未加载，请先调用load_shape_model()")

        # 检查是否为ONNX模型，如果是则使用兼容的参数格式
        if hasattr(self.shape_model, 'predict'):
            return self.shape_model.predict(image_path, iou=iou, conf=conf)
        else:
            return self.shape_model(image_path, iou=iou, conf=conf)


# 创建全局模型管理器实例
model_manager = ModelManager()

if __name__ == "__main__":
    # 测试模型加载和检测
    model_path = os.path.join(dir,'../best.onnx')
    model_manager.load_shape_model(model_path)
    result = model_manager.detect_shapes(os.path.join(dir,'../test.png'))
    print(result)