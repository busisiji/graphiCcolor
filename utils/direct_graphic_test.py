import os.path
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import MobileNet_V2_Weights

dir = os.path.dirname(os.path.abspath(__file__))

class ImageClassifier:
    def __init__(self, model_weights='imagenet'):
        """
        初始化图像分类器
        """
        self.model = self._load_model(model_weights)
        self.labels = self._load_labels()
        self.transform = self._get_transforms()

    def _load_model(self, weights):
        """
        加载预训练模型
        """
        if weights == 'imagenet':
            # 使用新的 weights 参数替代 pretrained
            model = models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        else:
            # 如果是本地 PyTorch 模型文件
            model = models.mobilenet_v2(weights=None)  # 不加载预训练权重
            # 安全加载模型权重
            model.load_state_dict(torch.load(weights, weights_only=True))
        model.eval()
        return model

    def _load_labels(self):    def get_frame_with_ros_region(self):
        """
        获取带ROS区域标记的相机帧
        """
        color_image, depth_image = self.get_frames()

        if color_image is None:
            return None, None

        # 绘制ROS区域
        annotated_image, _ = self.detect_ros_region(color_image)

        return annotated_image, depth_image

        """
        加载ImageNet标签
        """
        try:
            with open(os.path.join(dir, '../models/predict_model/imagenet_labels.txt')) as f:
                labels = [line.strip() for line in f.readlines()]
            return labels
        except FileNotFoundError:
            print("Warning: imagenet_labels.txt not found. Labels will be indices.")
            return None

    def _get_transforms(self):
        """
        定义图像预处理流程
        """
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

    def preprocess_image(self, image):
        """
        预处理图像
        """
        if isinstance(image, str):
            # 如果输入是文件路径
            image = cv2.imread(image)
            if image is None:
                raise FileNotFoundError(f"Cannot load image from path: {image}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif isinstance(image, np.ndarray):
            if len(image.shape) == 3 and image.shape[2] == 3:
                # 如果输入是BGR格式的图像数组
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            raise ValueError("Input must be either a file path (str) or an image array (np.ndarray)")

        # 应用预处理转换
        image = self.transform(image)
        image = image.unsqueeze(0)  # 添加批次维度
        return image

    def predict(self, input_data):
        """
        对图像进行预测

        Args:
            input_data: 可以是图像路径(str)或图像数组(np.ndarray)

        Returns:
            预测的标签和置信度
        """
        try:
            processed_image = self.preprocess_image(input_data)
        except FileNotFoundError as e:
            print(f"Error: {e}")
            return None, 0.0
        except Exception as e:
            print(f"Error preprocessing image: {e}")
            return None, 0.0

        with torch.no_grad():
            outputs = self.model(processed_image)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            class_idx = torch.argmax(probabilities).item()
            confidence = probabilities[class_idx].item()

        if self.labels:
            label = self.labels[class_idx]
        else:
            label = f"Class_{class_idx}"

        return label, confidence

    def predict_from_camera(self, camera_index=0):
        """
        从摄像头实时预测

        Args:
            camera_index: 摄像头索引，默认为0

        Returns:
            实时预测结果
        """
        cap = cv2.VideoCapture(camera_index)

        if not cap.isOpened():
            raise ValueError("Cannot open camera")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # 显示当前帧
                cv2.imshow('Camera Feed', frame)

                # 按空格键进行预测
                key = cv2.waitKey(1) & 0xFF
                if key == ord(' '):  # 空格键
                    label, confidence = self.predict(frame)
                    if label is not None:
                        print(f'Predicted label: {label} (Confidence: {confidence:.2f})')
                    else:
                        print("Prediction failed")
                elif key == ord('q'):  # q键退出
                    break

        finally:
            cap.release()
            cv2.destroyAllWindows()

# 使用示例
if __name__ == "__main__":
    # 创建分类器实例，使用 ImageNet 预训练权重
    classifier = ImageClassifier(model_weights='imagenet')

    # 对图片文件进行预测（请确保文件存在）
    image_path = os.path.join(dir,'../test1.png')
    if os.path.exists(image_path):
        label, confidence = classifier.predict(image_path)
        if label is not None:
            print(f'Predicted label: {label} (Confidence: {confidence:.2f})')
        else:
            print("Prediction failed")
    else:
        print(f"Image file '{image_path}' not found. Skipping prediction.")
        print("You can:")
        print("1. Create a test.png file in the current directory")
        print("2. Modify the image_path variable to point to an existing image")
        print("3. Use the camera prediction instead by uncommenting the line below:")
        # classifier.predict_from_camera()

    # 从摄像头实时预测（取消注释以使用）
    # classifier.predict_from_camera()
