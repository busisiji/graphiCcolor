#!/usr/bin/env python3
import os
import sys
from ultralytics import YOLO

def convert_yolo_to_onnx(pt_model_path, onnx_model_path=None):
    """
    将YOLO PyTorch模型转换为ONNX格式

    Args:
        pt_model_path (str): PyTorch模型路径
        onnx_model_path (str): ONNX模型保存路径（可选）

    Returns:
        bool: 转换是否成功
    """
    try:
        print(f"正在加载PyTorch模型: {pt_model_path}")

        # 检查模型文件是否存在
        if not os.path.exists(pt_model_path):
            print(f"错误: 模型文件不存在: {pt_model_path}")
            return False

        # 加载模型
        model = YOLO(pt_model_path)
        print("✓ 模型加载成功")

        # 确定ONNX文件路径
        if onnx_model_path is None:
            onnx_model_path = pt_model_path.replace('.pt', '.onnx')

        print(f"正在转换为ONNX格式: {onnx_model_path}")

        # 导出为ONNX格式
        # 参数说明:
        # format='onnx' - 导出格式
        # imgsz=640 - 输入图像尺寸
        # half=False - 是否使用FP16（在某些设备上可能更快）
        model.export(
            format='onnx',
            imgsz=640,
            opset = 16,
            half=False,
            dynamic=False  # 是否使用动态输入尺寸
        )

        print("✓ ONNX模型转换完成")
        print(f"ONNX模型已保存到: {onnx_model_path}")

        # 显示模型信息
        if os.path.exists(onnx_model_path):
            file_size = os.path.getsize(onnx_model_path) / (1024 * 1024)  # MB
            print(f"ONNX模型大小: {file_size:.2f} MB")

        return True

    except Exception as e:
        print(f"✗ 转换失败: {str(e)}")
        return False

def main():
    print("=== YOLO to ONNX 转换工具 ===")

    # 默认模型路径
    project_dir = os.path.dirname(os.path.abspath(__file__))
    default_models = [
        os.path.join(project_dir, 'best.pt'),
        os.path.join(project_dir, 'yolov8n.pt'),
        os.path.join(project_dir, 'yolov8s.pt'),
    ]

    # 查找可用的模型
    available_models = [model for model in default_models if os.path.exists(model)]

    if not available_models:
        print("未找到PyTorch模型文件，请提供模型路径")
        pt_model_path = input("请输入PyTorch模型路径 (.pt文件): ").strip()
        if not pt_model_path or not os.path.exists(pt_model_path):
            print("无效的模型路径")
            return 1
    else:
        pt_model_path = available_models[0]
        print(f"找到模型文件: {pt_model_path}")

    # 执行转换
    success = convert_yolo_to_onnx(pt_model_path)

    if success:
        print("\n✓ 模型转换成功完成!")
        print("现在可以使用ONNX模型进行推理")
        return 0
    else:
        print("\n✗ 模型转换失败")
        return 1

if __name__ == "__main__":
    sys.exit(main())
