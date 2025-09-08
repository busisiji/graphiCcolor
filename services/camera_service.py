import asyncio
import json
import os.path
import time

import cv2
import numpy as np
import pyrealsense2 as rs
from typing import Dict, Any, List, Tuple, Optional

import_start_time = time.time()

from services.model_service import model_manager
print(f"model_manager 导入耗时: {time.time() - import_start_time:.2f} 秒")
from websocket_manager import manager
current_dir = os.path.dirname(os.path.abspath(__file__))

transform_matrix = None

import threading
import tkinter as tk
from PIL import Image, ImageTk



class CameraDisplay:
    def __init__(self, camera):
        self.camera = camera
        self.root = None
        self.panel = None
        self.display_thread = None
        self.is_displaying = False
        self.overlay_image = None  # 用于显示检测结果的图像
        self.show_overlay = False  # 是否显示覆盖图像的标志

    def start_display(self):
        """启动相机画面显示"""
        if self.is_displaying:
            return

        self.is_displaying = True
        self.display_thread = threading.Thread(target=self._display_loop, daemon=True)
        self.display_thread.start()

    def stop_display(self):
        """停止相机画面显示"""
        self.is_displaying = False
        if self.display_thread:
            self.display_thread.join()

    def update_overlay_image(self, image):
        """更新覆盖图像（检测结果）"""
        self.overlay_image = image.copy()
        self.show_overlay = True  # 设置显示覆盖图像标志

    def _display_loop(self):
        """显示循环"""
        self.root = tk.Tk()
        self.root.title("Camera Display")
        self.panel = tk.Label(self.root)
        self.panel.pack()

        self.root.protocol("WM_DELETE_WINDOW", self._on_closing)

        while self.is_displaying:
            try:
                # 获取带ROS区域标记的图像
                color_image, _ = self.camera.get_frame_with_ros_region()

                if color_image is not None:
                    # 如果有覆盖图像且需要显示，则显示覆盖图像，否则显示原始图像
                    if self.show_overlay and self.overlay_image is not None:
                        display_image = self.overlay_image
                    else:
                        display_image = color_image

                    # 转换图像格式以在tkinter中显示
                    image = cv2.cvtColor(display_image, cv2.COLOR_BGR2RGB)
                    image = Image.fromarray(image)
                    image = ImageTk.PhotoImage(image)

                    self.panel.configure(image=image)
                    self.panel.image = image  # 保持引用

                self.root.update()
            except Exception as e:
                print(f"显示图像时出错: {e}")
                break

        if self.root:
            self.root.destroy()

    def _on_closing(self):
        """窗口关闭时的处理"""
        self.is_displaying = False

def load_coord_transform():
    """
    加载坐标转换数据
    """
    try:
        global transform_matrix
        with open(os.path.join(current_dir, '../coord.json'), 'r') as f:
            coord_data = json.load(f)

        # 提取像素点和世界点
        pixel_points = [(p['x'], p['y']) for p in coord_data['pixel_points']]
        world_points = [(p['x'], p['y']) for p in coord_data['world_points']]

        # 转换为numpy数组
        pixel_points = np.array(pixel_points, dtype=np.float32)
        world_points = np.array(world_points, dtype=np.float32)

        # 计算透视变换矩阵
        transform_matrix = cv2.getPerspectiveTransform(pixel_points, world_points)

        print("坐标转换数据加载成功")
    except Exception as e:
        print(f"加载坐标转换数据失败: {e}")
        # 使用默认值
        pixel_points = np.array([[0, 0], [640, 0], [640, 480], [0, 480]], dtype=np.float32)
        world_points = np.array([[-30, -20], [30, -20], [30, 20], [-30, 20]], dtype=np.float32)
        transform_matrix = cv2.getPerspectiveTransform(world_points, pixel_points)
# # 加载坐标转换数据
load_coord_transform()

def pixel_to_world(x, y):
    """
    使用透视变换将像素坐标转换为世界坐标
    """
    try:
        global transform_matrix

        # 创建点数组
        point = np.array([[[x, y]]], dtype=np.float32)

        # 应用透视变换
        world_point = cv2.perspectiveTransform(point, transform_matrix)

        # 返回世界坐标 (x, y) 和固定z值0
        world_x, world_y = world_point[0][0]
        world_z = 0.0  # 不使用深度值，固定为0

        return float(world_x), float(world_y), world_z
    except Exception as e:
        print(f"坐标转换错误: {e}")
        return 0.0, 0.0, 0.0


class RealSenseCamera():
    def __init__(self):
        self.pipeline = None
        self.config = None
        self.is_running = False
        self.depth_scale = 0
        self.camera_matrix = None
        self.last_frame_time = 0
        self.frame_cache_duration = 0.1  # 100ms缓存
        self.last_color_frame = None
        self.last_depth_frame = None
        # # # 加载坐标转换数据
        # load_coord_transform()

    def initialize_camera(self):
        """
        初始化相机配置但不启动
        """
        try:
            self.pipeline = rs.pipeline()
            self.config = rs.config()

            # 配置相机流
            self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

            return True
        except Exception as e:
            print(f"Error initializing camera: {e}")
            return False



    def start_camera(self):
        """
        启动相机
        """
        if self.is_running:
            return True

        try:
            # 启动相机
            profile = self.pipeline.start(self.config)

            # 获取深度传感器的深度标尺
            depth_sensor = profile.get_device().first_depth_sensor()
            self.depth_scale = depth_sensor.get_depth_scale()

            # 获取相机内参
            color_profile = profile.get_stream(rs.stream.color)
            intr = color_profile.as_video_stream_profile().get_intrinsics()
            self.camera_matrix = np.array([[intr.fx, 0, intr.ppx],
                                           [0, intr.fy, intr.ppy],
                                           [0, 0, 1]])

            self.is_running = True
            return True
        except Exception as e:
            raise e

    def stop_camera(self):
        """
        停止相机
        """
        if self.pipeline and self.is_running:
            self.pipeline.stop()
            self.is_running = False

    def get_frame_with_ros_region(self):
        """
        获取带ROS区域标记的相机帧
        """
        color_image, depth_image = self.get_frames()

        if color_image is None:
            return None, None

        # 绘制ROS区域
        annotated_image, _ = self.detect_ros_region(color_image)

        return annotated_image, depth_image


    def detect_ros_region(self, color_image):
        """
        使用预定义的ros_points检测ROS区域并绘制

        Args:
            color_image: 输入的彩色图像

        Returns:
            annotated_image: 绘制了检测结果的图像
            max_rectangle: 检测到的矩形坐标 (x, y, w, h)
        """
        # 复制原始图像用于绘制
        annotated_image = color_image.copy()

        # 从coord.json加载ros_points
        try:
            with open(os.path.join(current_dir,'../coord.json'), 'r') as f:
                coord_data = json.load(f)

            # 提取ROS点
            ros_points = [(int(p['x']), int(p['y'])) for p in coord_data['ros_points']]

            if len(ros_points) >= 4:
                # 计算边界框
                x_coords = [p[0] for p in ros_points]
                y_coords = [p[1] for p in ros_points]

                x_min, x_max = min(x_coords), max(x_coords)
                y_min, y_max = min(y_coords), max(y_coords)

                # 定义矩形区域
                x, y, w, h = x_min, y_min, x_max - x_min, y_max - y_min
                max_rectangle = (x, y, w, h)

                # 绘制矩形边界
                cv2.rectangle(annotated_image, (x, y), (x + w, y + h), (0, 255, 0), 2)

                # 添加标签
                cv2.putText(annotated_image, 'ROS Region', (x, y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # 在四个角点绘制点
                for point in ros_points:
                    cv2.circle(annotated_image, point, 5, (0, 0, 255), -1)

                # 显示矩形信息
                info_text = f'Size: {w}x{h}'
                cv2.putText(annotated_image, info_text, (x, y + h + 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            else:
                max_rectangle = None

        except Exception as e:
            print(f"加载ROS点数据失败: {e}")
            max_rectangle = None

        return annotated_image, max_rectangle

    def get_all_contours(self):
        """
        获取所有检测到的轮廓信息用于调试显示

        Returns:
            List[Dict]: 包含所有轮廓信息的列表
        """
        try:
            # 获取当前帧
            color_image, depth_image = self.get_frames()
            if color_image is None:
                return []

            # 转换为HSV颜色空间
            hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)

            # 定义颜色范围
            color_ranges = {
                'red': ([0, 50, 50], [10, 255, 255]),
                'red2': ([170, 50, 50], [180, 255, 255]),  # 红色在HSV中跨越0度
                'orange': ([10, 50, 50], [25, 255, 255]),
                'yellow': ([25, 50, 50], [35, 255, 255]),
                'green': ([35, 50, 50], [85, 255, 255]),
                'blue': ([85, 50, 50], [130, 255, 255]),
                'purple': ([130, 50, 50], [170, 255, 255])
            }

            all_contours = []

            # 对每种颜色进行处理
            for color_name, (lower, upper) in color_ranges.items():
                # 创建颜色掩码
                lower = np.array(lower)
                upper = np.array(upper)
                mask = cv2.inRange(hsv, lower, upper)

                # 形态学操作去噪
                kernel = np.ones((5, 5), np.uint8)
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

                # 查找轮廓
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                # 处理每个轮廓
                for contour in contours:
                    area = cv2.contourArea(contour)
                    if area > 500:  # 过滤小轮廓
                        # 获取轮廓的近似形状
                        epsilon = 0.02 * cv2.arcLength(contour, True)
                        approx = cv2.approxPolyDP(contour, epsilon, True)

                        # 判断形状类型
                        shape_type = "unknown"
                        if len(approx) == 3:
                            shape_type = "triangle"
                        elif len(approx) == 4:
                            # 判断是正方形还是矩形
                            x, y, w, h = cv2.boundingRect(approx)
                            aspect_ratio = float(w) / h
                            if 0.95 <= aspect_ratio <= 1.05:
                                shape_type = "square"
                            else:
                                shape_type = "rectangle"
                        elif len(approx) == 5:
                            shape_type = "pentagon"
                        elif len(approx) == 6:
                            shape_type = "hexagon"
                        elif len(approx) > 6:
                            # 计算轮廓面积和最小包围圆的面积比
                            area = cv2.contourArea(contour)
                            (x, y), radius = cv2.minEnclosingCircle(contour)
                            circle_area = 3.14159 * radius * radius
                            if area / circle_area > 0.7:
                                shape_type = "circle"

                        # 将轮廓点转换为列表格式
                        points_list = []
                        for point in approx:
                            points_list.append([int(point[0][0]), int(point[0][1])])

                        # 添加到结果列表
                        all_contours.append({
                            "points": points_list,
                            "color": color_name,
                            "shape_type": shape_type,
                            "area": int(area)
                        })

            return all_contours
        except Exception as e:
            print(f"获取轮廓信息失败: {e}")
            return []


    def get_frames_with_ros_detection(self):
        """
        获取相机帧并检测ROS区域

        Returns:
            annotated_image: 绘制了检测结果的图像
            depth_image: 深度图像
            max_rectangle: 检测到的最大矩形坐标 (x, y, w, h)
        """
        # 获取原始帧
        color_image, depth_image = self.get_frames()

        if color_image is None or depth_image is None:
            return None, None, None

        # 检测ROS区域并绘制
        annotated_image, max_rectangle = self.detect_ros_region(color_image)

        return annotated_image, depth_image, max_rectangle

    def get_frames(self):
        """
        获取相机帧，增加缓存机制避免频繁获取
        """
        current_time = time.time()
        # 如果有缓存且未过期，使用缓存帧
        if (self.last_color_frame is not None and
                self.last_depth_frame is not None and
                (current_time - self.last_frame_time) < self.frame_cache_duration):
            return self.last_color_frame, self.last_depth_frame

        if not self.is_running:
            # 尝试启动相机
            if not self.start_camera():
                return None, None

        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=2000)
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()

            if not color_frame or not depth_frame:
                return None, None

            # 转换为numpy数组
            color_image = np.asanyarray(color_frame.get_data())
            depth_image = np.asanyarray(depth_frame.get_data())

            # 更新缓存
            self.last_color_frame = color_image
            self.last_depth_frame = depth_image
            self.last_frame_time = current_time

            return color_image, depth_image
        except Exception as e:
            print(f"Error 获取相机帧错误: {e}")
            # 尝试启动相机
            if not self.start_camera():
                return None, None
            return None, None


    def detect_objects_by_properties(self, target_shape: Optional[str] = None, target_color: Optional[str] = None):
        """
        检测符合指定形状和颜色的对象，并返回其像素坐标和世界坐标

        Args:
            target_shape: 目标形状（可选）
            target_color: 目标颜色（可选）

        Returns:
            List[Dict]: 包含检测到的对象信息列表
        """
        start_time = time.time()
        print(f"开始处理请求: shape={target_shape}, color={target_color}")

        # 获取帧时间
        frame_start = time.time()
        color_image, depth_image = self.get_frames()
        print(f"获取帧耗时: {time.time() - frame_start:.3f}秒")

        # 如果无法获取帧，快速返回错误
        if color_image is None or depth_image is None:
            elapsed_time = time.time() - start_time
            print(f"总处理耗时: {elapsed_time:.3f}秒")
            return []

        # 图像处理时间
        process_start = time.time()

        # 导入必要的函数
        from services.detect_service import preprocess_image, detect_shape, detect_color

        processed_image = preprocess_image(color_image)
        contours, _ = cv2.findContours(processed_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        print(f"图像处理耗时: {time.time() - process_start:.3f}秒")

        if not contours:
            print(f"总处理耗时: {time.time() - start_time:.3f}秒")
            return []

        # 获取ROS区域
        _, ros_rectangle = self.detect_ros_region(color_image)

        # 存储匹配的物体信息
        matched_objects = []

        # 遍历所有轮廓寻找匹配的物体
        for contour in contours:
            # 只处理较大的轮廓
            if cv2.contourArea(contour) < 300:  # 适当降低阈值
                continue

            # 计算轮廓的中心点
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                center = (cx, cy)
            else:
                continue

            # 检查是否在ROS区域内（如果ROS区域存在）
            if ros_rectangle is not None:
                x, y, w, h = ros_rectangle
                # 检查中心点是否在ROS区域内
                if not (x <= cx <= x + w and y <= cy <= y + h):
                    # 如果不在ROS区域内，跳过这个对象
                    continue

            # 检测形状和颜色
            detected_shape = detect_shape(contour)
            shape_match = target_shape is None or detected_shape == target_shape.lower()
            if not shape_match and target_shape is not None:
                continue

            detected_color = detect_color(color_image, contour)

            # 检查是否匹配请求的参数
            color_match = target_color is None or detected_color == target_color.lower()
            if not color_match and target_color is not None:
                continue

            # 获取世界坐标
            world_x, world_y, world_z = pixel_to_world(center[0], center[1])

            matched_objects.append({
                "shape": detected_shape,
                "color": detected_color,
                "x": int(center[0]),
                "y": int(center[1]),
                "world_x": world_x,
                "world_y": world_y,
                "world_z": world_z,
                "pixel_x" : cx,
                "pixel_y" : cy
            })

        print(f"总处理耗时: {time.time() - start_time:.3f}秒")
        return matched_objects



    async def detect_objects_by_yolo(self, target_shape: Optional[str] = None, target_color: Optional[str] = None):
        """
        使用YOLO模型检测符合指定形状和颜色的对象，并返回其像素坐标和世界坐标
        """
        start_time = time.time()
        print(f"开始处理请求: shape={target_shape}, color={target_color}")

        # 获取帧
        color_image, depth_image = self.get_frames()

        # 如果无法获取帧，返回空列表
        if color_image is None:
            elapsed_time = time.time() - start_time
            print(f"获取帧失败，总处理耗时: {elapsed_time:.3f}秒")
            return []

        # 使用模型进行形状检测
        try:
            model_results = model_manager.shape_model(color_image, iou=0.24, conf=0.8, verbose=False)
            print(f"模型检测耗时: {time.time() - start_time:.3f}秒")
        except Exception as e:
            print(f"模型检测失败: {e}")
            return []

        # 获取ROS区域
        _, ros_rectangle = self.detect_ros_region(color_image)

        # 存储匹配的物体信息
        matched_objects = []

        # 定义形状类别映射
        shape_classes = {
            1: "circle",
            3: "rectangle",
            0: "triangle",
            2: "pentagon"
        }

        # 定义形状与颜色的对应关系
        shape_to_color = {
            "circle": "blue",
            "rectangle": "green",
            "triangle": "red",
            "pentagon": "yellow"
        }

        # 创建用于显示的图像副本
        display_image = color_image.copy()

        # 处理模型检测结果
        for result in model_results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # 获取边界框坐标
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    confidence = float(box.conf[0].cpu().numpy())
                    class_id = int(box.cls[0].cpu().numpy())

                    # 计算中心点
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    center = (cx, cy)

                    # 获取检测到的形状
                    detected_shape = shape_classes.get(class_id, "unknown")

                    # 根据形状推断颜色
                    detected_color = shape_to_color.get(detected_shape, "unknown")

                    # 检查是否匹配目标形状
                    shape_match = target_shape is None or detected_shape == target_shape.lower()
                    if not shape_match and target_shape is not None:
                        continue

                    # 检查是否匹配目标颜色
                    color_match = target_color is None or detected_color == target_color.lower()
                    if not color_match and target_color is not None:
                        continue

                    # 检查是否在ROS区域内（如果ROS区域存在）
                    if ros_rectangle is not None:
                        rx, ry, rw, rh = ros_rectangle
                        # 检查中心点是否在ROS区域内
                        if not (rx <= cx <= rx + rw and ry <= cy <= ry + rh):
                            # 如果不在ROS区域内，跳过这个对象
                            continue

                    # 获取世界坐标
                    world_x, world_y, world_z = pixel_to_world(center[0], center[1])

                    # 在图像上绘制中心点十字
                    cv2.drawMarker(display_image, (cx, cy), (0, 255, 0),
                                  markerType=cv2.MARKER_CROSS,
                                  markerSize=10,
                                  thickness=1)

                    matched_objects.append({
                        "shape": detected_shape,
                        "color": detected_color,
                        "world_x": world_x,
                        "world_y": world_y,
                        "world_z": world_z,
                        "pixel_x" : cx,
                        "pixel_y" : cy,
                        "confidence": confidence
                    })

        print(f"总处理耗时: {time.time() - start_time:.3f}秒")

        # 更新显示图像
        if matched_objects:
            # 将绘制了标记的图像发送到UI显示
            camera_display.update_overlay_image(display_image)

            if 'world_x' in matched_objects[0] and 'world_y' in matched_objects[0]:
                print("发送位置信息", matched_objects[0])
                await manager.send_message("detect",
                                           {
                                               "x":matched_objects[0]["world_x"],
                                               "y":matched_objects[0]["world_y"],
                                           })
            else:
                await manager.send_message("detect",
                                           {
                                               "x":None,
                                               "y":None,
                                           })
        else:
            # 没有检测到物体时，清除覆盖图像显示
            camera_display.show_overlay = False

        return matched_objects

# 全局变量
connected_websockets = set()

# 初始化相机对象但不启动
camera = RealSenseCamera()
camera.initialize_camera()
camera_display = CameraDisplay(camera)