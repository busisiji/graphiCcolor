import tkinter as tk
from datetime import datetime
from tkinter import ttk
import cv2
import numpy as np
import json
import base64
from PIL import Image, ImageTk
from threading import Thread
import asyncio
import websockets
import threading
import time
import colorsys
from tkinter import colorchooser

from services.camera_service import pixel_to_world


class CameraTestApp:
    def __init__(self, root):
        self.root = root
        self.root.title("相机API测试窗口")
        self.root.geometry("800x750")

        # WebSocket配置
        self.ws_url = "ws://localhost:8000/camera/ws"
        self.websocket = None
        self.loop = asyncio.new_event_loop()

        # 状态变量
        self.current_image = None
        self.detection_result = None
        self.is_connected = False
        self.debug_mode = False  # 调试模式标志
        self.selected_color = None

        # 预定义的形状和颜色选项
        self.shapes = ["", "圆形", "矩形", "三角形", "五边形"]
        self.shape_values = ["", "circle", "rectangle", "triangle", "pentagon"]
        self.colors = ["", "红色", "橙色", "黄色", "绿色", "蓝色", "紫色", "白色", "黑色"]
        self.color_values = ["", "red", "orange", "yellow", "green", "blue", "purple", "white", "black"]

        # 创建UI
        self.create_widgets()

        # 启动WebSocket连接线程
        self.ws_thread = threading.Thread(target=self.start_websocket_loop, daemon=True)
        self.ws_thread.start()

        import requests
        self.http_session = requests.Session()
        # 配置适配器以优化连接
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=5,
            pool_maxsize=5,
            max_retries=1
        )
        self.http_session.mount('http://', adapter)
        # 绑定鼠标移动事件
        self.canvas.bind("<Motion>", self.on_mouse_move)
        # 绑定鼠标点击事件
        self.canvas.bind("<Button-1>", self.on_canvas_click)

    def create_widgets(self):
        # 主框架
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # 视频显示区域
        self.canvas = tk.Canvas(main_frame, bg="black", width=640, height=480)
        self.canvas.pack(pady=10)

        # 控制按钮框架
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(pady=10)

        # 添加保存图片按钮
        self.save_btn = ttk.Button(button_frame, text="保存图片", command=self.save_image)
        self.save_btn.pack(side=tk.LEFT, padx=5)

        # 新的输入控件
        input_frame = ttk.Frame(main_frame)
        input_frame.pack(pady=5)

        ttk.Label(input_frame, text="形状:").pack(side=tk.LEFT)
        self.shape_var = tk.StringVar()
        self.shape_combo = ttk.Combobox(input_frame, textvariable=self.shape_var, values=self.shapes, width=10, state="readonly")
        self.shape_combo.pack(side=tk.LEFT, padx=5)
        self.shape_combo.set("")  # 默认为空，表示不筛选

        ttk.Label(input_frame, text="颜色:").pack(side=tk.LEFT)
        self.color_var = tk.StringVar()
        self.color_combo = ttk.Combobox(input_frame, textvariable=self.color_var, values=self.colors, width=10, state="readonly")
        self.color_combo.pack(side=tk.LEFT, padx=5)
        self.color_combo.set("")  # 默认为空，表示不筛选

        self.find_btn = ttk.Button(input_frame, text="查找物体", command=self.find_object)
        self.find_btn.pack(side=tk.LEFT, padx=5)

        # 调试模式按钮
        self.debug_btn = ttk.Button(input_frame, text="调试模式", command=self.toggle_debug_mode)
        self.debug_btn.pack(side=tk.LEFT, padx=5)

        # 连接状态按钮
        self.connect_btn = ttk.Button(button_frame, text="未连接相机")
        self.connect_btn.pack(side=tk.RIGHT, padx=5)

        # 坐标显示框架
        coord_frame = ttk.Frame(main_frame)
        coord_frame.pack(pady=5)

        # 像素坐标显示
        self.pixel_coord_label = ttk.Label(coord_frame, text="像素坐标: (0, 0)")
        self.pixel_coord_label.pack(side=tk.LEFT, padx=10)

        # 世界坐标显示
        self.world_coord_label = ttk.Label(coord_frame, text="世界坐标: (0.000, 0.000, 0.000)")
        self.world_coord_label.pack(side=tk.LEFT, padx=10)

        # 颜色提取框架
        color_frame = ttk.Frame(main_frame)
        color_frame.pack(pady=5)

        ttk.Label(color_frame, text="选中颜色:").pack(side=tk.LEFT)
        self.color_display_canvas = tk.Canvas(color_frame, width=30, height=30, bg="white")
        self.color_display_canvas.pack(side=tk.LEFT, padx=5)

        self.color_info_label = ttk.Label(color_frame, text="RGB: (0,0,0) HEX: #000000")
        self.color_info_label.pack(side=tk.LEFT, padx=5)

        self.extract_color_btn = ttk.Button(color_frame, text="选择颜色", command=self.extract_color)
        self.extract_color_btn.pack(side=tk.LEFT, padx=5)

        # 检测结果显示
        self.result_label = ttk.Label(main_frame, text="检测结果: 无")
        self.result_label.pack(pady=5)

        # 连接状态显示
        self.status_label = ttk.Label(main_frame, text="状态: 未连接")
        self.status_label.pack(pady=5)

    def start_websocket_loop(self):
        """启动WebSocket事件循环"""
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self.websocket_handler())

    # 在websocket_handler方法中，替换获取图像的逻辑
    async def websocket_handler(self):
        """处理WebSocket连接"""
        import aiohttp
        self.session = aiohttp.ClientSession()
        while True:
            try:
                async with websockets.connect(self.ws_url) as websocket:
                    self.websocket = websocket
                    self.is_connected = True
                    self.root.after(0, self.update_status, "状态: 已连接")

                    async for message in websocket:
                        data = json.loads(message)
                        if "image" in data:
                            # 解码图像
                            img_data = base64.b64decode(data["image"])
                            np_arr = np.frombuffer(img_data, np.uint8)
                            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

                            # 转换为RGB格式
                            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                            self.current_image = img.copy()

                            # 在图像上绘制检测结果
                            self.draw_detection_result(img)

                            # 转换为tkinter可用的图像格式
                            img_pil = Image.fromarray(img)
                            img_tk = ImageTk.PhotoImage(img_pil)

                            # 在主线程中更新UI
                            self.root.after(0, self.update_canvas, img_tk)

            except websockets.exceptions.ConnectionClosed:
                self.is_connected = False
                self.root.after(0, self.update_status, "状态: 连接已关闭，正在重试...")
                await asyncio.sleep(2)

            except Exception as e:
                self.is_connected = False
                self.root.after(0, self.update_status, f"状态: 连接错误 {str(e)}")
                await asyncio.sleep(2)

    def update_status(self, text):
        """更新状态标签"""
        self.status_label.config(text=text)
        if "已连接" in text:
            self.connect_btn.config(text="已连接相机")
        else:
            self.connect_btn.config(text="未连接相机")

    def update_canvas(self, img_tk):
        """更新画布显示"""
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=img_tk)
        self.canvas.image = img_tk  # 保持引用防止被垃圾回收


    # 在gui.py中找到draw_detection_result方法并替换为以下代码：

    def draw_detection_result(self, img):
        """在图像上绘制检测结果"""
        if self.detection_result and "objects" in self.detection_result:
            # 绘制所有匹配的物体
            for obj in self.detection_result["objects"]:
                x = int(obj.get("pixel_x", 0))
                y = int(obj.get("pixel_y", 0))
                world_x = obj.get("world_x", 0)
                world_y = obj.get("world_y", 0)
                world_z = obj.get("world_z", 0)

                # 绘制中心点（红色）
                cv2.circle(img, (x, y), 3, (0, 0, 255), -1)

                # 绘制十字线
                cv2.line(img, (x-10, y), (x+10, y), (0, 0, 255), 1)
                cv2.line(img, (x, y-10), (x, y+10), (0, 0, 255), 1)

                # 绘制物体信息背景框
                # shape_text = self.get_chinese_shape(obj.get('shape', ''))
                # color_text = self.get_chinese_color(obj.get('color', ''))
                # info_text = f"{shape_text} {color_text}"
                # coord_text = f"({world_x:.1f}, {world_y:.1f}, {world_z:.1f})"

                # # 计算文本尺寸
                # text_size1 = cv2.getTextSize(info_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
                # text_size2 = cv2.getTextSize(coord_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
                # max_width = max(text_size1[0], text_size2[0])

                # # 绘制信息背景框
                # cv2.rectangle(img, (x+15, y-20), (x+25+max_width, y+10), (0, 0, 0), -1)

                # # 绘制物体信息
                # cv2.putText(img, info_text, (x+20, y-5), cv2.FONT_HERSHEY_SIMPLEX,
                #            0.5, (0, 255, 0), 1)
                # cv2.putText(img, coord_text, (x+20, y+10), cv2.FONT_HERSHEY_SIMPLEX,
                #            0.5, (255, 255, 255), 1)

        # 如果在调试模式下，尝试获取并显示所有轮廓
        if self.debug_mode:
            self.draw_all_contours(img)


    def draw_all_contours(self, img):
        """在调试模式下绘制所有检测到的轮廓"""
        try:
            # 发送请求获取所有轮廓信息
            import requests
            url = "http://localhost:8000/camera/get_all_contours"
            response = requests.get(url, timeout=(0.3, 1))

            if response.status_code == 200:
                contour_data = response.json()
                if "contours" in contour_data:
                    contours = contour_data["contours"]

                    # 绘制所有轮廓
                    for contour_info in contours:
                        # 将轮廓点转换为numpy数组
                        points = np.array(contour_info["points"], dtype=np.int32)
                        # 根据形状类型使用不同颜色绘制
                        shape_type = contour_info.get("shape_type", "unknown")
                        color_map = {
                            "circle": (0, 255, 255),      # 青色
                            "rectangle": (255, 0, 255),   # 紫色
                            "triangle": (255, 255, 0),    # 黄色
                            "pentagon": (0, 165, 255),    # 橙色
                            "unknown": (128, 128, 128)    # 灰色
                        }
                        color = color_map.get(shape_type, (128, 128, 128))

                        # 绘制轮廓
                        cv2.polylines(img, [points], True, color, 2)

                        # 在轮廓附近添加标签
                        # 计算轮廓的近似中心点
                        M = cv2.moments(points)
                        if M["m00"] != 0:
                            cx = int(M["m10"] / M["m00"])
                            cy = int(M["m01"] / M["m00"])
                            # 添加形状类型标签
                            cv2.putText(img, shape_type, (cx, cy),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        except Exception as e:
            # 在调试模式下打印错误信息
            print(f"获取轮廓信息失败: {e}")

    def save_image(self):
        """保存当前显示的图片"""
        if self.current_image is None:
            self.result_label.config(text="错误: 没有可保存的图像")
            return

        try:
            # 使用 PIL.Image 保存图片
            img_pil = Image.fromarray(self.current_image)

            # 生成时间戳文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"camera_capture_{timestamp}.png"

            # 保存图片
            img_pil.save(filename)

            self.result_label.config(text=f"图片已保存: {filename}")
        except Exception as e:
            self.result_label.config(text=f"保存失败: {str(e)}")


    def get_chinese_shape(self, shape):
        """将英文形状转换为中文"""
        shape_map = {
            "circle": "圆形",
            "square": "正方形",
            "rectangle": "矩形",
            "triangle": "三角形",
            "pentagon": "五边形",
            "hexagon": "六边形"
        }
        return shape_map.get(shape, shape)

    def get_chinese_color(self, color):
        """将英文颜色转换为中文"""
        color_map = {
            "red": "红色",
            "orange": "橙色",
            "yellow": "黄色",
            "green": "绿色",
            "blue": "蓝色",
            "purple": "紫色",
            "white": "白色",
            "black": "黑色"
        }
        return color_map.get(color, color)

    def on_mouse_move(self, event):
        """鼠标移动事件处理"""
        x, y = event.x, event.y
        self.pixel_coord_label.config(text=f"像素坐标: ({x}, {y})")

        # 如果有当前图像，尝试获取世界坐标
        if self.current_image is not None:
            # 注意：这里需要根据实际的坐标转换逻辑进行调整
            # 由于我们没有直接访问相机对象，这里仅作示例
            # 在实际应用中，您可能需要调用API端点来获取坐标转换
            world_x, world_y, world_z = pixel_to_world(x, y)
            self.world_coord_label.config(
                text=f"世界坐标: ({world_x:.3f}, {world_y:.3f}, {world_z:.3f})"
            )
    def on_canvas_click(self, event):
        """处理画布点击事件，提取点击位置的颜色"""
        if self.current_image is not None:
            x, y = event.x, event.y
            # 确保点击位置在图像范围内
            if 0 <= x < self.current_image.shape[1] and 0 <= y < self.current_image.shape[0]:
                # 获取点击位置的颜色值 (BGR)
                r, g, b = self.current_image[y, x]
                self.selected_color = (r, g, b)  # 转换为RGB格式存储

                # 更新颜色显示
                self.update_color_display()

    def update_color_display(self):
        """更新颜色显示"""
        if self.selected_color is not None:
            r, g, b = self.selected_color
            hex_color = f"#{r:02x}{g:02x}{b:02x}"

            # 更新颜色显示画布
            self.color_display_canvas.delete("all")
            self.color_display_canvas.configure(bg=hex_color)

            # 更新颜色信息标签
            # self.color_info_label.config(text=f"RGB: ({r},{g},{b}) HEX: {hex_color}")

            # 显示颜色名称
            color_name = self.get_color_name(r, g, b)
            hsv = self.rgb_to_hsv(r, g, b)
            self.color_info_label.config(text=f"RGB: ({r},{g},{b}) HEX: {hex_color} {color_name} HSV: {hsv}")


    def extract_color(self):
        """手动选择颜色"""
        if self.selected_color is not None:
            r, g, b = self.selected_color
            hex_color = f"#{r:02x}{g:02x}{b:02x}"

            # 打开颜色选择器，预设为当前选中的颜色
            color = colorchooser.askcolor(color=hex_color, title="选择颜色")
            if color[0] is not None:  # 用户没有取消选择
                # color[0] 是RGB元组, color[1] 是HEX字符串
                r, g, b = map(int, color[0])
                self.selected_color = (r, g, b)
                self.update_color_display()
        else:
            # 如果没有选中颜色，打开默认颜色选择器
            color = colorchooser.askcolor(title="选择颜色")
            if color[0] is not None:
                r, g, b = map(int, color[0])
                self.selected_color = (r, g, b)
                self.update_color_display()

    def rgb_to_hsv(self, r, g, b):
        """将RGB颜色转换为HSV"""
        r_norm, g_norm, b_norm = r/255.0, g/255.0, b/255.0
        h, s, v = colorsys.rgb_to_hsv(r_norm, g_norm, b_norm)
        return (round(h*360, 1), round(s*100, 1), round(v*100, 1))  # 保留1位小数


    def get_color_name(self, r, g, b):
        """根据RGB值获取近似的颜色名称"""
        # 定义基本颜色及其RGB值
        colors = {
            "红色": (255, 0, 0),
            "绿色": (0, 255, 0),
            "蓝色": (0, 0, 255),
            "黄色": (255, 255, 0),
            "紫色": (128, 0, 128),
            "橙色": (255, 165, 0),
            "青色": (0, 255, 255),
            "洋红色": (255, 0, 255),
            "白色": (255, 255, 255),
            "黑色": (0, 0, 0),
            "灰色": (128, 128, 128),
            "粉色": (255, 192, 203),
            "棕色": (165, 42, 42),
            "橄榄色": (128, 128, 0)
        }

        def color_distance(c1, c2):
            return sum((a - b) ** 2 for a, b in zip(c1, c2)) ** 0.5

        min_distance = float('inf')
        closest_color = "未知"

        for color_name, color_rgb in colors.items():
            distance = color_distance((r, g, b), color_rgb)
            if distance < min_distance:
                min_distance = distance
                closest_color = color_name

        return closest_color


    def toggle_debug_mode(self):
        """切换调试模式"""
        self.debug_mode = not self.debug_mode
        if self.debug_mode:
            self.debug_btn.config(text="退出调试")
            self.result_label.config(text="调试模式: 显示所有检测到的物体")
            # 在调试模式下查找所有物体
            self.find_all_objects()
        else:
            self.debug_btn.config(text="调试模式")
            self.result_label.config(text="检测结果: 无")

    def find_all_objects(self):
        """在调试模式下查找所有物体"""
        if not self.is_connected:
            self.result_label.config(text="检测错误: 未连接到服务器")
            return

        try:
            # 在新线程中执行HTTP请求以避免阻塞GUI
            thread = threading.Thread(target=self._find_object_request, args=("", ""))
            thread.daemon = True
            thread.start()
        except Exception as e:
            self.result_label.config(text=f"检测错误: {e}")

    def find_object(self):
        """根据形状和颜色查找物体"""
        if not self.is_connected:
            self.result_label.config(text="检测错误: 未连接到服务器")
            return

        # 如果在调试模式下，直接查找所有物体
        if self.debug_mode:
            self.find_all_objects()
            return

        try:
            # 获取选择的形状和颜色
            shape_index = self.shapes.index(self.shape_var.get()) if self.shape_var.get() in self.shapes else 0
            color_index = self.colors.index(self.color_var.get()) if self.color_var.get() in self.colors else 0

            shape = self.shape_values[shape_index]
            color = self.color_values[color_index]

            # 在新线程中执行HTTP请求以避免阻塞GUI
            thread = threading.Thread(target=self._find_object_request, args=(shape, color))
            thread.daemon = True
            thread.start()
        except Exception as e:
            self.result_label.config(text=f"检测错误: {e}")

    def _find_object_request(self, shape, color):
        """在单独线程中执行查找物体请求"""
        try:
            import requests

            # 构建请求URL
            url = "http://localhost:8000/camera/get_world_position"
            params = {}
            if shape:
                params["shape"] = shape
            if color:
                params["color"] = color

            # 设置较小的超时时间并添加连接参数
            # 在发送请求前记录时间
            start_time = time.time()
            # 发送请求，设置连接和读取超时
            response = requests.get(url, params=params, timeout=(0.3, 100))

            # 计算耗时并显示结果
            elapsed_time = time.time() - start_time
            print(f"{elapsed_time:.3f}秒：请求结果:", response.status_code, response.text)

            if response.status_code == 200:
                self.detection_result = response.json()
                if "objects" in self.detection_result:
                    objects = self.detection_result["objects"]
                    if objects:
                        if self.debug_mode:
                            result_text = f"调试模式 - 检测到 {len(objects)} 个物体:\n"
                        else:
                            result_text = f"找到 {len(objects)} 个匹配物体:\n"

                        for i, obj in enumerate(objects):
                            shape_text = self.get_chinese_shape(obj.get('shape', ''))
                            color_text = self.get_chinese_color(obj.get('color', ''))
                            result_text += f"  {i+1}. {shape_text} {color_text} "
                            result_text += f"像素坐标: ({obj.get('pixel_x', 0)}, {obj.get('pixel_y', 0)})\n"
                            result_text += f"({obj.get('world_x', 0):.3f}, {obj.get('world_y', 0):.3f}, {obj.get('world_z', 0):.3f})\n"
                    else:
                        if self.debug_mode:
                            result_text = "调试模式: 未检测到任何物体\n提示：请确保物体在摄像头视野内且清晰可见"
                        else:
                            result_text = "未找到匹配物体\n提示：请确保物体在摄像头视野内且清晰可见"
                else:
                    error_msg = self.detection_result.get('error', '未知错误')
                    if error_msg == "No matching objects found":
                        result_text = "未找到匹配物体\n提示：请确保物体在摄像头视野内且清晰可见"
                    elif error_msg == "No contours found":
                        result_text = "未检测到任何轮廓\n提示：请确保物体在摄像头视野内且背景对比度足够"
                    elif error_msg == "Failed to get frames from camera":
                        result_text = "获取相机画面失败\n提示：请检查相机连接"
                    else:
                        result_text = f"错误: {error_msg}"
                self.root.after(0, lambda: self.result_label.config(text=result_text))
            else:
                self.root.after(0, lambda: self.result_label.config(text=f"检测错误: 服务器返回 {response.status_code}"))
        except requests.exceptions.ConnectionError:
            self.root.after(0, lambda: self.result_label.config(text="检测错误: 无法连接到服务器\n请确保API服务正在运行"))
        except requests.exceptions.Timeout:
            self.root.after(0, lambda: self.result_label.config(text="检测错误: 请求超时\n请稍后重试"))
        except Exception as e:
            self.root.after(0, lambda: self.result_label.config(text=f"检测错误: {str(e)}"))


if __name__ == "__main__":
    root = tk.Tk()
    app = CameraTestApp(root)
    root.mainloop()
