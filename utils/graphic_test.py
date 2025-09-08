# coding=utf-8
import argparse
import imutils
from scipy.spatial import distance as dist
from collections import OrderedDict
import numpy as np
import cv2


class ColorLabeler:
    def __init__(self):
        # 扩展颜色词典，包含更多颜色
        colors = OrderedDict({
            "red": (255, 0, 0),
            "green": (0, 255, 0),
            "blue": (0, 0, 255),
            "yellow": (255, 255, 0),
            "purple": (128, 0, 128),
            "orange": (255, 165, 0),
            "pink": (255, 192, 203),
            "black": (0, 0, 0),
            "white": (255, 255, 255),
            "cyan": (0, 255, 255),
            "magenta": (255, 0, 255),
            "lime": (0, 255, 0),
            "navy": (0, 0, 128),
            "maroon": (128, 0, 0),
            "olive": (128, 128, 0)
        })

        # 为LAB图像分配空间
        self.lab = np.zeros((len(colors), 1, 3), dtype="uint8")
        self.colorNames = []

        # 循环遍历颜色词典
        for (i, (name, rgb)) in enumerate(colors.items()):
            # 进行参数更新
            self.lab[i] = rgb
            self.colorNames.append(name)

        # 进行颜色空间的变换
        self.lab = cv2.cvtColor(self.lab, cv2.COLOR_RGB2LAB)

    def label(self, image, c):
        # 根据轮廓构造一个mask，然后计算mask区域的平均值
        mask = np.zeros(image.shape[:2], dtype="uint8")
        cv2.drawContours(mask, [c], -1, 255, -1)
        mask = cv2.erode(mask, None, iterations=2)
        mean = cv2.mean(image, mask=mask)[:3]

        # 初始化最小距离
        minDist = (np.inf, None)

        # 遍历已知的LAB颜色值
        for (i, row) in enumerate(self.lab):
            # 计算当前l*a*b*颜色值与图像平均值之间的距离
            d = dist.euclidean(row[0], mean)

            # 如果当前的距离小于最小的距离，则进行变量更新
            if d < minDist[0]:
                minDist = (d, i)

        # 返回最小距离对应的颜色值
        return self.colorNames[minDist[1]]


class ShapeDetector:
    def __init__(self):
        pass

    def detect(self, c):
        # 初始化形状名和近似的轮廓
        shape = "unidentified"
        # 计算轮廓周长
        peri = cv2.arcLength(c, True)
        # 轮廓近似
        approx = cv2.approxPolyDP(c, 0.04 * peri, True)

        # 如果当前的轮廓含有3个顶点，则其为三角形
        if len(approx) == 3:
            shape = "triangle"

        # 如果当前的轮廓含有4个顶点，则其可能是矩形或者正方形
        elif len(approx) == 4:
            # 获取轮廓的边界框并计算长和宽的比例
            (x, y, w, h) = cv2.boundingRect(approx)
            ar = w / float(h)

            # 计算轮廓面积和边界框面积的比值，用来判断是否为正方形
            area = cv2.contourArea(c)
            rect_area = w * h
            extent = float(area) / rect_area

            # 正方形的extent接近1，矩形的extent可能较小
            if ar >= 0.95 and ar <= 1.05 and extent > 0.8:
                shape = "square"
            else:
                shape = "rectangle"

        # 如果这个轮廓含有5个顶点，则它是一个五边形
        elif len(approx) == 5:
            shape = "pentagon"

        # 6个顶点为六边形
        elif len(approx) == 6:
            shape = "hexagon"

        # 7个顶点为七边形
        elif len(approx) == 7:
            shape = "heptagon"

        # 8个顶点为八边形
        elif len(approx) == 8:
            shape = "octagon"

        # 否则我们认为它是圆形或者接近圆形的形状
        else:
            # 计算轮廓面积和最小包围圆的面积比
            area = cv2.contourArea(c)
            (x, y), radius = cv2.minEnclosingCircle(c)
            circle_area = 3.14159 * radius * radius
            if radius > 0:
                circularity = area / circle_area
                if circularity > 0.75:  # 阈值可根据需要调整
                    shape = "circle"
                else:
                    shape = "ellipse"
            else:
                shape = "circle"

        # 返回形状的名称
        return shape


class GraphicColorDetector:
    """
    图形颜色检测类，支持图像文件和相机帧输入
    """

    def __init__(self):
        # 初始化形状检测器和颜色标签
        self.shape_detector = ShapeDetector()
        self.color_labeler = ColorLabeler()

    def process_frame(self, frame, resize_width=300):
        """
        处理单帧图像

        Args:
            frame: 输入图像帧 (BGR格式)
            resize_width: 调整后的图像宽度，默认300

        Returns:
            processed_frame: 处理后的图像帧
            detected_objects: 检测到的对象列表，包含颜色、形状和位置信息
        """
        # 进行裁剪操作
        resized = imutils.resize(frame, width=resize_width)
        ratio = frame.shape[0] / float(resized.shape[0])

        # 进行高斯模糊操作
        blurred = cv2.GaussianBlur(resized, (5, 5), 0)
        # 进行图片灰度化
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        # 进行颜色空间的变换
        lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
        # 进行阈值分割
        thresh = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY)[1]

        # 在二值图片中寻找轮廓
        cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = imutils.grab_contours(cnts)

        # 复制原图用于绘制结果
        output_frame = frame.copy()
        detected_objects = []

        # 遍历每一个轮廓
        for c in cnts:
            # 过滤掉太小的轮廓
            if cv2.contourArea(c) < 100:
                continue

            # 计算每一个轮廓的中心点
            M = cv2.moments(c)
            if M["m00"] == 0:
                continue  # 避免除零错误
            cX = int((M["m10"] / M["m00"]) * ratio)
            cY = int((M["m01"] / M["m00"]) * ratio)

            # 进行颜色检测和形状检测
            shape = self.shape_detector.detect(c)
            color = self.color_labeler.label(lab, c)

            # 进行坐标变换
            c = c.astype("float")
            c *= ratio
            c = c.astype("int")
            text = "{} {}".format(color, shape)

            # 绘制轮廓并显示结果
            cv2.drawContours(output_frame, [c], -1, (0, 255, 0), 2)
            cv2.putText(output_frame, text, (cX, cY), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

            # 记录检测到的对象信息
            detected_objects.append({
                'color': color,
                'shape': shape,
                'center': (cX, cY),
                'contour': c
            })

        return output_frame, detected_objects

    def process_image_file(self, image_path, resize_width=300):
        """
        处理图像文件

        Args:
            image_path: 图像文件路径
            resize_width: 调整后的图像宽度，默认300

        Returns:
            processed_frame: 处理后的图像帧
            detected_objects: 检测到的对象列表
        """
        # 读取图片
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图像文件: {image_path}")

        return self.process_frame(image, resize_width)

    def start_camera_detection(self, camera_index=0, resize_width=300):
        """
        启动相机进行实时图形颜色检测

        Args:
            camera_index: 相机索引，默认为0
            resize_width: 处理时调整的图像宽度，默认300
        """
        # 打开相机
        cap = cv2.VideoCapture(camera_index)

        if not cap.isOpened():
            raise ValueError("无法打开相机")

        try:
            while True:
                # 读取帧
                ret, frame = cap.read()
                if not ret:
                    print("无法读取相机帧")
                    break

                # 处理帧
                processed_frame, detected_objects = self.process_frame(frame, resize_width)

                # 显示结果
                cv2.imshow("Graphic Color Detection", processed_frame)

                # 打印检测到的对象信息
                if detected_objects:
                    print(f"检测到 {len(detected_objects)} 个对象:")
                    for i, obj in enumerate(detected_objects):
                        print(f"  {i+1}. {obj['color']} {obj['shape']} at {obj['center']}")

                # 按 'q' 键退出
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        finally:
            # 释放资源
            cap.release()
            cv2.destroyAllWindows()
