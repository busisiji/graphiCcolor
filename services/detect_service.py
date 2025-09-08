import math
import time
from typing import Optional

import cv2
import numpy as np
import imutils
from collections import OrderedDict

def preprocess_image(image):
    """
    图像预处理函数
    """
    # 转换为灰度图
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 应用高斯模糊减少噪声
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 使用自适应阈值进行二值化
    binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)

    # 形态学操作：开运算去噪
    kernel = np.ones((3,3), np.uint8)
    morphed = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    # 边缘检测
    edged = cv2.Canny(morphed, 50, 150)

    return edged

def detect_shape(contour) -> str:
    """
    根据轮廓检测形状，优化版本
    """
    # 计算轮廓周长
    perimeter = cv2.arcLength(contour, True)
    # 多边形逼近
    approx = cv2.approxPolyDP(contour, 0.03 * perimeter, True)  # 稍微降低逼近精度

    # 计算轮廓面积
    area = cv2.contourArea(contour)

    # 获取轮廓的边界矩形
    (x, y, w, h) = cv2.boundingRect(approx)

    # 计算轮廓的圆形度 (Circularity)
    # 圆形度 = 4 * π * 面积 / (周长 * 周长)
    if perimeter > 0:
        circularity = 4 * math.pi * area / (perimeter * perimeter)
    else:
        circularity = 0
    num = len(approx)
    print("num:",num,perimeter,area)
    # 根据顶点数量判断形状
    if len(approx) == 3:
        return "triangle"
    elif len(approx) == 4:
        # 判断是正方形还是矩形
        ar = w / float(h)
        if ar >= 0.9 and ar <= 1.1:
            return "rectangle"
        return "square"
    elif len(approx) == 5:
        return "pentagon"
    elif len(approx) > 5:
        # 使用圆形度来判断是否为圆形
        if circularity > 0.7 and area >= 352:  # 降低圆形度阈值
            return "circle"
        else:
            return "unknown"
    else:
        # 很少的顶点数
        if circularity > 0.7:
            return "circle"
        else:
            return "unknown"


def detect_color(image, contour) -> str:
    """
    根据主要颜色检测物体颜色
    """
    # 创建掩码
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)

    # 应用掩码提取颜色区域
    masked_image = cv2.bitwise_and(image, image, mask=mask)

    # 转换到HSV颜色空间进行更好的颜色识别
    hsv = cv2.cvtColor(masked_image, cv2.COLOR_BGR2HSV)

    # 计算掩码区域内的非零像素
    non_zero_pixels = hsv[mask == 255]

    if len(non_zero_pixels) == 0:
        return "unknown"

    # 计算平均HSV值
    mean_hsv = np.mean(non_zero_pixels, axis=0)
    h, s, v = mean_hsv
    print("mean_hsv:",h*2, s, v)

    # 将H值转换为标准范围(0-360)
    h = h * 2

    # 根据HSV值判断颜色，适当放宽条件
    if s < 40:  # 降低饱和度阈值
        if v < 50:
            return "black"
        else:
            return "white"
    elif v < 30:  # 降低明度阈值
        return "black"
    elif (0 <= h <= 30) or (300 <= h <= 360):  # 调整红色范围
        return "red"
    elif 30 < h <= 50:
        return "yellow"
    elif 50 < h <= 70:
        return "orange"
    elif 70 < h <= 170:
        return "green"
    elif 170 < h <= 200:
        return "cyan"
    elif 200 < h <= 240:
        return "blue"
    elif 240 < h <= 300:
        return "purple"
    else:
        return "unknown"



