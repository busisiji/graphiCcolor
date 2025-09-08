# routes/camera_routes.py
import time

import cv2
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, HTTPException

import base64
import json
from typing import Optional,List

import asyncio

import os
from pydantic import BaseModel

from services.camera_service import connected_websockets,camera

router = APIRouter()

# 定义坐标点模型
class Point(BaseModel):
    x: float
    y: float

class WorldPoint(Point):
    z: float = 0.0

class CalibrationPoints(BaseModel):
    pixel_points: List[Point]
    world_points: List[WorldPoint]

class SinglePointUpdate(BaseModel):
    index: int
    pixel_point: Point
    world_point: WorldPoint

# 标定文件路径
CALIBRATION_FILE = "../coord.json"

@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket端点，用于传输带ROS检测的相机图像
    """
    await websocket.accept()
    connected_websockets.add(websocket)

    try:
        while True:
            # 使用带ROS检测的帧获取方法
            color_image, depth_image, _ = camera.get_frames_with_ros_detection()
            if color_image is not None:
                # 将图像编码为JPEG格式
                _, buffer = cv2.imencode('.jpg', color_image)
                # 转换为base64字符串
                img_str = base64.b64encode(buffer).decode()
                # 发送到客户端
                await websocket.send_text(json.dumps({"image": img_str}))

            # 控制帧率
            await asyncio.sleep(0.033)  # ~30 FPS
    except WebSocketDisconnect:
        connected_websockets.remove(websocket)
    except Exception as e:
        print(f"WebSocket error: {e}")
        connected_websockets.remove(websocket)


@router.get("/get_all_contours")
async def get_all_contours():
    """
    获取所有检测到的轮廓信息用于调试显示
    """
    try:
        contours = camera.get_all_contours()
        return {"contours": contours}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取轮廓信息失败: {str(e)}")


@router.get("/get_world_position")
async def get_world_position(shape: Optional[str] = None, color: Optional[str] = None):
    """
    获取符合指定形状和颜色的对象的世界坐标位置
    """
    try:
        # 调用新的服务方法处理检测和坐标转换
        matched_objects = await camera.detect_objects_by_yolo(shape, color)

        if not matched_objects:
            return {"error": "未找到匹配的对象"}

        return {
            "objects": matched_objects
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"处理请求时发生错误: {str(e)}")

@router.get("/calibration")
async def get_calibration_points():
    """
    获取当前标定坐标点
    """
    try:
        if os.path.exists(CALIBRATION_FILE):
            with open(CALIBRATION_FILE, 'r', encoding='utf-8') as f:
                calibration_data = json.load(f)
            return calibration_data
        else:
            raise HTTPException(status_code=404, detail="Calibration file not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading calibration file: {str(e)}")

@router.post("/calibration")
async def update_calibration_points(calibration: CalibrationPoints):
    """
    更新所有标定坐标点
    """
    try:
        # 确保两个数组长度相同
        if len(calibration.pixel_points) != len(calibration.world_points):
            raise HTTPException(status_code=400, detail="Pixel points and world points must have the same length")

        # 准备保存的数据
        data_to_save = {
            "pixel_points": [{"x": point.x, "y": point.y} for point in calibration.pixel_points],
            "world_points": [{"x": point.x, "y": point.y, "z": getattr(point, 'z', 0)} for point in calibration.world_points]
        }

        # 保存到文件
        with open(CALIBRATION_FILE, 'w', encoding='utf-8') as f:
            json.dump(data_to_save, f, indent=2, ensure_ascii=False)

        # 如果相机对象有更新标定的方法，调用它
        if hasattr(camera, 'update_calibration'):
            camera.update_calibration(calibration.pixel_points, calibration.world_points)

        return {"message": "Calibration points updated successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error updating calibration: {str(e)}")

@router.put("/calibration/point")
async def update_single_calibration_point(point_update: SinglePointUpdate):
    """
    更新单个标定点
    """
    try:
        # 读取现有标定数据
        if os.path.exists(CALIBRATION_FILE):
            with open(CALIBRATION_FILE, 'r', encoding='utf-8') as f:
                calibration_data = json.load(f)
        else:
            raise HTTPException(status_code=404, detail="Calibration file not found")

        # 检查索引是否有效
        if point_update.index >= len(calibration_data["pixel_points"]) or point_update.index >= len(calibration_data["world_points"]):
            raise HTTPException(status_code=400, detail="Index out of range")

        # 更新指定点
        calibration_data["pixel_points"][point_update.index] = {
            "x": point_update.pixel_point.x,
            "y": point_update.pixel_point.y
        }
        calibration_data["world_points"][point_update.index] = {
            "x": point_update.world_point.x,
            "y": point_update.world_point.y,
            "z": getattr(point_update.world_point, 'z', 0)
        }

        # 保存更新后的数据
        with open(CALIBRATION_FILE, 'w', encoding='utf-8') as f:
            json.dump(calibration_data, f, indent=2, ensure_ascii=False)

        # 如果相机对象有更新标定的方法，调用它
        if hasattr(camera, 'update_calibration'):
            # 转换数据格式
            pixel_points = [type('Point', (), p)() for p in calibration_data["pixel_points"]]
            world_points = [type('Point', (), p)() for p in calibration_data["world_points"]]
            camera.update_calibration(pixel_points, world_points)

        return {"message": f"Calibration point {point_update.index} updated successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error updating calibration point: {str(e)}")

@router.delete("/calibration")
async def reset_calibration():
    """
    重置标定为默认值
    """
    default_calibration = {
        "pixel_points": [
            {"x": 0, "y": 0},
            {"x": 640, "y": 0},
            {"x": 640, "y": 480},
            {"x": 0, "y": 480}
        ],
        "world_points": [
            {"x": -30, "y": -20, "z": 0},
            {"x": 30, "y": -20, "z": 0},
            {"x": 30, "y": 20, "z": 0},
            {"x": -30, "y": 20, "z": 0}
        ]
    }

    try:
        with open(CALIBRATION_FILE, 'w', encoding='utf-8') as f:
            json.dump(default_calibration, f, indent=2, ensure_ascii=False)

        # 如果相机对象有更新标定的方法，调用它
        if hasattr(camera, 'update_calibration'):
            # 转换数据格式
            pixel_points = [type('Point', (), p)() for p in default_calibration["pixel_points"]]
            world_points = [type('Point', (), p)() for p in default_calibration["world_points"]]
            camera.update_calibration(pixel_points, world_points)

        return {"message": "Calibration reset to default values"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error resetting calibration: {str(e)}")
