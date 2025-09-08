# camera_test.py
import pyrealsense2 as rs
import cv2
import numpy as np
import time

class CameraConnectionTester:
    """相机连接测试类"""

    @staticmethod
    def test_realsense_devices():
        """测试连接的RealSense设备"""
        print("正在检测RealSense设备...")
        try:
            # 创建上下文对象
            ctx = rs.context()
            devices = ctx.query_devices()

            if len(devices) == 0:
                print("未检测到任何RealSense设备")
                return False

            print(f"检测到 {len(devices)} 个RealSense设备:")
            for i, device in enumerate(devices):
                try:
                    name = device.get_info(rs.camera_info.name)
                    serial = device.get_info(rs.camera_info.serial_number)
                    firmware = device.get_info(rs.camera_info.firmware_version)
                    print(f"  设备 {i+1}:")
                    print(f"    名称: {name}")
                    print(f"    序列号: {serial}")
                    print(f"    固件版本: {firmware}")
                except Exception as e:
                    print(f"    获取设备 {i+1} 信息时出错: {e}")

            return True
        except Exception as e:
            print(f"检测设备时出错: {e}")
            return False

    @staticmethod
    def test_camera_stream():
        """测试相机流"""
        print("\n正在测试相机流...")
        try:
            # 创建pipeline
            pipeline = rs.pipeline()
            config = rs.config()

            # 配置流
            config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

            # 启动pipeline
            profile = pipeline.start(config)
            print("相机流启动成功")

            # 获取深度传感器的深度标尺
            depth_sensor = profile.get_device().first_depth_sensor()
            depth_scale = depth_sensor.get_depth_scale()
            print(f"深度标尺: {depth_scale}")

            # 测试几帧数据
            print("正在捕获测试帧...")
            for i in range(10):
                frames = pipeline.wait_for_frames()
                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()

                if not color_frame or not depth_frame:
                    print(f"第 {i+1} 帧数据不完整")
                    continue

                # 获取帧数据
                color_image = np.asanyarray(color_frame.get_data())
                depth_image = np.asanyarray(depth_frame.get_data())

                print(f"第 {i+1} 帧: 彩色图像 {color_image.shape}, 深度图像 {depth_image.shape}")

                # 简单显示信息
                if i == 5:  # 在第5帧时显示一些统计信息
                    color_mean = np.mean(color_image)
                    depth_mean = np.mean(depth_image)
                    print(f"  彩色图像平均值: {color_mean:.2f}")
                    print(f"  深度图像平均值: {depth_mean:.2f}")

                time.sleep(0.1)

            # 停止pipeline
            pipeline.stop()
            print("相机流测试完成")
            return True

        except Exception as e:
            print(f"相机流测试失败: {e}")
            return False

    @staticmethod
    def test_opencv_camera():
        """测试OpenCV相机"""
        print("\n正在测试OpenCV相机...")
        try:
            cap = cv2.VideoCapture(0)

            if not cap.isOpened():
                print("无法打开OpenCV相机")
                return False

            print("OpenCV相机打开成功")

            # 测试几帧
            for i in range(5):
                ret, frame = cap.read()
                if ret:
                    print(f"第 {i+1} 帧: {frame.shape}")
                else:
                    print(f"第 {i+1} 帧获取失败")
                time.sleep(0.1)

            cap.release()
            print("OpenCV相机测试完成")
            return True

        except Exception as e:
            print(f"OpenCV相机测试失败: {e}")
            return False

def main():
    """主测试函数"""
    print("=" * 50)
    print("相机连接测试工具")
    print("=" * 50)

    tester = CameraConnectionTester()

    # 测试RealSense设备
    realsense_available = tester.test_realsense_devices()

    if realsense_available:
        # 测试RealSense相机流
        tester.test_camera_stream()
    else:
        # 如果没有RealSense设备，测试普通相机
        tester.test_opencv_camera()

    print("\n" + "=" * 50)
    print("测试完成")
    print("=" * 50)

if __name__ == "__main__":
    main()
