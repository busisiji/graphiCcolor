# initialization_manager.py
import logging
import time
import asyncio

from services.model_service import model_manager
from services.speech_service import command_callback
from websocket_manager import send_error
from services.tts_service import tts_manager, speak, speak_sync
from services.camera_service import RealSenseCamera, camera, camera_display
from services.speech_service import initialize_speech_recognizer, get_speech_recognizer

# 设置日志
logger = logging.getLogger(__name__)

async def initialize_components():
    """
    初始化所有组件
    """
    # 初始化TTS
    try:
        tts_manager.start_processing()
        logger.info("TTS初始化成功")
        print("TTS初始化成功")
        asyncio.create_task(speak("语音播报已启动"))
    except Exception as e:
        logger.error(f"TTS初始化失败: {e}")
        print(f"TTS初始化失败: {e}")
        # 使用统一错误处理函数发送错误信息
        await send_error(f"语音播报初始化失败: {str(e)}", "error")

    # 初始化相机
    try:
        camera.start_camera()
        logger.info("相机初始化成功")
        asyncio.create_task(speak("相机已启动"))
        print("相机初始化成功")
    except Exception as e:
        logger.error(f"相机初始化失败: {e}")
        print(f"相机初始化失败: {e}")
        # 使用统一错误处理函数发送错误信息
        await send_error(f"相机初始化失败: {str(e)}", "error")
    # 初始化相机显示
    try:
        camera_display.start_display()
        logger.info("相机显示初始化成功")
        print("相机显示初始化成功")
        asyncio.create_task(speak("相机显示已启动"))
    except Exception as e:
        logger.error(f"相机显示初始化失败: {e}")
        print(f"相机显示初始化失败: {e}")
        await send_error(f"相机显示初始化失败: {str(e)}", "error")
    # 初始化语音识别
    try:
        # 使用 speech_service.py 中的初始化函数
        if initialize_speech_recognizer(
        ):
            # 获取已创建的识别器实例
            speech_recognizer = get_speech_recognizer()

            # 启动监听
            if speech_recognizer:
                asyncio.create_task(speech_recognizer.start_listening())

            logger.info("语音识别初始化并启动成功")
            print("语音识别初始化并启动成功")
            asyncio.create_task(speak("语音识别已启动"))
        else:
            logger.error(f"语音识别初始化失败{str(e)}")
            asyncio.create_task(speak("语音识别初始化失败"))
            await send_error(f"语音识别初始化失败{str(e)}", "error")

    except ImportError:
        logger.warning("未找到语音识别模块，语音识别功能将不可用")
        print("未找到语音识别模块，语音识别功能将不可用")
        asyncio.create_task(speak("未找到语音识别模块"))
        await send_error("未找到语音识别模块，语音识别功能将不可用", "error")
    except Exception as e:
        logger.error(f"语音识别初始化失败: {e}")
        asyncio.create_task(speak("语音识别初始化失败"))
        print(f"语音识别初始化失败: {e}")
        await send_error(f"语音识别初始化失败: {str(e)}", "error")
        speech_recognizer = None
    # 初始化模型
    try:
        if model_manager.load_shape_model():
            logger.info("模型初始化成功")
            print("模型初始化成功")
            asyncio.create_task(speak("模型加载完成"))
        else:
            logger.error("模型初始化失败")
            print("模型初始化失败")
            await send_error("模型初始化失败", "error")
    except Exception as e:
        logger.error(f"模型初始化异常: {e}")
        print(f"模型初始化异常: {e}")
        await send_error(f"模型初始化异常: {str(e)}", "error")

    asyncio.create_task(speak("初始化完成"))

async def cleanup_components():
    """
    清理所有组件
    """
    global camera, tts_manager, speech_recognizer

    # 关闭语音识别器
    try:
        from services.speech_service import cleanup_speech_recognizer
        cleanup_speech_recognizer()
        logger.info("语音识别器已关闭")
        await speak_sync("语音识别已关闭")
    except Exception as e:
        logger.error(f"关闭语音识别器时出错: {e}")
        await speak_sync("关闭语音识别时出错")
        await send_error(f"关闭语音识别时出错: {str(e)}", "error")

    # 关闭相机
    if camera:
        try:
            camera.stop_camera()
            logger.info("相机已关闭")
            await speak_sync("相机已关闭")
        except Exception as e:
            logger.error(f"关闭相机时出错: {e}")
            await speak_sync("关闭相机时出错")
            await send_error(f"关闭相机时出错: {str(e)}", "error")

