# tts_routes.py
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel
import sys
import os

from initialization_manager import tts_manager
from services.tts_service import TTSManager

# 添加项目根目录到路径中
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


router = APIRouter()

class TTSRequest(BaseModel):
    text: str
    voice: str = "default"  # 可选的语音类型
    speed: int = 150        # 语速 (words per minute)


@router.post("/speak")
async def speak_text(request: TTSRequest):
    """
    使用统一TTS管理器播报文本
    """
    try:
        # tts_manager = TTSManager()
        # 检查 tts_manager 是否已正确初始化
        if tts_manager is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="TTS service is not available - not initialized"
            )

        # 使用统一的TTS管理器播报文本
        await tts_manager.speak_async(request.text)
        return {"message": "Text spoken successfully", "text": request.text}
    except HTTPException as e:
        # 直接重新抛出 HTTPException
        raise e
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

if __name__ == "__main__":
    import asyncio

    local_tts_manager = TTSManager()
    asyncio.run(local_tts_manager.speak_async("你好，这是一个统一TTS管理器测试"))
    asyncio.run(local_tts_manager.speak_async("TTS管理器测试"))
    print("Test completed.")
