# app.py (分离后的主要应用文件)
import logging
import time
from fastapi import FastAPI
from contextlib import asynccontextmanager

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 导入路由
print("开始导入路由模块...")
import_start_time = time.time()

route_import_start = time.time()
from routes.camera_route import router as camera_router
print(f"camera_route 导入耗时: {time.time() - route_import_start:.2f} 秒")

route_import_start = time.time()
from routes.tts_route import router as tts_router

route_import_start = time.time()
from routes.speech_route import router as speech_router

route_import_start = time.time()
from websocket_manager import websocket_endpoint

route_import_total = time.time() - import_start_time
print(f"路由模块导入总耗时: {route_import_total:.2f} 秒")

# 导入初始化管理器
print("开始导入初始化管理器...")
init_import_start = time.time()
from initialization_manager import initialize_components, cleanup_components
init_import_duration = time.time() - init_import_start
print(f"初始化管理器导入耗时: {init_import_duration:.2f} 秒")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    应用生命周期管理器 - 在这里初始化所有组件
    """
    start_time = time.time()
    print("Application startup - 初始化所有组件")
    print("=" * 50)

    # 初始化所有组件
    init_start_time = time.time()
    await initialize_components()
    init_duration = time.time() - init_start_time
    print(f"组件初始化耗时: {init_duration:.2f} 秒")
    print("=" * 50)

    yield

    # shutdown事件处理逻辑
    shutdown_start_time = time.time()
    print("Application shutdown")
    await cleanup_components()
    shutdown_duration = time.time() - shutdown_start_time
    print(f"组件清理耗时: {shutdown_duration:.2f} 秒")

    total_duration = time.time() - start_time
    print(f"应用总运行时间: {total_duration:.2f} 秒")

# 创建应用实例
app = FastAPI(lifespan=lifespan)

# 注册WebSocket端点
app.add_websocket_route("/ws", websocket_endpoint)

# 注册API路由
app.include_router(camera_router, prefix="/camera")
app.include_router(speech_router, prefix="/speech")
app.include_router(tts_router, prefix="/tts")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
