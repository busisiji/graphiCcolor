# websocket_manager.py
import asyncio
import json
from datetime import datetime
from fastapi import WebSocket, WebSocketDisconnect

class ConnectionManager():
    def __init__(self):
        self.active_connections: list[WebSocket] = []
        # 存储每个连接的心跳时间戳
        self.connection_heartbeat = {}

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        # 初始化心跳时间戳
        self.connection_heartbeat[websocket] = datetime.now()

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        if websocket in self.connection_heartbeat:
            del self.connection_heartbeat[websocket]

    async def send_personal_message(self, message: str, websocket: WebSocket):
        try:
            await websocket.send_text(message)
            # 更新心跳时间戳
            self.connection_heartbeat[websocket] = datetime.now()
        except Exception as e:
            print(f"发送个人消息失败: {e}")
            self.disconnect(websocket)

    async def broadcast(self, message: str):
        disconnected_connections = []
        for connection in self.active_connections:
            try:
                await connection.send_text(message)
                # 更新心跳时间戳
                self.connection_heartbeat[connection] = datetime.now()
            except Exception as e:
                print(f"发送广播消息失败: {e}")
                disconnected_connections.append(connection)

        # 移除已断开的连接
        for connection in disconnected_connections:
            self.disconnect(connection)

    async def send_error(self, error_message: str, error_type: str = "error"):
        """统一错误处理函数，向所有连接的客户端发送错误信息"""
        error_data = {
            "type": error_type,
            "message": error_message,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        await self.broadcast(json.dumps(error_data))

    async def send_message(self, type: str = 'awake',data=None):
        json_data = {
            "type": type,
            "data": data,
            "message": None,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        await self.broadcast(json.dumps(json_data))

    def update_heartbeat(self, websocket: WebSocket):
        """更新指定连接的心跳时间戳"""
        if websocket in self.connection_heartbeat:
            self.connection_heartbeat[websocket] = datetime.now()

# 创建全局连接管理器
manager = ConnectionManager()

# WebSocket端点 - 带心跳检测机制
async def websocket_endpoint(websocket: WebSocket):
    # 建立连接
    await manager.connect(websocket)

    # 创建心跳检测任务
    heartbeat_task = asyncio.create_task(heartbeat_routine(websocket))

    try:
        # 持续监听客户端消息
        while True:
            data = await websocket.receive_text()
            # 更新心跳时间戳
            manager.update_heartbeat(websocket)

            # 处理心跳响应
            try:
                message_data = json.loads(data)
                if message_data.get("type") == "pong":
                    # 收到客户端pong响应，连接活跃
                    pass
                # 可以在这里处理其他类型的消息
            except json.JSONDecodeError:
                # 非JSON消息，可以忽略或做其他处理
                pass

    except WebSocketDisconnect:
        # 客户端断开连接
        print("客户端断开WebSocket连接")
        manager.disconnect(websocket)
    except Exception as e:
        # 其他异常处理
        print(f"WebSocket连接异常: {e}")
        manager.disconnect(websocket)
    finally:
        # 取消心跳任务
        heartbeat_task.cancel()

async def heartbeat_routine(websocket: WebSocket):
    """心跳检测例程"""
    try:
        while True:
            # 每25秒发送一次ping消息
            await asyncio.sleep(25)
            ping_message = json.dumps({
                "type": "ping",
                "timestamp": datetime.now().isoformat()
            })
            await websocket.send_text(ping_message)
    except Exception as e:
        # 心跳发送失败，连接可能已断开
        print(f"心跳检测失败: {e}")
        manager.disconnect(websocket)

# 提供一个全局函数用于发送错误信息
async def send_error(error_message: str, error_type: str = "error"):
    """全局错误发送函数"""
    await manager.send_error(error_message, error_type)

async def send_message(type: str = "awake",data=None):
    """全局消息发送函数"""
    await manager.send_message(type,data)
