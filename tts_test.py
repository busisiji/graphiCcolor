import os
import platform
import socket
import asyncio
import sys
from concurrent.futures import ThreadPoolExecutor
import subprocess

from utils.tts_utils.edgeTTS import EdgeTTSWrapper


class TTSManager:
    """
    统一的TTS管理器，根据系统环境和网络状态选择合适的TTS引擎
    """

    def __init__(self):
        """
        初始化TTS管理器
        """
        self.system = platform.system().lower()
        self.tts_engine = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self._initialize_tts()

    def _check_network(self):
        """
        检查网络连接状态

        Returns:
            bool: 网络是否可用
        """
        try:
            # 尝试连接到公共DNS服务器
            socket.create_connection(("8.8.8.8", 53), timeout=3)
            return True
        except OSError:
            pass
        try:
            # 尝试连接到公共网站
            socket.create_connection(("www.baidu.com", 80), timeout=3)
            return True
        except OSError:
            pass
        return False

    def _initialize_tts(self):
        """
        初始化TTS引擎（不依赖网络状态）
        """
        print(f"系统类型: {self.system}")

        if self.system == "windows":
            # Windows系统使用Edge TTS
            try:
                self.tts_engine = EdgeTTSWrapper()
                print("✅ 初始化 Edge TTS 引擎")
            except Exception as e:
                print(f"⚠️ Edge TTS 初始化失败: {e}")
                self.tts_engine = None
        else:
            # Linux或其他系统先不初始化特定引擎
            print("ℹ️  等待运行时决定使用哪个TTS引擎")
            self.tts_engine = None

    def _find_usb_audio_device(self):
        """
        查找USB音频设备
        """
        try:
            # 获取USB设备列表
            result = subprocess.run(["lsusb"], capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                lines = result.stdout.strip().split('\n')
                for line in lines:
                    # 查找可能的音频设备（通常包含Audio关键字）
                    if 'audio' in line.lower() or 'sound' in line.lower():
                        # 提取bus和device号
                        parts = line.split()
                        if len(parts) >= 2:
                            bus_id = parts[1]  # bus号
                            device_id = parts[3].rstrip(':')  # device号（去掉冒号）
                            return bus_id, device_id, line
        except Exception as e:
            print(f"⚠️ 查找USB音频设备失败: {e}")
        return None, None, None

    def _reset_usb_device(self, bus_id, device_id):
        """
        重置指定的USB设备（模拟插拔）
        """
        try:
            # 使用usbreset工具重置设备
            # 首先查找设备路径
            device_path = f"/dev/bus/usb/{bus_id}/{device_id}"
            if os.path.exists(device_path):
                # 方法1: 使用usbreset（如果已安装）
                try:
                    subprocess.run(["sudo", "usbreset", device_path],
                                 check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    print(f"🔄 成功重置USB设备 {bus_id}:{device_id}")
                    return True
                except:
                    pass  # usbreset可能未安装

                # 方法2: 手动卸载再重新授权USB设备
                try:
                    # 获取设备的vendor和product ID
                    lsusb_result = subprocess.run(
                        ["lsusb", "-s", f"{bus_id}:{device_id}"],
                        capture_output=True, text=True
                    )
                    if lsusb_result.returncode == 0:
                        # 解析vendor:product ID
                        import re
                        match = re.search(r'id (\w+):(\w+)', lsusb_result.stdout)
                        if match:
                            vendor_id, product_id = match.groups()

                            # 卸载USB设备驱动
                            subprocess.run(
                                ["sudo", "usb_modeswitch", "-v", vendor_id, "-p", product_id, "-R"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                            )
                            print(f"🔄 重置USB音频设备 {vendor_id}:{product_id}")
                            return True
                except:
                    pass

        except Exception as e:
            print(f"⚠️ 重置USB设备失败: {e}")
        return False

    def _activate_audio_device(self):
        """
        激活音频设备，通过重置USB音频设备解决需要重新插拔音响的问题
        """
        try:
            if self.system == "linux":
                print("🔍 查找USB音频设备...")
                bus_id, device_id, device_info = self._find_usb_audio_device()

                if bus_id and device_id:
                    print(f"🎧 找到USB音频设备: {device_info}")
                    # 尝试重置USB设备
                    if self._reset_usb_device(bus_id, device_id):
                        # 等待设备重新初始化
                        import time
                        time.sleep(1)
                    else:
                        print("⚠️ 无法重置USB设备，使用备用方法")
                        # 使用之前的重启音频服务方法
                        self._restart_audio_services()
                else:
                    print("ℹ️ 未找到USB音频设备，使用系统音频设备")
                    # 使用之前的重启音频服务方法
                    self._restart_audio_services()

            elif self.system == "windows":
                # Windows系统下重启音频服务
                try:
                    subprocess.run(["powershell", "-Command",
                                  "Restart-Service -Name 'Audiosrv' -Force"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except:
                    # 备用方案：播放系统声音激活设备
                    import winsound
                    winsound.Beep(440, 100)  # 播放短促声音激活设备
        except Exception as e:
            print(f"⚠️ 音频设备激活失败: {e}")

    def _restart_audio_services(self):
        """
        重启音频服务
        """
        try:
            # 终止pulseaudio进程
            subprocess.run(["pulseaudio", "-k"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except:
            pass

        # 检查是否有pulseaudio进程仍在运行，如果有则强制终止
        try:
            subprocess.run(["killall", "pulseaudio"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except:
            pass

        # 等待进程完全终止
        import time
        time.sleep(0.5)

        # 重新启动pulseaudio
        subprocess.Popen(["pulseaudio", "--start"])
        time.sleep(0.5)  # 给pulseaudio一些启动时间

        # 重新加载ALSA状态
        try:
            subprocess.run(["sudo", "alsactl", "restore"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except:
            pass

    def speak(self, text):
        """
        根据当前状态播报文本（同步方法）

        Args:
            text (str): 要播报的文本
        """
        # 激活音频设备
        self._activate_audio_device()

        # 每次播报前检测网络状态
        is_network_available = self._check_network()
        print(f"网络状态: {'可用' if is_network_available else '不可用'}")

        if self.system == "windows":
            # Windows系统始终使用Edge TTS
            self._speak_with_edge_tts(text)
        elif self.system == "linux" and is_network_available:
            # Linux系统且网络可用时使用Edge TTS
            self._speak_with_edge_tts(text)
        else:
            # 其他情况使用Piper TTS
            self._fallback_to_piper(text)

    async def speak_async(self, text):
        """
        根据当前状态异步播报文本

        Args:
            text (str): 要播报的文本
        """
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(self.executor, self.speak, text)

    def _speak_with_edge_tts(self, text):
        """
        使用Edge TTS引擎播报文本

        Args:
            text (str): 要播报的文本
        """
        try:
            # 如果还没有初始化Edge TTS，则初始化
            if not self.tts_engine:
                self.tts_engine = EdgeTTSWrapper()
            self.tts_engine.speak(text)
        except Exception as e:
            print(f"❌ Edge TTS 播报失败: {e}")
            # 回退到Piper TTS
            self._fallback_to_piper(text)

    def _fallback_to_piper(self, text):
        """
        回退到Piper TTS引擎

        Args:
            text (str): 要播报的文本
        """
        try:
            # 动态导入piperTTS模块
            from utils.tts_utils.piperTTS import synthesize_and_play
            sys.path.append(os.path.dirname(os.path.abspath(__file__)))

            print("🔄 使用 Piper TTS 引擎")
            synthesize_and_play(text)
        except Exception as e:
            print(f"❌ Piper TTS 播报失败: {e}")
            print("⚠️ 无法使用任何TTS引擎播报文本")

    def __del__(self):
        """
        析构函数，关闭线程池
        """
        if hasattr(self, 'executor'):
            self.executor.shutdown(wait=True)


tts_manager = TTSManager()

# 测试代码
if __name__ == "__main__":
    # 创建TTS管理器实例
    tts_manager = TTSManager()

    async def async_speak():
        # 测试文本
        test_text = "你好，这是统一TTS管理器的异步播报测试。"
        print(f"\n正在异步播报: {test_text}")
        await tts_manager.speak_async(test_text)
        print("异步播报完成")

        await asyncio.sleep(0.1)

        # 测试文本
        test_text = "断网测试"
        print(f"\n正在异步播报: {test_text}")
        await tts_manager.speak_async(test_text)
        print("异步播报完成")

        await asyncio.sleep(0.1)

        # 测试文本
        test_text = "联网测试"
        print(f"\n正在异步播报: {test_text}")
        await tts_manager.speak_async(test_text)
        print("异步播报完成")

    # 运行异步测试
    asyncio.run(async_speak())
