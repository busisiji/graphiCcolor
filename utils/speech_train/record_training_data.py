# record_training_data.py
import pyaudio
import wave
import os
import argparse
from datetime import datetime

def record_audio(output_dir="training_data", duration=5, sample_rate=16000, chunk=1024):
    """
    录制音频用于训练

    Args:
        output_dir: 输出目录
        duration: 每段录音时长（秒）
        sample_rate: 采样率
        chunk: 缓冲区大小
    """
    # 创建输出目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 初始化PyAudio
    p = pyaudio.PyAudio()

    # 打开音频流
    stream = p.open(format=pyaudio.paInt16,
                    channels=1,
                    rate=sample_rate,
                    input=True,
                    frames_per_buffer=chunk)

    print("开始录制训练数据...")
    print("按 Ctrl+C 停止录制")

    try:
        file_index = 1
        while True:
            print(f"录制第 {file_index} 段音频...请说话")

            frames = []

            # 录制指定时长的音频
            for i in range(0, int(sample_rate / chunk * duration)):
                data = stream.read(chunk)
                frames.append(data)

            # 保存音频文件
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(output_dir, f"recording_{file_index:04d}_{timestamp}.wav")

            wf = wave.open(filename, 'wb')
            wf.setnchannels(1)
            wf.setsampwidth(p.get_sample_size(pyaudio.paInt16))
            wf.setframerate(sample_rate)
            wf.writeframes(b''.join(frames))
            wf.close()

            print(f"已保存: {filename}")
            file_index += 1

            # 等待用户按键继续
            input("按回车键录制下一段，或 Ctrl+C 退出...")

    except KeyboardInterrupt:
        print("\n录制结束")
    finally:
        # 关闭流
        stream.stop_stream()
        stream.close()
        p.terminate()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="录制训练数据")
    parser.add_argument("--output_dir", default="training_data", help="输出目录")
    parser.add_argument("--duration", type=int, default=5, help="每段录音时长（秒）")

    args = parser.parse_args()

    record_audio(args.output_dir, args.duration)
