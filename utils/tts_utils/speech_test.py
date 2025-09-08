# 示例集成代码
import struct

import pvporcupine
import pyaudio

# 初始化Porcupine
porcupine = pvporcupine.create(
    keywords=['小智']  # 可以替换成中文唤醒词
)

# 音频流处理
pa = pyaudio.PyAudio()
audio_stream = pa.open(
    rate=porcupine.sample_rate,
    channels=1,
    format=pyaudio.paInt16,
    input=True,
    frames_per_buffer=porcupine.frame_length
)

# 持续监听
while True:
    pcm = audio_stream.read(porcupine.frame_length)
    pcm = struct.unpack_from("h" * porcupine.frame_length, pcm)

    keyword_index = porcupine.process(pcm)
    if keyword_index >= 0:
        print("唤醒成功")
