"""pyworld (WORLD) F0 提取器，接口与 :class:`infer.rmvpe.RMVPE` 保持一致。

提供两种经典算法：
  harvest : 高精度，速度较慢
  dio     : 速度快，精度略低（两者都再用 stonemask 修正）
"""
import numpy as np
import pyworld as pw

METHODS = ("harvest", "dio")


class PyworldF0:
    def __init__(self, sr=16000, f0_min=50.0, f0_max=1100.0, frame_period=10.0):
        self.sr = sr
        self.f0_min = f0_min
        self.f0_max = f0_max
        self.frame_period = frame_period

    def infer_from_audio(self, audio, method="harvest"):
        """返回 F0 数组，非浊音帧为 0。"""
        if method not in METHODS:
            raise ValueError("Unsupported pyworld method: %s" % method)
        x = np.ascontiguousarray(np.asarray(audio, dtype=np.float64))
        if method == "harvest":
            f0, time_axis = pw.harvest(
                x,
                self.sr,
                f0_floor=self.f0_min,
                f0_ceil=self.f0_max,
                frame_period=self.frame_period,
            )
        else:
            f0, time_axis = pw.dio(
                x,
                self.sr,
                f0_floor=self.f0_min,
                f0_ceil=self.f0_max,
                frame_period=self.frame_period,
            )
        return pw.stonemask(x, f0, time_axis, self.sr)
