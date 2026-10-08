"""CREPE F0 提取器，接口与 :class:`infer.rmvpe.RMVPE` 保持一致。

权重形态与 rmvpe 相同：单个 .pth 文件，放在 ``os.environ["rmvpe_root"]``
（默认 ``assets/rmvpe/``）下，命名 ``crepe_{capacity}.pth``，避免把大文件
写进 $HOME 的缓存目录。

CREPE 网络本身只输出 [0, 1] 的周期性（periodicity）与连续 F0，没有天然的
"清浊"标记，这里按 periodicity 阈值把低置信度帧置 0，与 RVC 其余提取器的
"0 == 非浊音"约定对齐。
"""
import os

import numpy as np
import torch

CAPACITIES = ("full", "tiny")


class CREPEInfer:
    def __init__(self, model_path, is_half=False, device=None, capacity="full"):
        import torchcrepe

        self.torchcrepe = torchcrepe
        if capacity not in CAPACITIES:
            raise ValueError("Unsupported CREPE capacity: %s" % capacity)
        self.capacity = capacity
        self.device = device
        self.is_half = bool(is_half)

        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                "CREPE weights not found: %s (put crepe_%s.pth under rmvpe_root)"
                % (model_path, capacity)
            )

        def get_default_model():
            model = torchcrepe.Crepe(capacity)
            ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt)
            model.eval()
            if self.is_half:
                model = model.half()
            else:
                model = model.float()
            return model

        self.model = get_default_model().to(device)
        # torchcrepe.infer() 只在 capacity 与缓存不一致时才重新 load.model()，
        # 这里直接把已经从指定权重文件加载好的模型挂上去，绕开包内默认路径。
        torchcrepe.infer.model = self.model
        torchcrepe.infer.capacity = capacity

    def infer_from_audio(
        self,
        audio,
        sr=16000,
        hop_length=160,
        fmin=50.0,
        fmax=1100.0,
        threshold=0.1,
        decoder="viterbi",
    ):
        """返回与输入帧对齐的 F0 数组，非浊音帧为 0。"""
        import torchcrepe

        tc = self.torchcrepe
        decode_fn = {
            "viterbi": tc.decode.viterbi,
            "argmax": tc.decode.argmax,
            "weighted_argmax": tc.decode.weighted_argmax,
        }[decoder]

        if not torch.is_tensor(audio):
            audio = torch.from_numpy(audio)
        audio = audio.float()
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        audio = audio.to(self.device)

        with torch.no_grad():
            f0, periodicity = tc.predict(
                audio,
                sr,
                hop_length=hop_length,
                fmin=fmin,
                fmax=fmax,
                model=self.capacity,
                decoder=decode_fn,
                return_periodicity=True,
                device=self.device,
                pad=True,
            )
        f0 = f0.squeeze(0).detach().float().cpu().numpy()
        periodicity = periodicity.squeeze(0).detach().float().cpu().numpy()
        f0 = np.where(periodicity < threshold, 0.0, f0)
        return f0
