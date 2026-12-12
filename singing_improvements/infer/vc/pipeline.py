import os
import traceback
import logging

logger = logging.getLogger(__name__)

from time import time as ttime

import faiss
import librosa
import numpy as np
import parselmouth
import torch
import torch.nn.functional as F
from scipy import signal

from infer.hubert import extract_hubert_features
from tools.cuda_graph import cuda_graph_enabled, run_cuda_graph

bh, ah = signal.butter(N=5, Wn=48, btype="high", fs=16000)

# 推理侧维度保护开关（默认关闭，对现有行为零影响）：
# 设为维度下标数组时，检索替换只作用在其余维度，这些维度保留源特征原值。
PROTECT_DIMS = None

# 索引缓存：(路径, mtime) -> (faiss index, reconstruct 出的向量矩阵)。
# 最多留 2 个，避免多个大索引同时常驻内存。
_INDEX_CACHE = {}


def change_rms(data1, sr1, data2, sr2, rate):  # 1是输入音频，2是输出音频,rate是2的占比
    # print(data1.max(),data2.max())
    rms1 = librosa.feature.rms(
        y=data1, frame_length=sr1 // 2 * 2, hop_length=sr1 // 2
    )  # 每半秒一个点
    rms2 = librosa.feature.rms(y=data2, frame_length=sr2 // 2 * 2, hop_length=sr2 // 2)
    rms1 = torch.from_numpy(rms1)
    rms1 = F.interpolate(
        rms1.unsqueeze(0), size=data2.shape[0], mode="linear"
    ).squeeze()
    rms2 = torch.from_numpy(rms2)
    rms2 = F.interpolate(
        rms2.unsqueeze(0), size=data2.shape[0], mode="linear"
    ).squeeze()
    rms2 = torch.max(rms2, torch.zeros_like(rms2) + 1e-6)
    data2 *= (
        torch.pow(rms1, torch.tensor(1 - rate))
        * torch.pow(rms2, torch.tensor(rate - 1))
    ).numpy()
    return data2


class Pipeline(object):
    def __init__(self, tgt_sr, config):
        self.x_pad, self.x_query, self.x_center, self.x_max, self.is_half = (
            config.x_pad,
            config.x_query,
            config.x_center,
            config.x_max,
            config.is_half,
        )
        self.sr = 16000  # hubert输入采样率
        self.window = 160  # 每帧点数
        self.t_pad = self.sr * self.x_pad  # 每条前后pad时间
        self.t_pad_tgt = tgt_sr * self.x_pad
        self.t_pad2 = self.t_pad * 2
        self.t_query = self.sr * self.x_query  # 查询切点前后查询时间
        self.t_center = self.sr * self.x_center  # 查询切点位置
        self.t_max = self.sr * self.x_max  # 免查询时长阈值
        self.device = config.device
        self.crepe_capacity = getattr(config, "crepe_capacity", "full")
        self.singing_harmonics = None

    def _pad_f0_to_len(self, f0, p_len):
        """把 F0 序列补/截到 p_len，与 pm 分支的处理保持一致。"""
        pad_size = (p_len - len(f0) + 1) // 2
        if pad_size > 0 or p_len - len(f0) - pad_size > 0:
            f0 = np.pad(
                f0, [[pad_size, p_len - len(f0) - pad_size]], mode="constant"
            )
        return f0

    def get_f0(
        self,
        x,
        p_len,
        f0_up_key,
        f0_method,
        return_uv=False,
    ):
        if f0_method not in ("pm", "rmvpe", "fcpe", "crepe", "harvest", "dio"):
            raise ValueError(f"Unsupported F0 method: {f0_method}")
        time_step = self.window / self.sr * 1000
        f0_min = 50
        f0_max = 1100
        f0_mel_min = 1127 * np.log(1 + f0_min / 700)
        f0_mel_max = 1127 * np.log(1 + f0_max / 700)
        if f0_method == "pm":
            f0 = (
                parselmouth.Sound(x, self.sr)
                .to_pitch_ac(
                    time_step=time_step / 1000,
                    voicing_threshold=0.6,
                    pitch_floor=f0_min,
                    pitch_ceiling=f0_max,
                )
                .selected_array["frequency"]
            )
            pad_size = (p_len - len(f0) + 1) // 2
            if pad_size > 0 or p_len - len(f0) - pad_size > 0:
                f0 = np.pad(
                    f0, [[pad_size, p_len - len(f0) - pad_size]], mode="constant"
                )
        elif f0_method == "rmvpe":
            if not hasattr(self, "model_rmvpe"):
                from infer.rmvpe import RMVPE

                logger.info(
                    "Loading rmvpe model,%s" % "%s/rmvpe.pt" % os.environ["rmvpe_root"]
                )
                self.model_rmvpe = RMVPE(
                    "%s/rmvpe.pt" % os.environ["rmvpe_root"],
                    is_half=self.is_half,
                    device=self.device,
                )
            f0 = self.model_rmvpe.infer_from_audio(x, thred=0.03)

            if "privateuseone" in str(self.device):  # clean ortruntime memory
                del self.model_rmvpe.model
                del self.model_rmvpe
                logger.info("Cleaning ortruntime memory")
        elif f0_method == "fcpe":
            if not hasattr(self, "model_fcpe"):
                from infer.fcpe import FCPEInfer

                logger.info("Loading fcpe model")
                self.model_fcpe = FCPEInfer(self.device)
            f0 = self.model_fcpe.infer(
                torch.from_numpy(x).unsqueeze(0).float(),
                sr=self.sr,
                decoder_mode="local_argmax",
                threshold=0.006,
            ).squeeze().detach().cpu().numpy()
        elif f0_method in ("harvest", "dio"):
            if not hasattr(self, "model_pyworld"):
                from infer.pyworld_f0 import PyworldF0

                logger.info("Loading pyworld f0 extractor (%s)", f0_method)
                self.model_pyworld = PyworldF0(
                    sr=self.sr,
                    f0_min=f0_min,
                    f0_max=f0_max,
                    frame_period=time_step,
                )
            f0 = self.model_pyworld.infer_from_audio(x, method=f0_method)
            f0 = self._pad_f0_to_len(f0, p_len)
        elif f0_method == "crepe":
            if not hasattr(self, "model_crepe"):
                from infer.crepe import CREPEInfer

                model_path = "%s/crepe_%s.pth" % (
                    os.environ["rmvpe_root"],
                    self.crepe_capacity,
                )
                logger.info("Loading crepe model,%s" % model_path)
                # CREPE 的后处理（viterbi 解码）走 CPU，这里统一用 fp32 推理
                self.model_crepe = CREPEInfer(
                    model_path,
                    is_half=False,
                    device=self.device,
                    capacity=self.crepe_capacity,
                )
            f0 = self.model_crepe.infer_from_audio(
                x,
                sr=self.sr,
                hop_length=self.window,
                fmin=f0_min,
                fmax=f0_max,
                threshold=0.1,
            )
            f0 = self._pad_f0_to_len(f0, p_len)

        uv = f0 == 0
        f0_filled = f0.copy()
        if np.any(~uv):
            f0_filled[uv] = np.interp(np.where(uv)[0], np.where(~uv)[0], f0_filled[~uv])
        f0_filled *= pow(2, f0_up_key / 12)
        f0bak = f0_filled.copy()
        f0_mel = 1127 * np.log(1 + f0_filled / 700)
        f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * 254 / (
            f0_mel_max - f0_mel_min
        ) + 1
        f0_mel[f0_mel <= 1] = 1
        f0_mel[f0_mel > 255] = 255
        f0_coarse = np.rint(f0_mel).astype(np.int32)
        n_frames = int(f0_coarse.size)
        n_raw_voiced = int(np.count_nonzero(~uv))
        token255 = f0_coarse == 255
        continuous_gt_f0max = f0bak > f0_max
        token255_raw_voiced = token255 & ~uv
        continuous_gt_f0max_raw_voiced = continuous_gt_f0max & ~uv

        def _ratio(numerator, denominator):
            return numerator / denominator if denominator else None

        self.last_f0_stats = {
            "n_frames": n_frames,
            "n_raw_voiced": n_raw_voiced,
            "n_raw_uv": int(np.count_nonzero(uv)),
            "token255_frames": int(np.count_nonzero(token255)),
            "token255_raw_voiced_frames": int(np.count_nonzero(token255_raw_voiced)),
            "continuous_gt_f0max_frames": int(np.count_nonzero(continuous_gt_f0max)),
            "continuous_gt_f0max_raw_voiced_frames": int(
                np.count_nonzero(continuous_gt_f0max_raw_voiced)
            ),
            "token255_ratio_all": _ratio(int(np.count_nonzero(token255)), n_frames),
            "token255_ratio_raw_voiced": _ratio(
                int(np.count_nonzero(token255_raw_voiced)), n_raw_voiced
            ),
            "continuous_gt_f0max_ratio_all": _ratio(
                int(np.count_nonzero(continuous_gt_f0max)), n_frames
            ),
            "continuous_gt_f0max_raw_voiced_ratio": _ratio(
                int(np.count_nonzero(continuous_gt_f0max_raw_voiced)), n_raw_voiced
            ),
        }
        if return_uv:
            return f0_coarse, f0bak, uv
        return f0_coarse, f0bak  # 1-0

    def vc(
        self,
        model,
        net_g,
        sid,
        audio0,
        pitch,
        pitchf,
        times,
        index,
        index_vectors,
        index_rate,
        version,
        protect,
        uv=None,
        harmonics=None,
    ):
        feats = torch.from_numpy(audio0)
        if self.is_half:
            feats = feats.half()
        else:
            feats = feats.float()
        if feats.dim() == 2:  # double channels
            feats = feats.mean(-1)
        assert feats.dim() == 1, feats.dim()
        feats = feats.view(1, -1)
        padding_mask = torch.BoolTensor(feats.shape).to(self.device).fill_(False)

        t0 = ttime()
        source = feats.to(self.device)
        with torch.no_grad():
            if hasattr(model, "extract_features"):
                feats = model.extract_features(source, padding_mask=padding_mask)
            else:
                feats = extract_hubert_features(
                    model,
                    source,
                    version,
                    padding_mask=padding_mask,
                )
            feats = feats.to(source.dtype)
        if protect < 0.5 and pitch is not None and pitchf is not None:
            feats0 = feats.clone()
        if (
            not isinstance(index, type(None))
            and not isinstance(index_vectors, type(None))
            and index_rate != 0
        ):
            npy = feats[0].cpu().numpy()
            if self.is_half:
                npy = npy.astype("float32")

            if hasattr(index, "search_conditioned"):
                # CAT 可同时返回 ContentVec 和谐波幅度条件。
                npy, retrieved_harmonics, _ = index.search_conditioned(npy)
                if retrieved_harmonics is not None:
                    harmonics = torch.from_numpy(retrieved_harmonics).unsqueeze(0).to(self.device)
            elif hasattr(index, "search_weighted"):
                # CAT 等推理侧方法可直接返回优化后的检索特征和权重。
                npy, _ = index.search_weighted(npy)
            else:
                score, ix = index.search(npy, k=8)
                weight = np.square(1 / score)
                weight /= weight.sum(axis=1, keepdims=True)
                npy = np.sum(index_vectors[ix] * np.expand_dims(weight, axis=2), axis=1)

            if PROTECT_DIMS is not None:
                # 受保护维度保留源特征值（即这些维不参与检索替换）
                src_npy = feats[0].cpu().numpy()
                if self.is_half:
                    src_npy = src_npy.astype("float32")
                npy[:, PROTECT_DIMS] = src_npy[:, PROTECT_DIMS]

            if self.is_half:
                npy = npy.astype("float16")
            feats = (
                torch.from_numpy(npy).unsqueeze(0).to(self.device) * index_rate
                + (1 - index_rate) * feats
            )

        # 内容特征 50Hz -> 10ms/帧 上采样模式：默认 nearest（与训练侧 np.repeat 一致）。
        # RVC_FEAT_UPSAMPLE=linear 用于 20ms 台阶的零训练探针。
        _up_mode = os.environ.get("RVC_FEAT_UPSAMPLE", "nearest")
        feats = F.interpolate(
            feats.permute(0, 2, 1), scale_factor=2, mode=_up_mode
        ).permute(0, 2, 1)
        if protect < 0.5 and pitch is not None and pitchf is not None:
            feats0 = F.interpolate(
                feats0.permute(0, 2, 1), scale_factor=2, mode=_up_mode
            ).permute(0, 2, 1)
        t1 = ttime()
        p_len = audio0.shape[0] // self.window
        if feats.shape[1] < p_len:
            p_len = feats.shape[1]
            if pitch is not None and pitchf is not None:
                pitch = pitch[:, :p_len]
                pitchf = pitchf[:, :p_len]
                if uv is not None:
                    uv = uv[:, :p_len]

        if protect < 0.5 and pitch is not None and pitchf is not None:
            voiced = ~uv if uv is not None else pitchf > 0
            pitchff = voiced.to(feats.dtype)
            pitchff[~voiced] = protect
            pitchff = pitchff.unsqueeze(-1)
            feats = feats * pitchff + feats0 * (1 - pitchff)
            feats = feats.to(feats0.dtype)
        if harmonics is not None:
            if harmonics.shape[1] != feats.shape[1]:
                harmonics = F.interpolate(
                    harmonics.transpose(1, 2), size=feats.shape[1], mode="linear"
                ).transpose(1, 2)
            harmonics = harmonics.to(device=feats.device, dtype=feats.dtype)
        p_len = torch.tensor([p_len], device=self.device).long()
        with torch.no_grad():
            hasp = pitch is not None and pitchf is not None
            if hasp:
                synthesized = run_cuda_graph(
                    net_g,
                    "rvc-synth-f0",
                    lambda phone, lengths, coarse, continuous, speaker, harmonic: net_g.infer(
                        phone, lengths, coarse, continuous, speaker,
                        uv=uv, harmonics=harmonic
                    )[0],
                    feats,
                    p_len,
                    pitch,
                    pitchf,
                    sid,
                    harmonics,
                )
            else:
                synthesized = run_cuda_graph(
                    net_g,
                    "rvc-synth-no-f0",
                    lambda phone, lengths, speaker: net_g.infer(
                        phone, lengths, speaker
                    )[0],
                    feats,
                    p_len,
                    sid,
                )
            audio1 = synthesized[0, 0].data.cpu().float().numpy()
            del hasp, synthesized
        del feats, p_len, padding_mask
        if torch.cuda.is_available() and not cuda_graph_enabled(self.device):
            torch.cuda.empty_cache()
        t2 = ttime()
        times[0] += t1 - t0
        times[2] += t2 - t1
        return audio1

    def pipeline(
        self,
        model,
        net_g,
        sid,
        audio,
        times,
        f0_up_key,
        f0_method,
        file_index,
        index_rate,
        if_f0,
        tgt_sr,
        resample_sr,
        rms_mix_rate,
        version,
        protect,
    ):
        if (
            file_index != ""
            and os.path.exists(file_index)
            and index_rate != 0
        ):
            try:
                # 索引按路径缓存：原先每条音频都重新 faiss.read_index，
                # 2.6 GB 的全帧索引每条读一遍要几十秒。
                cache_key = (file_index, os.path.getmtime(file_index))
                cached = _INDEX_CACHE.get(cache_key)
                if cached is None:
                    index = faiss.read_index(file_index)
                    index_vectors = index.reconstruct_n(0, index.ntotal)
                    if len(_INDEX_CACHE) >= 2:
                        _INDEX_CACHE.clear()
                    _INDEX_CACHE[cache_key] = (index, index_vectors)
                else:
                    index, index_vectors = cached
            except:
                traceback.print_exc()
                index = index_vectors = None
        else:
            index = index_vectors = None
        is_whisper = hasattr(model, "extract_features")
        # Keep F0 extraction and split-point selection on one shared path.
        # Whisper alone consumes the unfiltered waveform to match offline features.
        audio_f0 = signal.filtfilt(bh, ah, audio)
        audio_search = np.pad(audio_f0, (self.window // 2, self.window // 2), mode="reflect")
        opt_ts = []
        if audio_search.shape[0] > self.t_max:
            audio_sum = np.zeros_like(audio)
            for i in range(self.window):
                audio_sum += np.abs(audio_search[i : i - self.window])
            for t in range(self.t_center, audio.shape[0], self.t_center):
                opt_ts.append(
                    t
                    - self.t_query
                    + np.where(
                        audio_sum[t - self.t_query : t + self.t_query]
                        == audio_sum[t - self.t_query : t + self.t_query].min()
                    )[0][0]
                )
        s = 0
        audio_opt = []
        t = None
        t1 = ttime()
        audio_pad_f0 = np.pad(audio_f0, (self.t_pad, self.t_pad), mode="reflect")
        if is_whisper:
            audio_pad = audio
            pad_samples_tgt = 0
        else:
            audio_pad = audio_pad_f0
            pad_samples_tgt = self.t_pad_tgt
        p_len_f0 = audio_pad_f0.shape[0] // self.window
        sid = torch.tensor(sid, device=self.device).unsqueeze(0).long()
        pitch, pitchf, uv = None, None, None
        harmonics_full = None
        if if_f0 == 1:
            pitch, pitchf, uv = self.get_f0(
                audio_pad_f0,
                p_len_f0,
                f0_up_key,
                f0_method,
                return_uv=True,
            )
            pitch = pitch[:p_len_f0]
            pitchf = pitchf[:p_len_f0]
            uv = uv[:p_len_f0]
            pitchf = pitchf.astype(np.float32)
            pitch = torch.tensor(pitch, device=self.device).unsqueeze(0).long()
            pitchf = torch.tensor(pitchf, device=self.device).unsqueeze(0).float()
            uv = torch.tensor(uv, device=self.device).unsqueeze(0).bool()
            if self.singing_harmonics is not None:
                harmonics_full = self.singing_harmonics
                if harmonics_full.shape[1] != p_len_f0:
                    harmonics_full = F.interpolate(
                        harmonics_full.transpose(1, 2), size=p_len_f0, mode="linear"
                    ).transpose(1, 2)
        t2 = ttime()
        times[1] += t2 - t1
        for t in opt_ts:
            t = t // self.window * self.window
            if is_whisper and t <= s:
                continue
            segment_end = t if is_whisper else t + self.t_pad2 + self.window
            if is_whisper:
                pitch_start = (s + self.t_pad) // self.window
                pitch_end = (t + self.t_pad) // self.window
            else:
                pitch_start = s // self.window
                pitch_end = (t + self.t_pad2) // self.window
            if if_f0 == 1:
                segment = self.vc(
                    model,
                    net_g,
                    sid,
                    audio_pad[s:segment_end],
                    pitch[:, pitch_start:pitch_end],
                    pitchf[:, pitch_start:pitch_end],
                    times,
                    index,
                    index_vectors,
                    index_rate,
                    version,
                    protect,
                    uv[:, pitch_start:pitch_end],
                    harmonics_full[:, pitch_start:pitch_end] if harmonics_full is not None else None,
                )
            else:
                segment = self.vc(
                    model,
                    net_g,
                    sid,
                    audio_pad[s:segment_end],
                    None,
                    None,
                    times,
                    index,
                    index_vectors,
                    index_rate,
                    version,
                    protect,
                )
            audio_opt.append(segment[pad_samples_tgt:-pad_samples_tgt] if pad_samples_tgt else segment)
            s = t
        final_start = 0 if t is None else t
        if is_whisper:
            final_pitch_start = (final_start + self.t_pad) // self.window
            final_pitch_end = (audio.shape[0] + self.t_pad) // self.window
        else:
            final_pitch_start = final_start // self.window if t is not None else 0
            final_pitch_end = p_len_f0
        if if_f0 == 1:
            segment = self.vc(
                model,
                net_g,
                sid,
                audio_pad[final_start:],
                pitch[:, final_pitch_start:final_pitch_end],
                pitchf[:, final_pitch_start:final_pitch_end],
                times,
                index,
                index_vectors,
                index_rate,
                version,
                protect,
                uv[:, final_pitch_start:final_pitch_end],
                harmonics_full[:, final_pitch_start:final_pitch_end] if harmonics_full is not None else None,
            )
        else:
            segment = self.vc(
                model,
                net_g,
                sid,
                audio_pad[final_start:],
                None,
                None,
                times,
                index,
                index_vectors,
                index_rate,
                version,
                protect,
            )
        audio_opt.append(segment[pad_samples_tgt:-pad_samples_tgt] if pad_samples_tgt else segment)
        audio_opt = np.concatenate(audio_opt)
        if rms_mix_rate != 1:
            audio_rms = audio if is_whisper else audio_f0
            audio_opt = change_rms(audio_rms, 16000, audio_opt, tgt_sr, rms_mix_rate)
        if tgt_sr != resample_sr >= 16000:
            audio_opt = librosa.resample(
                audio_opt, orig_sr=tgt_sr, target_sr=resample_sr
            )
        audio_max = np.abs(audio_opt).max() / 0.99
        max_int16 = 32768
        if audio_max > 1:
            max_int16 /= audio_max
        audio_opt = (audio_opt * max_int16).astype(np.int16)
        del pitch, pitchf, sid
        if torch.cuda.is_available() and not cuda_graph_enabled(self.device):
            torch.cuda.empty_cache()
        return audio_opt
