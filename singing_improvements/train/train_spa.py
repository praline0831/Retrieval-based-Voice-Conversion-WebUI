import os
import logging
import warnings

warnings.filterwarnings(
    "ignore",
    message="`torch.nn.utils.weight_norm` is deprecated.*",
    category=FutureWarning,
)
warnings.filterwarnings(
    "ignore",
    message="`torch.cuda.amp.GradScaler.*is deprecated.*",
    category=FutureWarning,
)
warnings.filterwarnings(
    "ignore",
    message="`torch.cuda.amp.autocast.*is deprecated.*",
    category=FutureWarning,
)
warnings.filterwarnings(
    "ignore",
    message="Grad strides do not match bucket view strides.*",
    category=UserWarning,
)
logging.getLogger("matplotlib").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

import datetime

# Allow running this file directly (`python train/train.py`): the script
# directory shadows the repo-root `train` package and would make the import
# below resolve to this file itself (circular import).
import sys as _sys

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)
if _root not in _sys.path:
    _sys.path.insert(0, _root)
_sys.path[:] = [
    p for p in _sys.path if os.path.realpath(p or ".") != os.path.realpath(_here)
]

from train import utils

hps = utils.get_hparams()
os.environ["CUDA_VISIBLE_DEVICES"] = hps.gpus.replace("-", ",")
n_gpus = len(hps.gpus.split("-"))
from random import randint, shuffle

import torch

from configs.config import get_training_dtype
from i18n.i18n import I18nAuto

i18n = I18nAuto()

training_dtype = (
    torch.float32
    if os.environ.get("RVC_FORCE_FP32") == "1"
    else get_training_dtype()
)
training_is_half = training_dtype == torch.float16

from torch.cuda.amp import GradScaler, autocast

torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False
from time import sleep
from time import time as ttime

import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from infer.module import commons
from train.data_utils import (
    DistributedBucketSampler,
    TextAudioCollate,
    TextAudioCollateMultiNSFsid,
    TextAudioLoader,
    TextAudioLoaderMultiNSFsid,
)

if hps.version == "v1":
    from infer.module.models import MultiPeriodDiscriminator
    from infer.module.models import SynthesizerTrnMs256NSFsid as RVC_Model_f0
    from infer.module.models import (
        SynthesizerTrnMs256NSFsid_nono as RVC_Model_nof0,
    )
else:
    from infer.module.models import (
        SynthesizerTrnMs768NSFsid as RVC_Model_f0,
        SynthesizerTrnMs768NSFsid_nono as RVC_Model_nof0,
        MultiPeriodDiscriminatorV2 as MultiPeriodDiscriminator,
    )

from train.losses import (
    discriminator_loss,
    feature_loss,
    generator_loss,
    kl_loss,
)
from train.mel_processing import mel_spectrogram_torch, spec_to_mel_torch
from train.process_ckpt import savee
from train.ssim_loss import SSIMLoss

import numpy as np

# SPA-SVC (Interspeech 2024, arXiv:2406.05692) 循环变调增强开关。
# 说明：官方仓库只放了 README，没有训练代码；这里按论文原文 §2.1 的机制
# 在 RVC v2 上等价落地：变调 -> 生成器出带沙哑音频 -> 冻结 ContentVec 重提内容
# -> 用原音高还原 -> 1-SSIM(mel(还原), mel(原音频))。不做逐部件源码对照。
SPA_CYCLE = os.environ.get("RVC_SPA", "0") == "1"
SPA_LEGACY = os.environ.get(
    "RVC_SPA_LEGACY_SHIFT", os.environ.get("RVC_SPA_LEGACY", "0")
) == "1"
SPA_KEY_MIN = int(os.environ.get("RVC_SPA_KEY_MIN", "6"))
SPA_KEY_MAX = int(os.environ.get("RVC_SPA_KEY_MAX", "18"))
SPA_C_SSIM = float(os.environ.get("RVC_SPA_C_SSIM", "1.0"))
SPA_SKIP_PROB = float(os.environ.get("RVC_SPA_SKIP_PROB", "0"))
if not 0.0 <= SPA_SKIP_PROB <= 1.0:
    raise ValueError("RVC_SPA_SKIP_PROB must be in [0, 1]")
# Optional extra weight for original voiced frames at/above the high-pitch
# threshold.  Zero leaves the new valid-frame weighting unchanged.
SPA_C_HIGH = float(os.environ.get("RVC_SPA_C_HIGH", "0"))
SPA_ADV_WEIGHT = float(os.environ.get("RVC_SPA_ADV_WEIGHT", "1"))
SPA_FM_WEIGHT = float(os.environ.get("RVC_SPA_FM_WEIGHT", "1"))
if SPA_ADV_WEIGHT < 0 or SPA_FM_WEIGHT < 0:
    raise ValueError("SPA adversarial/FM weights must be non-negative")
SPA_HIGH_F0 = float(
    os.environ.get("RVC_SPA_HIGH_F0_MIN", os.environ.get("RVC_SPA_HIGH_F0", "700"))
)
SPA_VALID_F0_MIN = float(os.environ.get("RVC_SPA_VALID_F0_MIN", "50"))
SPA_VALID_F0_MAX = float(os.environ.get("RVC_SPA_VALID_F0_MAX", "1000"))
SPA_MIN_VALID_RATIO = float(os.environ.get("RVC_SPA_MIN_VALID_RATIO", "0.95"))
SPA_MAX_ATTEMPTS = int(os.environ.get("RVC_SPA_MAX_ATTEMPTS", "4"))
SPA_RESAMPLE_BACKEND = os.environ.get(
    "RVC_SPA_RESAMPLE", os.environ.get("RVC_SPA_RESAMPLE_BACKEND", "torchaudio")
)

# 直接高音帧 mel 加权，独立于 SPA 循环开关。权重 0 保持原 L1 数值路径。
MEL_HIGH_F0_MIN = float(os.environ.get("RVC_MEL_HIGH_F0_MIN", "700"))
MEL_HIGH_WEIGHT = float(os.environ.get("RVC_MEL_HIGH_WEIGHT", "0"))
if MEL_HIGH_F0_MIN <= 0 or MEL_HIGH_WEIGHT < 0:
    raise ValueError("RVC_MEL_HIGH_F0_MIN must be positive and RVC_MEL_HIGH_WEIGHT non-negative")

global_step = 0


def direct_shift_mel_loss(y_mel, y_hat_mel, pitchf, ids_slice, c_mel):
    """Return raw/weighted mel losses, c_mel-scaled loss and high-frame ratio.

    The default weight-zero branch deliberately uses the original F.l1_loss so
    existing checkpoints keep their exact numerical behavior.  Enabled direct
    weighting requires batch size 1 and slices pitchf at the generator's own
    random offsets, using exactly the same frames as y_mel.
    """
    if MEL_HIGH_WEIGHT == 0:
        return None, None, F.l1_loss(y_mel, y_hat_mel) * c_mel, None
    if y_mel.dim() != 3 or y_hat_mel.dim() != 3 or y_mel.size(0) != 1:
        raise AssertionError("Direct mel weighting requires rank-3 mel tensors with batch=1")
    if pitchf.dim() != 2 or pitchf.size(0) != 1 or ids_slice.numel() != 1:
        raise AssertionError("Direct mel weighting requires pitchf [1,T] and one ids_slice")
    if y_hat_mel.size(0) != y_mel.size(0) or y_hat_mel.size(1) != y_mel.size(1):
        raise AssertionError("Target and predicted mel batch/frequency dimensions differ")
    if y_hat_mel.size(2) < y_mel.size(2):
        raise AssertionError("Predicted mel is shorter than the target mel segment")
    y_hat_mel = y_hat_mel[..., :y_mel.size(2)]
    pitchf_cut = commons.slice_segments2(pitchf, ids_slice, y_mel.size(2))
    if pitchf_cut.shape != (1, y_mel.size(2)):
        raise AssertionError("Sliced pitchf must match the target mel frame dimension")

    high = (pitchf_cut > 0) & (pitchf_cut >= MEL_HIGH_F0_MIN)
    frame_weight = 1.0 + MEL_HIGH_WEIGHT * high.to(dtype=y_mel.dtype)
    error = (y_mel.float() - y_hat_mel.float()).abs()
    unweighted = error.mean()
    # Normalize by both frames and mel bins so c_mel keeps its original scale.
    weighted = (error * frame_weight.unsqueeze(1)).sum() / (
        frame_weight.sum() * y_mel.size(1)
    )
    return unweighted, weighted, weighted * c_mel, high.to(y_mel.dtype).mean()


class EpochRecorder:
    def __init__(self):
        self.last_time = ttime()

    def record(self):
        now_time = ttime()
        elapsed_time = now_time - self.last_time
        self.last_time = now_time
        elapsed_time_str = str(datetime.timedelta(seconds=elapsed_time))
        current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return f"[{current_time}] | ({elapsed_time_str})"


def load_pretrained_generator(model, path):
    target = model.module if hasattr(model, "module") else model
    checkpoint = torch.load(path, map_location="cpu")
    saved_state = checkpoint.get("model", checkpoint.get("weight"))
    if saved_state is None:
        raise ValueError("Pretrained checkpoint must contain 'model' or 'weight'")
    current_state = target.state_dict()
    embedding_key = "emb_g.weight"
    if embedding_key in saved_state and embedding_key in current_state:
        saved_embedding = saved_state[embedding_key]
        current_embedding = current_state[embedding_key]
        if saved_embedding.shape != current_embedding.shape:
            compatible = (
                saved_embedding.dim() == current_embedding.dim()
                and saved_embedding.shape[1:] == current_embedding.shape[1:]
            )
            if compatible:
                expanded = current_embedding.clone()
                rows = min(saved_embedding.shape[0], current_embedding.shape[0])
                expanded[:rows].copy_(saved_embedding[:rows])
                saved_state[embedding_key] = expanded
    compatible_state = {}
    skipped_keys = []
    l_linear_key = "dec.m_source.l_linear.weight"
    l_linear_expanded = False
    if (
        l_linear_key in saved_state
        and l_linear_key in current_state
        and saved_state[l_linear_key].shape[0] == current_state[l_linear_key].shape[0]
        and saved_state[l_linear_key].shape[1] < current_state[l_linear_key].shape[1]
    ):
        expanded = torch.zeros_like(current_state[l_linear_key])
        old_harmonics = saved_state[l_linear_key].shape[1]
        expanded[:, :old_harmonics] = saved_state[l_linear_key]
        saved_state[l_linear_key] = expanded
        l_linear_expanded = True
    for key, tensor in saved_state.items():
        if key not in current_state:
            continue
        if tuple(tensor.shape) == tuple(current_state[key].shape):
            compatible_state[key] = tensor
        else:
            skipped_keys.append(
                "%s: %s -> %s"
                % (key, tuple(tensor.shape), tuple(current_state[key].shape))
            )

    # Inference checkpoints intentionally omit the training-only posterior
    # encoder (enc_q).  Fill only those missing weights from a training
    # checkpoint; never overwrite the target model's inference weights.
    missing_posterior = [
        key for key in current_state
        if key.startswith("enc_q.") and key not in compatible_state
    ]
    posterior_loaded = 0
    posterior_fallback = os.environ.get(
        "RVC_SPA_PRETRAIN_Q", "assets/pretrained_v2/f0G48k.pth"
    )
    if missing_posterior and posterior_fallback and os.path.isfile(posterior_fallback):
        fallback = torch.load(posterior_fallback, map_location="cpu")
        fallback_state = fallback.get("model", fallback.get("weight", {}))
        for key in missing_posterior:
            tensor = fallback_state.get(key)
            if tensor is not None and tuple(tensor.shape) == tuple(current_state[key].shape):
                compatible_state[key] = tensor
                posterior_loaded += 1
        logger.info(
            "从训练底模补充 posterior 编码器：%d/%d 项 (%s)",
            posterior_loaded, len(missing_posterior), posterior_fallback,
        )
    target.load_state_dict(compatible_state, strict=False)
    if l_linear_expanded:
        logger.info("已将旧谐波权重扩展到新的谐波数，新增谐波权重初始化为 0")
    if skipped_keys:
        logger.info("跳过形状不兼容的预训练权重：%s", ", ".join(skipped_keys))
    return "加载 %d 项，跳过 %d 项" % (
        len(compatible_state),
        len(skipped_keys),
    )


def main():
    n_gpus = torch.cuda.device_count()
    single_cuda = torch.cuda.is_available() and n_gpus == 1

    if n_gpus < 1:
        # patch to unblock people without gpus. there is probably a better way.
        print(i18n("未检测到可用显卡，将使用CPU训练，耗时可能较长"))
        n_gpus = 1
    logger = utils.get_logger(hps.model_dir)
    logger.info(i18n("训练设备规则选择的精度：%s"), training_dtype)
    logger.info(
        "直接高音帧 mel 加权：weight=%.3f, high_f0_min=%.1f Hz",
        MEL_HIGH_WEIGHT,
        MEL_HIGH_F0_MIN,
    )
    if single_cuda:
        run(0, 1, hps, logger, False)
        return
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(randint(20000, 55555))
    children = []
    for i in range(n_gpus):
        subproc = mp.Process(
            target=run,
            args=(i, n_gpus, hps, logger, True),
        )
        children.append(subproc)
        subproc.start()

    for i in range(n_gpus):
        children[i].join()


def run(rank, n_gpus, hps, logger, use_ddp):
    global global_step
    if rank == 0:
        # logger = utils.get_logger(hps.model_dir)
        logger.info(hps)
        # utils.check_git_hash(hps.model_dir)
        writer = SummaryWriter(log_dir=hps.model_dir)
        writer_eval = SummaryWriter(log_dir=os.path.join(hps.model_dir, "eval"))

    if use_ddp:
        dist.init_process_group(
            backend="gloo", init_method="env://?use_libuv=False", world_size=n_gpus, rank=rank
        )
    torch.manual_seed(hps.train.seed)
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)

    if hps.if_f0 == 1:
        train_dataset = TextAudioLoaderMultiNSFsid(hps.data.training_files, hps.data)
    else:
        train_dataset = TextAudioLoader(hps.data.training_files, hps.data)
    _bucket_env = os.environ.get("RVC_BUCKETS")
    boundaries = [int(x) for x in _bucket_env.split(",")] if _bucket_env else [100, 200, 300, 400, 500, 600, 700, 800, 900]
    train_sampler = DistributedBucketSampler(
        train_dataset,
        hps.train.batch_size * n_gpus,
        boundaries,  # 16s
        num_replicas=n_gpus,
        rank=rank,
        shuffle=True,
    )
    # It is possible that dataloader's workers are out of shared memory. Please try to raise your shared memory limit.
    # num_workers=8 -> num_workers=4
    if hps.if_f0 == 1:
        collate_fn = TextAudioCollateMultiNSFsid()
    else:
        collate_fn = TextAudioCollate()
    num_workers = max(0, int(os.environ.get("RVC_NUM_WORKERS", "4")))
    train_loader = DataLoader(
        train_dataset,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=True,
        collate_fn=collate_fn,
        batch_sampler=train_sampler,
        persistent_workers=num_workers > 0,
        prefetch_factor=8 if num_workers > 0 else None,
    )
    if hps.if_f0 == 1:
        net_g = RVC_Model_f0(
            hps.data.filter_length // 2 + 1,
            hps.train.segment_size // hps.data.hop_length,
            **hps.model,
            is_half=training_is_half,
            sr=hps.sample_rate,
        )
    else:
        net_g = RVC_Model_nof0(
            hps.data.filter_length // 2 + 1,
            hps.train.segment_size // hps.data.hop_length,
            **hps.model,
            is_half=training_is_half,
        )
    if torch.cuda.is_available():
        net_g = net_g.cuda(rank)
    net_d = MultiPeriodDiscriminator(hps.model.use_spectral_norm)
    if torch.cuda.is_available():
        net_d = net_d.cuda(rank)

    # SPA 循环第二步要用冻结的 ContentVec 从变调音频重提内容特征。
    # 只在开启 SPA 时加载，避免影响原训练路径的显存与速度。
    spa_hubert = None
    spa_ssim = None
    if SPA_CYCLE:
        from infer.hubert import load_hubert_model

        # ContentVec 强制 fp32：论文侧提取是预训练冻结特征，半精度在线提取易溢出
        spa_hubert = load_hubert_model(rank, is_half=False).float()
        for p in spa_hubert.parameters():
            p.requires_grad = False
        spa_hubert.eval()
        spa_ssim = SSIMLoss().to(rank)
        if rank == 0:
            logger.info(
                "SPA 循环变调已开启：key=[%d,%d] 半音, c_ssim=%.3f, "
                "c_high=%.3f (f0>=%.1f), legacy=%s, resample=%s, "
                "valid_f0=[%.1f,%.1f], min_valid_ratio=%.3f, max_attempts=%d, "
                "skip_prob=%.2f, adv_weight=%.2f, fm_weight=%.2f, ContentVec 冻结"
                % (
                    SPA_KEY_MIN,
                    SPA_KEY_MAX,
                    SPA_C_SSIM,
                    SPA_C_HIGH,
                    SPA_HIGH_F0,
                    SPA_LEGACY,
                    SPA_RESAMPLE_BACKEND,
                    SPA_VALID_F0_MIN,
                    SPA_VALID_F0_MAX,
                    SPA_MIN_VALID_RATIO,
                    SPA_MAX_ATTEMPTS,
                    SPA_SKIP_PROB,
                    SPA_ADV_WEIGHT,
                    SPA_FM_WEIGHT,
                )
            )
    hps.spa_hubert = spa_hubert
    hps.spa_ssim = spa_ssim

    optim_g = torch.optim.AdamW(
        net_g.parameters(),
        hps.train.learning_rate,
        betas=hps.train.betas,
        eps=hps.train.eps,
    )
    optim_d = torch.optim.AdamW(
        net_d.parameters(),
        hps.train.learning_rate,
        betas=hps.train.betas,
        eps=hps.train.eps,
    )
    # net_g = DDP(net_g, device_ids=[rank], find_unused_parameters=True)
    # net_d = DDP(net_d, device_ids=[rank], find_unused_parameters=True)
    if use_ddp:
        if torch.cuda.is_available():
            net_g = DDP(net_g, device_ids=[rank])
            net_d = DDP(net_d, device_ids=[rank])
        else:
            net_g = DDP(net_g)
            net_d = DDP(net_d)

    resume_load_opt = int(os.environ.get("RVC_RESUME_LOAD_OPT", "1"))
    try:  # 如果能加载自动resume
        _, _, _, epoch_str = utils.load_checkpoint(
            utils.latest_checkpoint_path(hps.model_dir, "D_*.pth"), net_d, optim_d,
            load_opt=resume_load_opt,
        )  # D多半加载没事
        if rank == 0:
            logger.info(i18n("已恢复判别器检查点"))
        # _, _, _, epoch_str = utils.load_checkpoint(utils.latest_checkpoint_path(hps.model_dir, "G_*.pth"), net_g, optim_g,load_opt=0)
        _, _, _, epoch_str = utils.load_checkpoint(
            utils.latest_checkpoint_path(hps.model_dir, "G_*.pth"), net_g, optim_g,
            load_opt=resume_load_opt,
        )
        epoch_str += 1
        global_step = (epoch_str - 1) * len(train_loader)
        # epoch_str = 1
        # global_step = 0
    except Exception:  # 如果首次不能加载，加载pretrain
        # traceback.print_exc()
        epoch_str = 1
        global_step = 0
        if hps.pretrainG != "":
            if rank == 0:
                logger.info(i18n("已加载生成器预训练模型：%s") % hps.pretrainG)
            logger.info(load_pretrained_generator(net_g, hps.pretrainG))
        if hps.pretrainD != "":
            if rank == 0:
                logger.info(i18n("已加载判别器预训练模型：%s") % hps.pretrainD)
            if hasattr(net_d, "module"):
                logger.info(
                    net_d.module.load_state_dict(
                        torch.load(hps.pretrainD, map_location="cpu")["model"]
                    )
                )
            else:
                logger.info(
                    net_d.load_state_dict(
                        torch.load(hps.pretrainD, map_location="cpu")["model"]
                    )
                )

    scheduler_g = torch.optim.lr_scheduler.ExponentialLR(
        optim_g, gamma=hps.train.lr_decay,
        last_epoch=epoch_str - 2 if resume_load_opt else -1,
    )
    scheduler_d = torch.optim.lr_scheduler.ExponentialLR(
        optim_d, gamma=hps.train.lr_decay,
        last_epoch=epoch_str - 2 if resume_load_opt else -1,
    )
    override_lr = os.environ.get("RVC_LEARNING_RATE")
    if override_lr:
        override_lr = float(override_lr)
        for optimizer, scheduler in (
            (optim_g, scheduler_g), (optim_d, scheduler_d)
        ):
            for group in optimizer.param_groups:
                group["lr"] = override_lr
                group["initial_lr"] = override_lr
            scheduler.base_lrs = [override_lr]

    scaler = GradScaler(enabled=training_is_half)
    warmup_epochs = max(0, int(os.environ.get("RVC_WARMUP_EPOCHS", "0")))
    hps.warmup_steps = warmup_epochs * len(train_loader)
    hps.warmup_start_lr = float(os.environ.get("RVC_WARMUP_START_LR", "1e-6"))
    hps.base_learning_rate = float(override_lr or hps.train.learning_rate)
    hps.grad_clip = float(os.environ["RVC_GRAD_CLIP"]) if os.environ.get("RVC_GRAD_CLIP") else None

    cache = []
    for epoch in range(epoch_str, hps.train.epochs + 1):
        if rank == 0:
            train_and_evaluate(
                rank,
                epoch,
                hps,
                [net_g, net_d],
                [optim_g, optim_d],
                [scheduler_g, scheduler_d],
                scaler,
                [train_loader, None],
                logger,
                [writer, writer_eval],
                cache,
            )
        else:
            train_and_evaluate(
                rank,
                epoch,
                hps,
                [net_g, net_d],
                [optim_g, optim_d],
                [scheduler_g, scheduler_d],
                scaler,
                [train_loader, None],
                None,
                None,
                cache,
            )
        if global_step > hps.warmup_steps:
            scheduler_g.step()
            scheduler_d.step()


def _empty_spa_stats():
    return {
        "samples": 0,
        "active": 0,
        "inactive": 0,
        "retry_samples": 0,
        "attempts": 0,
        "valid_ratio_sum": 0.0,
        "min_valid_ratio": None,
        "key_abs_sum": 0,
        "high_frames": 0,
        "voiced_frames": 0,
        "steps": 0,
        "skipped_steps": 0,
    }


def _merge_spa_stats(total, batch):
    total["samples"] += batch["samples"]
    total["active"] += batch["active"]
    total["inactive"] += batch["inactive"]
    total["retry_samples"] += batch["retry_samples"]
    total["attempts"] += sum(batch["attempts"])
    ratios = [value for value in batch["valid_ratios"] if value is not None]
    if ratios:
        total["valid_ratio_sum"] += float(sum(ratios))
        batch_min = float(min(ratios))
        if total["min_valid_ratio"] is None:
            total["min_valid_ratio"] = batch_min
        else:
            total["min_valid_ratio"] = min(total["min_valid_ratio"], batch_min)
    total["key_abs_sum"] += sum(abs(value) for value in batch["keys"])


def _format_spa_stats(stats):
    count = max(1, stats["samples"])
    ratio_count = max(1, stats["samples"])
    return (
        "samples=%d active=%d inactive=%d retry_samples=%d "
        "attempts/sample=%.3f min_valid_ratio=%s mean_best_valid_ratio=%.4f "
        "mean_abs_key=%.3f high_voiced_ratio=%.4f steps=%d skipped_steps=%d"
        % (
            stats["samples"],
            stats["active"],
            stats["inactive"],
            stats["retry_samples"],
            stats["attempts"] / count,
            "n/a"
            if stats["min_valid_ratio"] is None
            else "%.4f" % stats["min_valid_ratio"],
            stats["valid_ratio_sum"] / ratio_count,
            stats["key_abs_sum"] / count,
            stats["high_frames"] / max(1, stats["voiced_frames"]),
            stats["steps"],
            stats["skipped_steps"],
        )
    )


def train_and_evaluate(
    rank, epoch, hps, nets, optims, schedulers, scaler, loaders, logger, writers, cache
):
    net_g, net_d = nets
    optim_g, optim_d = optims
    train_loader, eval_loader = loaders
    if writers is not None:
        writer, writer_eval = writers

    train_loader.batch_sampler.set_epoch(epoch)
    global global_step
    warmup_steps = int(getattr(hps, "warmup_steps", 0))
    warmup_start_lr = float(getattr(hps, "warmup_start_lr", 1e-6))
    base_lr = float(getattr(hps, "base_learning_rate", hps.train.learning_rate))
    grad_clip = getattr(hps, "grad_clip", None)

    net_g.train()
    net_d.train()

    # Prepare data iterator
    if hps.if_cache_data_in_gpu == True:
        # Use Cache
        data_iterator = cache
        if cache == []:
            # Make new cache
            for batch_idx, info in enumerate(train_loader):
                # Unpack
                if hps.if_f0 == 1:
                    (
                        phone,
                        phone_lengths,
                        pitch,
                        pitchf,
                        uv,
                        harmonics,
                        spec,
                        spec_lengths,
                        wave,
                        wave_lengths,
                        sid,
                    ) = info
                else:
                    (
                        phone,
                        phone_lengths,
                        spec,
                        spec_lengths,
                        wave,
                        wave_lengths,
                        sid,
                    ) = info
                # Load on CUDA
                if torch.cuda.is_available():
                    phone = phone.cuda(rank, non_blocking=True)
                    phone_lengths = phone_lengths.cuda(rank, non_blocking=True)
                    if hps.if_f0 == 1:
                        pitch = pitch.cuda(rank, non_blocking=True)
                        pitchf = pitchf.cuda(rank, non_blocking=True)
                        uv = uv.cuda(rank, non_blocking=True)
                        harmonics = harmonics.cuda(rank, non_blocking=True)
                    sid = sid.cuda(rank, non_blocking=True)
                    spec = spec.cuda(rank, non_blocking=True)
                    spec_lengths = spec_lengths.cuda(rank, non_blocking=True)
                    wave = wave.cuda(rank, non_blocking=True)
                    wave_lengths = wave_lengths.cuda(rank, non_blocking=True)
                # Cache on list
                if hps.if_f0 == 1:
                    cache.append(
                        (
                            batch_idx,
                            (
                                phone,
                                phone_lengths,
                                pitch,
                                pitchf,
                                uv,
                                harmonics,
                                spec,
                                spec_lengths,
                                wave,
                                wave_lengths,
                                sid,
                            ),
                        )
                    )
                else:
                    cache.append(
                        (
                            batch_idx,
                            (
                                phone,
                                phone_lengths,
                                spec,
                                spec_lengths,
                                wave,
                                wave_lengths,
                                sid,
                            ),
                        )
                    )
        else:
            # Load shuffled cache
            shuffle(cache)
    else:
        # Loader
        data_iterator = enumerate(train_loader)

    # Run steps
    rng = np.random.default_rng(hps.train.seed + 12345)  # legacy SPA 变调 key 随机源
    spa_epoch_stats = _empty_spa_stats()
    epoch_recorder = EpochRecorder()
    for batch_idx, info in data_iterator:
        if warmup_steps > 0:
            if global_step < warmup_steps:
                lr = warmup_start_lr + (base_lr - warmup_start_lr) * global_step / warmup_steps
            else:
                lr = base_lr
            for optimizer in (optim_g, optim_d):
                for group in optimizer.param_groups:
                    group["lr"] = lr
        # Data
        ## Unpack
        if hps.if_f0 == 1:
            (
                phone,
                phone_lengths,
                pitch,
                pitchf,
                uv,
                harmonics,
                spec,
                spec_lengths,
                wave,
                wave_lengths,
                sid,
            ) = info
        else:
            phone, phone_lengths, spec, spec_lengths, wave, wave_lengths, sid = info
        ## Load on CUDA
        if (hps.if_cache_data_in_gpu == False) and torch.cuda.is_available():
            phone = phone.cuda(rank, non_blocking=True)
            phone_lengths = phone_lengths.cuda(rank, non_blocking=True)
            if hps.if_f0 == 1:
                pitch = pitch.cuda(rank, non_blocking=True)
                pitchf = pitchf.cuda(rank, non_blocking=True)
                uv = uv.cuda(rank, non_blocking=True)
                harmonics = harmonics.cuda(rank, non_blocking=True)
            sid = sid.cuda(rank, non_blocking=True)
            spec = spec.cuda(rank, non_blocking=True)
            spec_lengths = spec_lengths.cuda(rank, non_blocking=True)
            wave = wave.cuda(rank, non_blocking=True)
            # wave_lengths = wave_lengths.cuda(rank, non_blocking=True)

        # Calculate
        with autocast(enabled=training_is_half):
            if hps.if_f0 == 1:
                (
                    y_hat,
                    ids_slice,
                    x_mask,
                    z_mask,
                    (z, z_p, m_p, logs_p, m_q, logs_q),
                ) = net_g(phone, phone_lengths, pitch, pitchf, spec, spec_lengths, sid,
                          uv=uv, harmonics=harmonics)
            else:
                (
                    y_hat,
                    ids_slice,
                    x_mask,
                    z_mask,
                    (z, z_p, m_p, logs_p, m_q, logs_q),
                ) = net_g(phone, phone_lengths, spec, spec_lengths, sid)
            mel = spec_to_mel_torch(
                spec,
                hps.data.filter_length,
                hps.data.n_mel_channels,
                hps.data.sampling_rate,
                hps.data.mel_fmin,
                hps.data.mel_fmax,
            )
            y_mel = commons.slice_segments(
                mel, ids_slice, hps.train.segment_size // hps.data.hop_length
            )
            with autocast(enabled=False):
                y_hat_mel = mel_spectrogram_torch(
                    y_hat.float().squeeze(1),
                    hps.data.filter_length,
                    hps.data.n_mel_channels,
                    hps.data.sampling_rate,
                    hps.data.hop_length,
                    hps.data.win_length,
                    hps.data.mel_fmin,
                    hps.data.mel_fmax,
                )
            y_hat_mel = y_hat_mel[..., : y_mel.size(-1)]
            if training_is_half:
                y_hat_mel = y_hat_mel.half()
            wave = commons.slice_segments(
                wave, ids_slice * hps.data.hop_length, hps.train.segment_size
            )  # slice

            # Discriminator
            y_d_hat_r, y_d_hat_g, _, _ = net_d(wave, y_hat.detach())
            with autocast(enabled=False):
                loss_disc, losses_disc_r, losses_disc_g = discriminator_loss(
                    y_d_hat_r, y_d_hat_g
                )
        if not torch.isfinite(loss_disc):
            raise RuntimeError(
                "Non-finite discriminator loss at epoch %s step %s: %s"
                % (epoch, global_step, loss_disc.item())
            )
        optim_d.zero_grad()
        scaler.scale(loss_disc).backward()
        scaler.unscale_(optim_d)
        grad_norm_d = commons.clip_grad_value_(net_d.parameters(), grad_clip)
        scaler.step(optim_d)

        with autocast(enabled=training_is_half):
            # Generator
            y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = net_d(wave, y_hat)
            with autocast(enabled=False):
                if hps.if_f0 == 1:
                    loss_mel_raw, loss_mel_weighted, loss_mel, high_frame_ratio = (
                        direct_shift_mel_loss(
                            y_mel, y_hat_mel, pitchf, ids_slice, hps.train.c_mel
                        )
                    )
                else:
                    loss_mel_raw = loss_mel_weighted = None
                    high_frame_ratio = None
                    loss_mel = F.l1_loss(y_mel, y_hat_mel) * hps.train.c_mel
                loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * hps.train.c_kl
                loss_fm = feature_loss(fmap_r, fmap_g)
                loss_gen, losses_gen = generator_loss(y_d_hat_g)
                loss_gen_all = (
                    SPA_ADV_WEIGHT * loss_gen
                    + SPA_FM_WEIGHT * loss_fm
                    + loss_mel
                    + loss_kl
                )

        # SPA 循环变调（论文 §2.1）：原音高 -> 逐样本合法变调 -> 生成器出带沙哑音频
        # -> 冻结 ContentVec 从变调音频重提内容 -> 用原音高还原 -> 加权 1-SSIM。
        # 默认路径拒绝越界候选，最多尝试 4 次；无合法候选的样本权重为 0。
        loss_ssim = torch.zeros((), device=wave.device)
        spa_run = SPA_CYCLE
        if SPA_CYCLE:
            spa_epoch_stats["steps"] += 1
            draw = (
                (int(global_step) + 1) * 1103515245
                + int(hps.train.seed) * 12345
                + int(rank) * 7919
            ) & 0x7FFFFFFF
            spa_run = draw % 10000 >= int(SPA_SKIP_PROB * 10000)
            if not spa_run:
                spa_epoch_stats["skipped_steps"] += 1
        if spa_run:
            seg_frames = hps.train.segment_size // hps.data.hop_length
            with torch.no_grad():
                g_spa = (
                    net_g.module.emb_g(sid).unsqueeze(-1)
                    if hasattr(net_g, "module")
                    else net_g.emb_g(sid).unsqueeze(-1)
                )
            pitchf_cut = commons.slice_segments2(pitchf, ids_slice, seg_frames)
            pitch_cut = commons.slice_segments2(pitch, ids_slice, seg_frames)

            if SPA_LEGACY:
                # Compatibility mode: one batch-wide key, no legality rejection,
                # linear content resampling, and unweighted SSIM.
                key = int(rng.choice([-1, 1]) * rng.integers(SPA_KEY_MIN, SPA_KEY_MAX + 1))
                shift_keys = torch.full(
                    (pitchf_cut.size(0),), key, dtype=torch.long, device=pitchf_cut.device
                )
                sample_weight = None
                frame_weight = None
                spa_batch_stats = {
                    "samples": pitchf_cut.size(0),
                    "active": pitchf_cut.size(0),
                    "inactive": 0,
                    "retry_samples": 0,
                    "attempts": [1] * pitchf_cut.size(0),
                    "valid_ratios": [None] * pitchf_cut.size(0),
                    "keys": [key] * pitchf_cut.size(0),
                }
            else:
                # Stable per-sample stream: independent of batch order, global
                # RNG state, and DataLoader worker RNG; global_step allows new
                # shifts each step while remaining reproducible after resume.
                sample_seeds = (
                    (int(hps.train.seed) + 1) * 1000003
                    + int(rank) * 104729
                    + sid.long() * 9176
                    + int(global_step) * 7919
                ) % (2**32)
                shift_keys, sample_weight, spa_batch_stats = utils.spa_choose_shift_keys(
                    pitchf_cut,
                    key_min=SPA_KEY_MIN,
                    key_max=SPA_KEY_MAX,
                    f0_min=SPA_VALID_F0_MIN,
                    f0_max=SPA_VALID_F0_MAX,
                    min_valid_ratio=SPA_MIN_VALID_RATIO,
                    max_attempts=SPA_MAX_ATTEMPTS,
                    seed=sample_seeds,
                )
                voiced = pitchf_cut > 0
                high = voiced & (pitchf_cut >= SPA_HIGH_F0)
                frame_weight = voiced.to(pitchf_cut.dtype) * (
                    1.0 + SPA_C_HIGH * high.to(pitchf_cut.dtype)
                )
                spa_epoch_stats["high_frames"] += int(high.sum().item())
                spa_epoch_stats["voiced_frames"] += int(voiced.sum().item())

            factors = (2.0 ** (shift_keys.to(pitchf_cut.dtype) / 12.0))[:, None]
            pitchf_shift = pitchf_cut * factors
            # Continuous F0 is never clamped: legal shifted values stay exactly
            # multiplied, unvoiced values stay zero, and inactive samples keep
            # their original F0.  Only the integer token uses deployment range.
            if SPA_LEGACY:
                f0_min, f0_max = 50.0, 1100.0
                mel_min = 1127.0 * np.log(1 + f0_min / 700.0)
                mel_max = 1127.0 * np.log(1 + f0_max / 700.0)
                f0_mel = 1127.0 * torch.log(1 + pitchf_shift.float() / 700.0)
                pitch_shift_token = ((f0_mel - mel_min) * 254.0 / (mel_max - mel_min) + 1)
                pitch_shift_token = pitch_shift_token.clamp(1, 255).round().long()
                pitch_shift_token[pitchf_shift <= 0] = 1
            else:
                pitch_shift_token = utils.spa_quantize_f0(
                    pitchf_shift, f0_min=50.0, f0_max=1100.0
                )
            _merge_spa_stats(spa_epoch_stats, spa_batch_stats)

            dec_spa = net_g.module.dec if hasattr(net_g, "module") else net_g.dec
            enc_p_spa = net_g.module.enc_p if hasattr(net_g, "module") else net_g.enc_p
            flow_spa = net_g.module.flow if hasattr(net_g, "module") else net_g.flow

            with autocast(enabled=training_is_half):
                # 第一次：和第二次完全同一条部署路径 enc_p -> flow -> dec。
                # 内容用原始 phone（切到 segment），音高 token/连续 F0 一起变调。
                # 不再用 posterior z_slice（它带原音高、且部署时不存在，会污染 enc_q）。
                # phone 必须和 pitchf_cut/pitch_cut 取同一段（ids_slice 起点），
                # 不能取开头 36 帧：那会让内容和音高错位。
                phone_cut = commons.slice_segments(
                    phone.transpose(1, 2), ids_slice, seg_frames
                ).transpose(1, 2)
                phone_cut_len = phone_cut.new_full(
                    (phone_cut.size(0),), seg_frames, dtype=torch.long
                )
                m_s, logs_s, x_mask_s = enc_p_spa(phone_cut, pitch_shift_token, phone_cut_len)
                z_p_s = (m_s + torch.exp(logs_s) * torch.randn_like(m_s) * 0.66666) * x_mask_s
                z_pre = flow_spa(z_p_s, x_mask_s, g=g_spa, reverse=True)
                y_s = dec_spa(z_pre, pitchf_shift, g=g_spa)
                # 48k -> 16k 后由冻结 ContentVec 重提内容。默认 torchaudio
                # 抗混叠；legacy=1 保留旧 linear 插值。
                y_s16 = utils.spa_resample_content(
                    y_s.float(),
                    orig_sr=int(hps.data.sampling_rate),
                    target_sr=16000,
                    backend="linear" if SPA_LEGACY else SPA_RESAMPLE_BACKEND,
                ).squeeze(1)
                with autocast(enabled=False):
                    ssl_s = hps.spa_hubert(
                        input_values=y_s16, output_hidden_states=False, return_dict=True
                    ).last_hidden_state
                phone_s = ssl_s.repeat_interleave(2, dim=1)  # 50Hz -> 100Hz
                # ContentVec 卷积边界会少 1~2 帧，补到与 F0 相同的帧数，
                # 否则 NSF 声源与解码潜变量长度不等会在 dec 里相加失败。
                n_phone = pitch_cut.size(1)
                if phone_s.size(1) < n_phone:
                    pad = phone_s[:, -1:, :].expand(-1, n_phone - phone_s.size(1), -1)
                    phone_s = torch.cat([phone_s, pad], dim=1)
                else:
                    phone_s = phone_s[:, :n_phone, :]
                pitch_cut_s = pitch_cut[:, :n_phone]

                # 第二次：用原音高还原（推理路径 enc_p -> flow -> dec）
                m_p_s, logs_p_s, x_mask_s = enc_p_spa(phone_s, pitch_cut_s, phone_s.new_full(
                    (phone_s.size(0),), n_phone, dtype=torch.long
                ))
                z_p_s = (m_p_s + torch.exp(logs_p_s) * torch.randn_like(m_s) * 0.66666) * x_mask_s
                z_s = flow_spa(z_p_s, x_mask_s, g=g_spa, reverse=True)
                y_c = dec_spa(z_s, pitchf_cut, g=g_spa)

                with autocast(enabled=False):
                    y_c_mel = mel_spectrogram_torch(
                        y_c.float().squeeze(1),
                        hps.data.filter_length,
                        hps.data.n_mel_channels,
                        hps.data.sampling_rate,
                        hps.data.hop_length,
                        hps.data.win_length,
                        hps.data.mel_fmin,
                        hps.data.mel_fmax,
                    )
                    y_c_mel = y_c_mel[..., : y_mel.size(-1)]
                    # mel 张量是 [B, Freq, Frame]，SSIMLoss 要求 [B, T, n_mels]。
                    # 必须转置，否则在频率轴上开窗口，量错结构。
                    if SPA_LEGACY:
                        loss_ssim = hps.spa_ssim(
                            y_c_mel.float().transpose(1, 2),
                            y_mel.float().transpose(1, 2),
                        )
                    else:
                        loss_ssim = hps.spa_ssim(
                            y_c_mel.float().transpose(1, 2),
                            y_mel.float().transpose(1, 2),
                            sample_weight=sample_weight,
                            frame_weight=frame_weight,
                        )
                loss_gen_all = loss_gen_all + SPA_C_SSIM * loss_ssim


        if not torch.isfinite(loss_gen_all):
            raise RuntimeError(
                "Non-finite generator loss at epoch %s step %s: %s"
                % (epoch, global_step, loss_gen_all.item())
            )
        optim_g.zero_grad()
        scaler.scale(loss_gen_all).backward()
        scaler.unscale_(optim_g)
        grad_norm_g = commons.clip_grad_value_(net_g.parameters(), grad_clip)
        scaler.step(optim_g)
        scaler.update()

        if rank == 0:
            if global_step % hps.train.log_interval == 0:
                lr = optim_g.param_groups[0]["lr"]
                logger.info(
                    i18n("训练轮次：{} [{:.0f}%]").format(
                        epoch, 100.0 * batch_idx / len(train_loader)
                    )
                )
                # Amor For Tensorboard display
                if loss_mel > 75:
                    loss_mel = 75
                if loss_kl > 9:
                    loss_kl = 9

                logger.info([global_step, lr])
                logger.info(
                    f"loss_disc={loss_disc:.3f}, loss_gen={loss_gen:.3f}, loss_fm={loss_fm:.3f},loss_mel={loss_mel:.3f}, loss_kl={loss_kl:.3f}, loss_ssim={loss_ssim.item():.3f}"
                )
                if loss_mel_raw is not None:
                    logger.info(
                        "Direct mel: unweighted=%.6f, weighted=%.6f, high_frame_ratio=%.6f, high_weight=%.3f, high_f0_min=%.1f"
                        % (
                            loss_mel_raw.item(),
                            loss_mel_weighted.item(),
                            high_frame_ratio.item(),
                            MEL_HIGH_WEIGHT,
                            MEL_HIGH_F0_MIN,
                        )
                    )
                if SPA_CYCLE:
                    logger.info("SPA stats: %s", _format_spa_stats(spa_epoch_stats))
                scalar_dict = {
                    "loss/g/total": loss_gen_all,
                    "loss/d/total": loss_disc,
                    "learning_rate": lr,
                    "grad_norm_d": grad_norm_d,
                    "grad_norm_g": grad_norm_g,
                    "loss/g/ssim": loss_ssim,
                }
                scalar_dict.update(
                    {
                        "loss/g/fm": loss_fm,
                        "loss/g/mel": loss_mel,
                        "loss/g/kl": loss_kl,
                    }
                )
                if loss_mel_raw is not None:
                    scalar_dict.update(
                        {
                            "loss/g/mel_unweighted": loss_mel_raw,
                            "loss/g/mel_weighted": loss_mel_weighted,
                            "direct_shift/high_frame_ratio": high_frame_ratio,
                        }
                    )
                if SPA_CYCLE:
                    scalar_dict.update(
                        {
                            "spa/active_ratio": spa_epoch_stats["active"]
                            / max(1, spa_epoch_stats["samples"]),
                            "spa/inactive_ratio": spa_epoch_stats["inactive"]
                            / max(1, spa_epoch_stats["samples"]),
                            "spa/retry_ratio": spa_epoch_stats["retry_samples"]
                            / max(1, spa_epoch_stats["samples"]),
                            "spa/mean_attempts": spa_epoch_stats["attempts"]
                            / max(1, spa_epoch_stats["samples"]),
                            "spa/high_voiced_ratio": spa_epoch_stats["high_frames"]
                            / max(1, spa_epoch_stats["voiced_frames"]),
                            "spa/skip_ratio": spa_epoch_stats["skipped_steps"]
                            / max(1, spa_epoch_stats["steps"]),
                        }
                    )

                scalar_dict.update(
                    {"loss/g/{}".format(i): v for i, v in enumerate(losses_gen)}
                )
                scalar_dict.update(
                    {"loss/d_r/{}".format(i): v for i, v in enumerate(losses_disc_r)}
                )
                scalar_dict.update(
                    {"loss/d_g/{}".format(i): v for i, v in enumerate(losses_disc_g)}
                )
                image_dict = {
                    "slice/mel_org": utils.plot_spectrogram_to_numpy(
                        y_mel[0].data.cpu().numpy()
                    ),
                    "slice/mel_gen": utils.plot_spectrogram_to_numpy(
                        y_hat_mel[0].data.cpu().numpy()
                    ),
                    "all/mel": utils.plot_spectrogram_to_numpy(
                        mel[0].data.cpu().numpy()
                    ),
                }
                utils.summarize(
                    writer=writer,
                    global_step=global_step,
                    images=image_dict,
                    scalars=scalar_dict,
                )
        global_step += 1
    # /Run steps

    _save_epochs_env = os.environ.get("RVC_SAVE_EPOCHS", "").strip()
    if _save_epochs_env:
        _save_epochs = {int(x) for x in _save_epochs_env.split(",") if x.strip()}
        _should_save = epoch in _save_epochs
    else:
        _should_save = epoch % hps.save_every_epoch == 0
    if _should_save and rank == 0:
        if hps.if_latest == 0:
            utils.save_checkpoint(
                net_g,
                optim_g,
                hps.train.learning_rate,
                epoch,
                os.path.join(hps.model_dir, "G_{}.pth".format(global_step)),
            )
            utils.save_checkpoint(
                net_d,
                optim_d,
                hps.train.learning_rate,
                epoch,
                os.path.join(hps.model_dir, "D_{}.pth".format(global_step)),
            )
        else:
            utils.save_checkpoint(
                net_g,
                optim_g,
                hps.train.learning_rate,
                epoch,
                os.path.join(hps.model_dir, "G_{}.pth".format(2333333)),
            )
            utils.save_checkpoint(
                net_d,
                optim_d,
                hps.train.learning_rate,
                epoch,
                os.path.join(hps.model_dir, "D_{}.pth".format(2333333)),
            )
        if rank == 0 and hps.save_every_weights == "1":
            if hasattr(net_g, "module"):
                ckpt = net_g.module.state_dict()
            else:
                ckpt = net_g.state_dict()
            logger.info(
                i18n("正在保存检查点 %s_e%s：%s")
                % (
                    hps.name,
                    epoch,
                    savee(
                        ckpt,
                        hps.sample_rate,
                        hps.if_f0,
                        hps.name + "_e%s_s%s" % (epoch, global_step),
                        epoch,
                        hps.version,
                        hps,
                    ),
                )
            )

    if rank == 0:
        logger.info(i18n("====> 轮次：{} {}").format(epoch, epoch_recorder.record()))
        if SPA_CYCLE:
            logger.info("SPA epoch stats: %s", _format_spa_stats(spa_epoch_stats))
    if epoch >= hps.total_epoch and rank == 0:
        logger.info(i18n("训练已完成，正在保存最终模型"))

        if hasattr(net_g, "module"):
            ckpt = net_g.module.state_dict()
        else:
            ckpt = net_g.state_dict()
        logger.info(
            i18n("正在保存最终检查点：%s")
            % (
                savee(
                    ckpt, hps.sample_rate, hps.if_f0, hps.name, epoch, hps.version, hps
                )
            )
        )
        sleep(1)
        os._exit(0)


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("spawn")
    main()
