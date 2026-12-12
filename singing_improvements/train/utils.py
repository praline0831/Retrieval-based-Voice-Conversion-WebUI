import argparse
import glob
import json
import logging
import os
import subprocess
import sys
import shutil

import numpy as np
import torch
from scipy.io.wavfile import read
from tools.file_io import read_text

MATPLOTLIB_FLAG = False

logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)
logger = logging


def load_checkpoint_d(checkpoint_path, combd, sbd, optimizer=None, load_opt=1):
    assert os.path.isfile(checkpoint_path)
    checkpoint_dict = torch.load(checkpoint_path, map_location="cpu")

    ##################
    def go(model, bkey):
        saved_state_dict = checkpoint_dict[bkey]
        if hasattr(model, "module"):
            state_dict = model.module.state_dict()
        else:
            state_dict = model.state_dict()
        new_state_dict = {}
        for k, v in state_dict.items():  # 模型需要的shape
            try:
                new_state_dict[k] = saved_state_dict[k]
                if saved_state_dict[k].shape != state_dict[k].shape:
                    logger.warning(
                        "shape-%s-mismatch. need: %s, get: %s",
                        k,
                        state_dict[k].shape,
                        saved_state_dict[k].shape,
                    )  #
                    raise KeyError
            except:
                # logger.info(traceback.format_exc())
                logger.info("%s is not in the checkpoint", k)  # pretrain缺失的
                new_state_dict[k] = v  # 模型自带的随机值
        if hasattr(model, "module"):
            model.module.load_state_dict(new_state_dict, strict=False)
        else:
            model.load_state_dict(new_state_dict, strict=False)
        return model

    go(combd, "combd")
    model = go(sbd, "sbd")
    #############
    logger.info("Loaded model weights")

    iteration = checkpoint_dict["iteration"]
    learning_rate = checkpoint_dict["learning_rate"]
    if (
        optimizer is not None and load_opt == 1
    ):  ###加载不了，如果是空的的话，重新初始化，可能还会影响lr时间表的更新，因此在train文件最外围catch
        #   try:
        optimizer.load_state_dict(checkpoint_dict["optimizer"])
    #   except:
    #     traceback.print_exc()
    logger.info("Loaded checkpoint '{}' (epoch {})".format(checkpoint_path, iteration))
    return model, optimizer, learning_rate, iteration


# def load_checkpoint(checkpoint_path, model, optimizer=None):
#   assert os.path.isfile(checkpoint_path)
#   checkpoint_dict = torch.load(checkpoint_path, map_location='cpu')
#   iteration = checkpoint_dict['iteration']
#   learning_rate = checkpoint_dict['learning_rate']
#   if optimizer is not None:
#     optimizer.load_state_dict(checkpoint_dict['optimizer'])
#   # print(1111)
#   saved_state_dict = checkpoint_dict['model']
#   # print(1111)
#
#   if hasattr(model, 'module'):
#     state_dict = model.module.state_dict()
#   else:
#     state_dict = model.state_dict()
#   new_state_dict= {}
#   for k, v in state_dict.items():
#     try:
#       new_state_dict[k] = saved_state_dict[k]
#     except:
#       logger.info("%s is not in the checkpoint" % k)
#       new_state_dict[k] = v
#   if hasattr(model, 'module'):
#     model.module.load_state_dict(new_state_dict)
#   else:
#     model.load_state_dict(new_state_dict)
#   logger.info("Loaded checkpoint '{}' (epoch {})" .format(
#     checkpoint_path, iteration))
#   return model, optimizer, learning_rate, iteration
def load_checkpoint(checkpoint_path, model, optimizer=None, load_opt=1):
    assert os.path.isfile(checkpoint_path)
    checkpoint_dict = torch.load(checkpoint_path, map_location="cpu")

    saved_state_dict = checkpoint_dict["model"]
    if hasattr(model, "module"):
        state_dict = model.module.state_dict()
    else:
        state_dict = model.state_dict()
    new_state_dict = {}
    embedding_resized = False
    missing_keys = False
    for k, v in state_dict.items():  # 模型需要的shape
        try:
            new_state_dict[k] = saved_state_dict[k]
            if saved_state_dict[k].shape != state_dict[k].shape:
                if (
                    k == "emb_g.weight"
                    and saved_state_dict[k].dim() == state_dict[k].dim()
                    and saved_state_dict[k].shape[1:] == state_dict[k].shape[1:]
                ):
                    new_state_dict[k] = v.clone()
                    rows = min(saved_state_dict[k].shape[0], state_dict[k].shape[0])
                    new_state_dict[k][:rows].copy_(saved_state_dict[k][:rows])
                    embedding_resized = True
                    continue
                logger.warning(
                    "shape-%s-mismatch|need-%s|get-%s",
                    k,
                    state_dict[k].shape,
                    saved_state_dict[k].shape,
                )  #
                raise KeyError
        except:
            # logger.info(traceback.format_exc())
            missing_keys = True
            logger.info("%s is not in the checkpoint", k)  # pretrain缺失的
            new_state_dict[k] = v  # 模型自带的随机值
    if hasattr(model, "module"):
        model.module.load_state_dict(new_state_dict, strict=False)
    else:
        model.load_state_dict(new_state_dict, strict=False)
    logger.info("Loaded model weights")

    iteration = checkpoint_dict["iteration"]
    learning_rate = checkpoint_dict["learning_rate"]
    if (
        optimizer is not None and load_opt == 1 and not embedding_resized and not missing_keys
    ):  ###加载不了，如果是空的的话，重新初始化，可能还会影响lr时间表的更新，因此在train文件最外围catch
        #   try:
        optimizer.load_state_dict(checkpoint_dict["optimizer"])
    #   except:
    #     traceback.print_exc()
    logger.info("Loaded checkpoint '{}' (epoch {})".format(checkpoint_path, iteration))
    return model, optimizer, learning_rate, iteration


def save_checkpoint(model, optimizer, learning_rate, iteration, checkpoint_path):
    logger.info(
        "Saving model and optimizer state at epoch {} to {}".format(
            iteration, checkpoint_path
        )
    )
    if hasattr(model, "module"):
        state_dict = model.module.state_dict()
    else:
        state_dict = model.state_dict()
    torch.save(
        {
            "model": state_dict,
            "iteration": iteration,
            "optimizer": optimizer.state_dict(),
            "learning_rate": learning_rate,
        },
        checkpoint_path,
    )


def save_checkpoint_d(combd, sbd, optimizer, learning_rate, iteration, checkpoint_path):
    logger.info(
        "Saving model and optimizer state at epoch {} to {}".format(
            iteration, checkpoint_path
        )
    )
    if hasattr(combd, "module"):
        state_dict_combd = combd.module.state_dict()
    else:
        state_dict_combd = combd.state_dict()
    if hasattr(sbd, "module"):
        state_dict_sbd = sbd.module.state_dict()
    else:
        state_dict_sbd = sbd.state_dict()
    torch.save(
        {
            "combd": state_dict_combd,
            "sbd": state_dict_sbd,
            "iteration": iteration,
            "optimizer": optimizer.state_dict(),
            "learning_rate": learning_rate,
        },
        checkpoint_path,
    )


def summarize(
    writer,
    global_step,
    scalars={},
    histograms={},
    images={},
    audios={},
    audio_sampling_rate=22050,
):
    for k, v in scalars.items():
        writer.add_scalar(k, v, global_step)
    for k, v in histograms.items():
        writer.add_histogram(k, v, global_step)
    for k, v in images.items():
        writer.add_image(k, v, global_step, dataformats="HWC")
    for k, v in audios.items():
        writer.add_audio(k, v, global_step, audio_sampling_rate)


def latest_checkpoint_path(dir_path, regex="G_*.pth"):
    f_list = glob.glob(os.path.join(dir_path, regex))
    f_list.sort(key=lambda f: int("".join(filter(str.isdigit, f))))
    x = f_list[-1]
    logger.debug(x)
    return x


def figure_to_rgb_array(fig):
    import numpy as np

    fig.canvas.draw()
    if hasattr(fig.canvas, "buffer_rgba"):
        return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    width, height = fig.canvas.get_width_height()
    return np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(
        height, width, 3
    )


def plot_spectrogram_to_numpy(spectrogram):
    global MATPLOTLIB_FLAG
    if not MATPLOTLIB_FLAG:
        import matplotlib

        matplotlib.use("Agg")
        MATPLOTLIB_FLAG = True
        mpl_logger = logging.getLogger("matplotlib")
        mpl_logger.setLevel(logging.WARNING)
    import matplotlib.pylab as plt

    fig, ax = plt.subplots(figsize=(10, 2))
    im = ax.imshow(spectrogram, aspect="auto", origin="lower", interpolation="none")
    plt.colorbar(im, ax=ax)
    plt.xlabel("Frames")
    plt.ylabel("Channels")
    plt.tight_layout()

    data = figure_to_rgb_array(fig)
    plt.close()
    return data


def plot_alignment_to_numpy(alignment, info=None):
    global MATPLOTLIB_FLAG
    if not MATPLOTLIB_FLAG:
        import matplotlib

        matplotlib.use("Agg")
        MATPLOTLIB_FLAG = True
        mpl_logger = logging.getLogger("matplotlib")
        mpl_logger.setLevel(logging.WARNING)
    import matplotlib.pylab as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(
        alignment.transpose(), aspect="auto", origin="lower", interpolation="none"
    )
    fig.colorbar(im, ax=ax)
    xlabel = "Decoder timestep"
    if info is not None:
        xlabel += "\n\n" + info
    plt.xlabel(xlabel)
    plt.ylabel("Encoder timestep")
    plt.tight_layout()

    data = figure_to_rgb_array(fig)
    plt.close()
    return data


def load_wav_to_torch(full_path):
    sampling_rate, data = read(full_path)
    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float32) / 32768.0
    return torch.FloatTensor(data.astype(np.float32)), sampling_rate


def spa_choose_shift_keys(
    f0,
    key_min=6,
    key_max=18,
    f0_min=50.0,
    f0_max=1000.0,
    min_valid_ratio=0.95,
    max_attempts=4,
    seed=None,
):
    """Choose one legal SPA semitone shift per sample.

    ``f0`` is ``[B, T]`` with zero denoting unvoiced frames.  A candidate is
    accepted when at least ``min_valid_ratio`` of its voiced frames remain in
    ``[f0_min, f0_max]``.  Samples without voiced frames, or without a legal
    candidate after at most four draws, get key/weight zero.  ``seed`` may be a
    scalar or a ``[B]`` tensor; training passes a stable per-sample seed so the
    result does not depend on batch order or the process-global RNG.
    """
    if f0.ndim != 2:
        raise ValueError("SPA f0 must have shape [B, T]")
    key_min, key_max = int(key_min), int(key_max)
    if key_min < 0 or key_max < key_min:
        raise ValueError("SPA key range must satisfy 0 <= key_min <= key_max")
    if not 0.0 < f0_min < f0_max:
        raise ValueError("SPA F0 range must satisfy 0 < f0_min < f0_max")
    if not 0.0 <= min_valid_ratio <= 1.0:
        raise ValueError("SPA min_valid_ratio must be in [0, 1]")
    max_attempts = int(max_attempts)
    if not 1 <= max_attempts <= 4:
        raise ValueError("SPA max_attempts must be in [1, 4]")

    f0_cpu = f0.detach().float().cpu().numpy()
    batch_size = f0_cpu.shape[0]
    if seed is None:
        import hashlib

        sample_seeds = [
            int.from_bytes(
                hashlib.sha256(np.ascontiguousarray(row).tobytes()).digest()[:4],
                "little",
            )
            for row in f0_cpu
        ]
    elif isinstance(seed, (int, np.integer)):
        # A scalar seed still gets mixed with sample content, making the
        # per-sample stream stable under batch permutation.
        import hashlib

        sample_seeds = [
            int(seed)
            ^ int.from_bytes(
                hashlib.sha256(np.ascontiguousarray(row).tobytes()).digest()[:4],
                "little",
            )
            for row in f0_cpu
        ]
    else:
        seed_tensor = torch.as_tensor(seed, device="cpu", dtype=torch.long).reshape(-1)
        if seed_tensor.numel() == 1:
            seed_tensor = seed_tensor.expand(batch_size)
        if seed_tensor.numel() != batch_size:
            raise ValueError("SPA seed must be scalar or contain one value per sample")
        sample_seeds = [int(value) & 0xFFFFFFFF for value in seed_tensor.tolist()]

    keys, weights, attempts_used, valid_ratios = [], [], [], []
    retry_count = 0
    for row, sample_seed in zip(f0_cpu, sample_seeds):
        rng = np.random.default_rng(sample_seed)
        voiced = row > 0
        n_voiced = int(voiced.sum())
        best_ratio = 0.0
        chosen_key = 0
        chosen_attempts = 0
        finite = bool(np.isfinite(row).all())
        if n_voiced and finite:
            for attempt in range(1, max_attempts + 1):
                magnitude = int(rng.integers(key_min, key_max + 1))
                direction = -1 if int(rng.integers(0, 2)) == 0 else 1
                candidate = direction * magnitude
                shifted = row * (2.0 ** (candidate / 12.0))
                legal = (~voiced) | ((shifted >= f0_min) & (shifted <= f0_max))
                ratio = float(legal[voiced].mean())
                best_ratio = max(best_ratio, ratio)
                chosen_attempts = attempt
                if ratio >= min_valid_ratio:
                    chosen_key = candidate
                    break
            if chosen_key != 0:
                if chosen_attempts > 1:
                    retry_count += 1
            else:
                chosen_key = 0
        keys.append(chosen_key)
        weights.append(1.0 if chosen_key != 0 else 0.0)
        attempts_used.append(chosen_attempts)
        valid_ratios.append(best_ratio)

    active = sum(weights)
    stats = {
        "samples": batch_size,
        "active": int(active),
        "inactive": int(batch_size - active),
        "retry_samples": int(retry_count),
        "attempts": attempts_used,
        "valid_ratios": valid_ratios,
        "keys": keys,
        "max_attempts": max_attempts,
        "min_valid_ratio": float(min(valid_ratios)) if valid_ratios else None,
        "mean_valid_ratio": float(np.mean(valid_ratios)) if valid_ratios else None,
    }
    return (
        torch.tensor(keys, dtype=torch.long, device=f0.device),
        torch.tensor(weights, dtype=f0.dtype, device=f0.device),
        stats,
    )


def spa_quantize_f0(f0, f0_min=50.0, f0_max=1100.0):
    """Match deployment's 1..255 mel-F0 tokens without modifying continuous F0."""
    if f0.ndim != 2:
        raise ValueError("SPA f0 must have shape [B, T]")
    if not 0.0 < f0_min < f0_max:
        raise ValueError("SPA quantization range must satisfy 0 < f0_min < f0_max")
    values = f0.float()
    mel_min = 1127.0 * np.log(1.0 + f0_min / 700.0)
    mel_max = 1127.0 * np.log(1.0 + f0_max / 700.0)
    f0_mel = 1127.0 * torch.log1p(values.clamp_min(0.0) / 700.0)
    tokens = (f0_mel - mel_min) * 254.0 / (mel_max - mel_min) + 1.0
    tokens = tokens.clamp(1, 255).round().long()
    return torch.where(values > 0, tokens, torch.ones_like(tokens))


def spa_resample_content(audio, orig_sr=48000, target_sr=16000, backend="torchaudio"):
    """Resample generated content, anti-aliased by default.

    ``backend='linear'`` intentionally preserves the old interpolate path for
    controlled comparisons.  The torchaudio backend is differentiable on both
    CPU and CUDA and suppresses energy above the target Nyquist frequency.
    """
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError("Resampling rates must be positive")
    if backend not in ("torchaudio", "linear"):
        raise ValueError("SPA resample backend must be 'torchaudio' or 'linear'")
    if orig_sr == target_sr:
        return audio
    if backend == "linear":
        output_length = audio.size(-1) * int(target_sr) // int(orig_sr)
        return torch.nn.functional.interpolate(
            audio.float(), size=output_length, mode="linear", align_corners=False
        ).to(dtype=audio.dtype)
    try:
        from torchaudio.functional import resample
    except ImportError as exc:
        raise RuntimeError(
            "SPA anti-aliased resampling requires torchaudio; use backend='linear' "
            "only for legacy comparisons"
        ) from exc
    return resample(audio, int(orig_sr), int(target_sr))


def load_filepaths_and_text(filename, split="|"):
    return [line.strip().split(split) for line in read_text(filename).splitlines()]


def get_hparams(init=True):
    """
    todo:
      结尾七人组：
        保存频率、总epoch                     done
        bs                                    done
        pretrainG、pretrainD                  done
        卡号：os.en["CUDA_VISIBLE_DEVICES"]   done
        if_latest                             done
      模型：if_f0                             done
      采样率：自动选择config                  done
      是否缓存数据集进GPU:if_cache_data_in_gpu done

      -m:
        自动决定training_files路径,改掉train_nsf_load_pretrain.py里的hps.data.training_files    done
      -c不要了
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-se",
        "--save_every_epoch",
        type=int,
        required=True,
        help="checkpoint save frequency (epoch)",
    )
    parser.add_argument(
        "-te", "--total_epoch", type=int, required=True, help="total_epoch"
    )
    parser.add_argument(
        "-pg", "--pretrainG", type=str, default="", help="Pretrained Generator path"
    )
    parser.add_argument(
        "-pd", "--pretrainD", type=str, default="", help="Pretrained Discriminator path"
    )
    parser.add_argument("-g", "--gpus", type=str, default="0", help="split by -")
    parser.add_argument(
        "-bs", "--batch_size", type=int, required=True, help="batch size"
    )
    parser.add_argument(
        "-e", "--experiment_dir", type=str, required=True, help="experiment dir"
    )  # -m
    parser.add_argument(
        "-sr", "--sample_rate", type=str, required=True, help="sample rate, 32k/40k/48k"
    )
    parser.add_argument(
        "-sw",
        "--save_every_weights",
        type=str,
        default="0",
        help="save the extracted model in weights directory when saving checkpoints",
    )
    parser.add_argument(
        "-v", "--version", type=str, required=True, help="model version"
    )
    parser.add_argument(
        "-f0",
        "--if_f0",
        type=int,
        required=True,
        help="use f0 as one of the inputs of the model, 1 or 0",
    )
    parser.add_argument(
        "-l",
        "--if_latest",
        type=int,
        required=True,
        help="if only save the latest G/D pth file, 1 or 0",
    )
    parser.add_argument(
        "-c",
        "--if_cache_data_in_gpu",
        type=int,
        required=True,
        help="if caching the dataset in GPU memory, 1 or 0",
    )

    args = parser.parse_args()
    name = args.experiment_dir
    experiment_dir = os.path.join("./logs", args.experiment_dir)

    config_save_path = os.path.join(experiment_dir, "config.json")
    config = json.loads(read_text(config_save_path))

    hparams = HParams(**config)
    hparams.model_dir = hparams.experiment_dir = experiment_dir
    hparams.save_every_epoch = args.save_every_epoch
    hparams.name = name
    hparams.total_epoch = args.total_epoch
    hparams.pretrainG = args.pretrainG
    hparams.pretrainD = args.pretrainD
    hparams.version = args.version
    hparams.gpus = args.gpus
    hparams.train.batch_size = args.batch_size
    hparams.sample_rate = args.sample_rate
    hparams.if_f0 = args.if_f0
    hparams.if_latest = args.if_latest
    hparams.save_every_weights = args.save_every_weights
    hparams.if_cache_data_in_gpu = args.if_cache_data_in_gpu
    hparams.data.training_files = "%s/filelist.txt" % experiment_dir
    return hparams


def get_hparams_from_dir(model_dir):
    config_save_path = os.path.join(model_dir, "config.json")
    config = json.loads(read_text(config_save_path))

    hparams = HParams(**config)
    hparams.model_dir = model_dir
    return hparams


def get_hparams_from_file(config_path):
    config = json.loads(read_text(config_path))

    hparams = HParams(**config)
    return hparams


def check_git_hash(model_dir):
    source_dir = os.path.dirname(os.path.realpath(__file__))
    if not os.path.exists(os.path.join(source_dir, ".git")):
        logger.warning(
            "{} is not a git repository, therefore hash value comparison will be ignored.".format(
                source_dir
            )
        )
        return

    cur_hash = subprocess.getoutput("git rev-parse HEAD")

    path = os.path.join(model_dir, "githash")
    if os.path.exists(path):
        saved_hash = read_text(path)
        if saved_hash != cur_hash:
            logger.warning(
                "git hash values are different. {}(saved) != {}(current)".format(
                    saved_hash[:8], cur_hash[:8]
                )
            )
    else:
        with open(path, "w", encoding="utf8") as f:
            f.write(cur_hash)


def get_logger(model_dir, filename="train.log"):
    global logger
    logger = logging.getLogger(os.path.basename(model_dir))
    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter("%(asctime)s\t%(name)s\t%(levelname)s\t%(message)s")
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    h = logging.FileHandler(os.path.join(model_dir, filename), encoding="utf8")
    h.setLevel(logging.DEBUG)
    h.setFormatter(formatter)
    logger.addHandler(h)
    return logger


class HParams:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            if type(v) == dict:
                v = HParams(**v)
            self[k] = v

    def keys(self):
        return self.__dict__.keys()

    def items(self):
        return self.__dict__.items()

    def values(self):
        return self.__dict__.values()

    def __len__(self):
        return len(self.__dict__)

    def __getitem__(self, key):
        return getattr(self, key)

    def __setitem__(self, key, value):
        return setattr(self, key, value)

    def __contains__(self, key):
        return key in self.__dict__

    def __repr__(self):
        return self.__dict__.__repr__()
