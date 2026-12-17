# Viola / EMA / Miku 音色 RVC 微调：Embedder 消融实验文档

> 2026-12-17。Viola 早期实验产物位于 `RVC/Applio/work/official_repro`，EMA 消融位于 `RVC/Applio/work/ema_ablation`，Miku 消融位于 `RVC/Applio/work/miku_ablation`；所有结果统一为 M4Singer data100（n=389 纯中文）GT 字符级 CER，SenseVoice 强制 zh。

## 1. 实验目标

用 viola（日语歌手，约 11 分钟训练音频）音色模型做中文歌曲转换（源为 M4Singer 四声部中文评测集），比较不同内容编码器（embedder）方案：

1. **baseline**：RVC 官方配置 + ContentVec 特征训练，ContentVec 全帧检索库
2. **zh**：Chinese-HuBERT 特征训练 + Chinese-HuBERT 全帧检索库
3. **jp+zh 拼接**：japanese-hubert-base(768) 与 chinese-hubert-base(768) 沿特征维拼接为 1536，`emb_phone` 输入维度改为 1536，训练与建库均用 1536 维拼接特征
4. **jp**：仅 Japanese-HuBERT 特征训练 + Japanese-HuBERT 检索库
5. **dualview**：不拼接；同一批音频各用 Chinese / Japanese 编码器前向一次，组成 266 条双视图训练数据训练**同一个 768 维模型**；检索库由两套特征（zh + jp）合并构建

同时先完成 **官方 vola 3.0 性能复现** 作为 sanity check。

## 2. 关键问题排查：数据错位（已修复并清理）

最初基于 `logs/viola_ts3/` 训练的模型 loss 正常但推理输出乱码（中文 CER≈100%），官方 vola3 在同管线为 36.5%。逐层排查确认：

- `logs/viola_ts3/1_16k_wavs/*.wav` 与原始 `assets/vol/1_薇欧拉训练音频_(Vocals).wav` 逐样本匹配（corr 0.99999），基于它提取的 ContentVec 特征和 rmvpe f0 也是自洽的；
- 但 `logs/viola_ts3/0_gt_wavs/*.wav`（48k 训练目标）与 `1_16k_wavs` 完全不是同一段音频（corr≈0，即使它们都摘自同一长音频的不同位置），f0/特征与 48k 目标错位 → 训练时 posterior 通路靠真实 mel 把 loss 压低，但 enc_p 先验映射学错，推理乱码。
- 已删除全部基于错位数据的产物：`logs/viola*`、`content_key_value/features/viola*`、`content_key_value/index/viola*`、`content_key_value/converted_viola*`、`content_key_value/eval_out/asr_cache100_viola*`、`assets/weights/viola*.pth`，以及旧 Applio 失败臂产物。保留原始音频与官方 vola3 模型。

## 3. 干净数据重建（`scripts/prep_official_repro.py`）

所有模态由同一切片派生，保证逐样本对齐：

1. 读取原始 44.1k 立体声 `assets/vol/1_薇欧拉训练音频_(Vocals).wav` → 单声道 → 48k 重采样 → 48Hz 5 阶高通；
2. Applio/RVC Slicer（threshold=-42, min_length=1500, min_interval=400, hop_size=15, max_sil_kept=500）去静音得到片段流；按 RVC `DistributedBucketSampler` 的默认长度边界（要求单条 ~1.5s–13.5s），把片段流首尾拼接后**等分为 133 段**（每段约 5s），全部落在有效 bucket 内；
3. 每段归一化后写 48k PCM16 wav，并对**同一份归一化 48k 音频**重采样写 16k PCM16 wav（48k↔16k corr=1.0）；
4. ContentVec 特征：`assets/hubert_base` 的 `last_hidden_state`（768，50Hz 帧，全数据集共 33383 帧，与 16k wav/特征帧数一致）；
5. f0：对同一切片 16k wav 跑 RMVPE（thred=0.03），uv 帧线性插值后生成 `2a_f0`（coarse 1–255）与 `2b-f0nsf`（连续 f0，Hz）；
6. 实验目录结构：`work/official_repro/exp_root/viola_repro_cv/{sliced_audios,1_16k_wavs,extracted,f0,f0_voiced,filelist.txt,config.json,model_info.json}`。

## 4. 官方配置复现（`scripts/run_train_official.sh` / `run_train_repro_arm.sh`）

配置对齐官方 `vola 3.0_e130_s17290.pth`：

- 架构/数据：v2、48k、f0=1；inter=192, hidden=192, filter=768, text_enc_hidden_dim=768, n_heads=2, n_layers=6, resblock=[3,7,11]/[[1,3,5]]×3, upsample_rates=[12,10,2,2], upsample_initial_channel=512, upsample_kernels=[24,20,4,4], gin_channels=256, spk_embed_dim=109；
- 训练：`batch_size=1`，133 切片 → 133 batch/epoch × 130 epoch = **17290 step**（与官方命名 `e130_s17290` 一致）；lr=1e-4, lr_decay=0.999875, betas=[0.8,0.99], eps=1e-9, c_mel=45, c_kl=1.0, segment_size=17280, seed=1234；**fp32**（关闭 Applio 默认 fp16）；底模 `assets/pretrained_v2/f0G48k.pth` / `f0D48k.pth`；
- Applio 训练代码两处必要补丁（`content_key_value/tmp/applio_repo/rvc/train/train.py`，备份 `.orig`）：
  1. 加载预训练 G 时，`emb_g.weight` 形状兼容则按行继承预训练 speaker0（与 RVC 原版 `load_pretrained_generator` 一致），不再强制用随机初始化覆盖全部行；
  2. （消融臂）通过生成不同的 `pretrainG` 文件处理 `emb_phone` 维度：zh/jp 臂用随机初始化 768 维 `emb_phone` 的 f0G48k 副本；jp+zh 臂用随机初始化 1536 维 `emb_phone` 的 f0G48k 副本；其余权重均继承底模。

## 5. 各消融臂实现

| 臂 | 特征 | 模型输入 | 检索库 | 训练数据 |
|---|---|---|---|---|
| `viola_repro_cv` | ContentVec 768 | 768→192 继承底模 `emb_phone` | ContentVec 全帧 flat（33383×768） | 133 切片 |
| `viola_repro_zh` | Chinese-HuBERT `last_hidden_state` 768 | 768→192，`emb_phone` 重置随机 | zh 全帧 flat（33383×768） | 133 切片 |
| `viola_repro_jp` | Japanese-HuBERT `last_hidden_state` 768 | 768→192，`emb_phone` 重置随机 | jp 全帧 flat（33383×768） | 133 切片 |
| `viola_repro_jpzh` | concat([jp 768, zh 768]) = 1536 | `text_enc_hidden_dim=1536`，`emb_phone=Linear(1536→192)` 随机；推理时在 RVC `SynthesizerTrnMs768NSFsid` 加载后替换该层为 Linear(1536→192) 并灌权重 | jp+zh 拼接全帧 flat（33383×1536） | 133 切片 |
| `viola_repro_dualview` | 不拼接；每一切片分别用 zh 和 jp 编码器产生一条样本 | 单模型 768 输入（`emb_phone` 重置随机） | zh+jp 合并 flat（66766×768），推理可分别用 zh 或 jp 查询 | 266 条（133×2 视图），`batch_size=2` → 仍是 133 batch/epoch × 130 epoch = 17290 step |

实现文件：

- `scripts/prep_official_repro.py`：干净数据 + cv 臂 + ContentVec 特征/f0
- `scripts/prep_clean_ablation.py`：提取 zh/jpzh 特征，构建 zh 与 jpzh 臂
- `scripts/prep_jp_dualview.py`：提取 jp 特征，构建 jp 与 dualview 臂
- 索引（均为全帧 `IndexFlatL2`）：`work/official_repro/repro_cv.index`、`repro_zh.index`、`repro_jp.index`、`repro_jpzh.index`（1536 维）、`repro_dualview_mix.index`（zh+jp 共 66766 条）
- `scripts/run_train_repro_arm.sh <arm> <gpu> <pretrainG> <bs>`：统一训练入口
- `scripts/run_convert_one_repro.sh <arm> <embedder> <gpu> <rate>`：常规臂转换入口（embedder ∈ cv/zh/jp/jpzh）
- `scripts/run_convert_custom.sh <out_tag> <embedder> <gpu> <rate> <model_pth> <index_or_empty>`：通用转换入口（dualview 的 zh/jp 两种查询均用它）
- `scripts/convert_arm.py`：RVC 原生推理管线 + 可替换 embedder（zh/jp 用 `HubertModel.from_pretrained` 的 `last_hidden_state`；jpzh 用双模型拼接 + `emb_phone` 1536 替换；`RVC_CUDA_GRAPH=0` 避免 cudagraph 问题）
- `scripts/eval_arms.py`：SenseVoiceSmall ASR 缓存与 GT 字符级 CER 汇总

## 6. 评测协议

- 测试源：`/data0/xbs66/class_project/SVC/eval/data100`（M4Singer 四声部 tenor/soprano/alto/bass 各 100 句，共 400 句）；
- 目标音色：viola；
- ASR：SenseVoiceSmall（`/data0/xbs66/models/sensevoice`），**强制 language=zh**（viola 日语音色会让自动语种识别把部分句子判成 ja/nospeech）；
- GT：`content_key_value/eval_out/four_gt_mapping100.csv` 中文歌词，去标签/标点后字符级 Levenshtein CER；与历史口径一致过滤：GT 不含拉丁字母且源 ASR 不含拉丁字母，共 n=389；
- 转换参数：rmvpe f0、protect=0.33、rms_mix_rate=1.0、固定种子 `RVC_SEED=ablation_20261217`；检索使用全帧 `IndexFlatL2` 精确检索，对比 r=0（不检索）与 r=0.75；
- 配对显著性：逐句 CER 差值的符号检验（双尾）。

## 7. 结果

### 7.1 官方复现（r=0.75）

| 模型 | tenor | soprano | alto | bass | ALL (n=389) |
|---|---:|---:|---:|---:|---:|
| 官方 vola 3.0 | 30.78 | 62.94 | 30.26 | 21.63 | **36.50%** |
| 复现 `viola_repro_cv` | 32.86 | 64.80 | 31.37 | 26.16 | **38.90%** |

### 7.2 干净对齐后的 Embedder 消融（CER %，n=389）

| 臂 | r=0（不检索） | r=0.75（检索） | 检索代价 |
|---|---:|---:|---:|
| 官方 vola 3.0（cv） | — | 36.50 | — |
| `viola_repro_cv`（ContentVec） | 29.79 | 38.90 | +9.11 |
| `viola_repro_zh`（Chinese-HuBERT） | 31.29 | 34.36 | +3.07 |
| `viola_repro_jp`（Japanese-HuBERT） | 33.11 | 42.59 | +9.48 |
| `viola_repro_jpzh`（jp+zh 拼接 1536） | 28.04 | 31.59 | +3.55 |
| `viola_repro_dualview` + zh 查询 + 混合库 | 34.60 | **30.37** | **−4.23** |
| `viola_repro_dualview` + jp 查询 + 混合库 | 32.87 | 41.07 | +8.20 |

（dualview 的 r=0 行："zh 查询"= 用 Chinese-HuBERT 特征走模型不检索；"jp 查询"= 用 Japanese-HuBERT 特征不检索。r=0.75 行为查询特征分别配 zh+jp 合并检索库 66766×768）

配对检验（符号检验，n=389）：

- r=0.75 相对 `viola_repro_cv`：
  - zh：−4.55pp（p=1.5e-4）
  - jp：**+3.68pp（p=0.007，显著更差）**
  - jpzh：−7.31pp（p=8.5e-9）
  - dualview(zh 查询+混合库)：**−8.54pp（p=2e-9）**
  - dualview(jp 查询+混合库)：+2.16pp（p=0.06）
- r=0 相对 `viola_repro_cv`：
  - zh：+1.50pp（p=0.076）
  - jp：+3.32pp（p=0.0011，显著更差）
  - jpzh：−1.75pp（p=0.17）
  - dualview(zh 查询)：+4.80pp（p=3.3e-4，显著更差）
  - dualview(jp 查询)：+3.08pp（p=0.025，显著更差）
- dualview(zh 查询) r=0.75 vs jpzh r=0.75：−1.22pp（p=0.26，不显著）
- dualview 内部检索效应：zh 查询 r0→r075 −4.23pp（p=0.0041，检索反而显著有益）；jp 查询 r0→r075 +8.20pp（p=3.4e-8，显著变差）

### 7.3 观察

1. 数据对齐后：中文场景下，Chinese-HuBERT 与 jp+zh 拼接在「训练+建库+检索」下显著优于 ContentVec；
2. **只用 Japanese-HuBERT 反而显著更差**（r=0 和 r=0.75 都比 ContentVec 差 3~4pp）：纯日语预训练编码器用于中文内容，判别力不如多语言/中文相关编码器；
3. jp+zh 拼接（1536）r=0.75 为 31.59%，优于官方 vola 3.0 的 36.50%，相对 cv −7.31pp；但其 r=0（28.04%）与 cv 无显著差异，领先主要来自检索退化更小；
4. **dualview（同一 768 维模型分别用 zh / jp 特征各训练一次）**：
   - 只用 zh 查询并搭配 zh+jp 混合检索库时，r=0.75 达到 **30.37%**，是全部臂中最好（相对 cv −8.54pp，显著；相对 jpzh 好 1.22pp 但不显著）；
   - 检索不再是退化项：dualview zh 查询 r=0.75 比 r=0 低 4.23pp（显著有益），与其它「检索有害」的臂相反——混合库里 jp 特征样本也参与检索，模型在训练中见过两种特征空间，替换后的特征分布不再越界；
   - 用 jp 特征查询同一混合库会显著变差（41.07%），说明查询最好用中文侧特征（中文音素判别更准），而日语特征主要作为库的候选 value / 训练正则；
5. 总体最佳配置：**dualview（zh/jp 双视图训练 768 维单模型）+ zh 查询 + zh+jp 合并检索库**：CER 30.37%（相对 ContentVec 38.90% 降低 8.5 个百分点）。

### 7.4 EMA 数据集（ContentVec 基线 + 4 新臂，50 epoch）

- 数据：`logs/ema`（1040 个切片，48.4 分钟；48k/16k 重采样相关 1.0000，f0 与现算 RMVPE 匹配；1 条全零 pitch 切片 608_2 被跳过）。
- 训练配置：48k / v2 / f0 / fp16 / `f0G48k+f0D48k`；50 epoch、bs=16（dualview bs=32 保持每 epoch 相同 68 batch × 50 = 3400 step）；`emb_phone` 对非 cv 臂重置随机（jpzh 1536 维，其余 768 维）；lr 等超参与官方一致。
- 检索库：各臂用对应特征建全帧 flat 库（zh/jp 库 144137×768；jpzh 为 144137×1536；dualview 为 zh+jp 合并 288274×768）。
- 参考：原 `ema_e200_s13000` 强制 zh 重评 r=0 为 27.34%；e50/e100/e150/e200 的 r0 CER 为 26.33/27.54/26.73/27.34%，无过拟合趋势。

| EMA 臂 | r=0（不检索） | r=0.75（检索） | 检索代价 |
|---|---:|---:|---:|
| `ema_repro_cv`（ContentVec） | 26.82 | 34.13 | +7.31 |
| `ema_repro_zh`（Chinese-HuBERT） | 26.72 | **28.55** | +1.83 |
| `ema_repro_jp`（Japanese-HuBERT） | 29.65 | 35.10 | +5.45 |
| `ema_repro_jpzh`（jp+zh 拼接 1536） | **26.21** | 28.95 | +2.74 |
| `ema_repro_dualview` + zh 查询 + 混合库 | 28.72 | 31.17 | +2.45 |
| `ema_repro_dualview` + jp 查询 + 混合库 | 30.89 | 38.31 | +7.42 |

观察：与 viola 的结论一致——`zh` 与 `jpzh` 在检索下显著优于 ContentVec（28.55/28.95 vs 34.13）；纯 `jp` 最差；dualview zh 查询 31.17 略差于 zh/jpzh（与 viola 上 dualview 最优不同，但仍明显好于 cv）。相关脚本：`scripts/prep_ema_arms.py`、`scripts/build_ema_indices.py`、`scripts/run_ema_ablation_all.sh`；结果 CSV：`work/results/ema_cer_summary_zh.csv`。

### 7.5 Miku 数据集（两阶段：50 epoch e50_add 音素/辅音数据 + 20 epoch output_v2 真实歌曲 MIDI 数据，40k 模型）

- 数据对齐校验：`logs/miku_official_40k_e50_add` 与 `logs/miku_official_40k_e50_ft_output_v2` 的 40k wav → 16k 相关均为 1.0000，f0 与现算 RMVPE 相关 1.0（逐帧一致）；Stage1 1103 切片，Stage2 600+ 切片（605 行 filelist）。
- 配置跟随此前 Miku 方案：40k / v2 / f0 / fp16 / `f0G40k+f0D40k`，lr 等与官方一致；Stage1 50 epoch（bs8，Applio sampler 140 batch/epoch，共 7000 step），从各臂 Stage1 epoch50 checkpoint 续训 Stage2 20 epoch（epoch 51–70，78 batch/epoch，最终 `70e_5460s`）；dualview 两阶段 bs 翻倍（16）以保持 step/epoch 一致；非 cv 臂 `emb_phone` 重置随机（jpzh 1536 维）。
- 旧基线 `miku_base`：原 `miku_official_40k_e50_ft_output_v2`（cv，70 epoch）用同一评测脚本评测；r=0.75 使用其 stage1+stage2 合并全帧 ContentVec flat 库（257323×768），与 4 新臂口径一致。新臂索引：zh/jp/jpzh 为 stage1+stage2 合并 flat（259608×768 / jpzh 259608×1536）；dualview 为 zh+jp 两套合并 flat（519216×768）。

| Miku 臂 | r=0（不检索） | r=0.75（检索） | 检索代价 |
|---|---:|---:|---:|
| 原模型 `miku_base`（ContentVec 70e） | 63.63 | 77.29 | +13.66 |
| `miku_zh`（Chinese-HuBERT） | 65.29 | 78.51 | +13.22 |
| `miku_jp`（Japanese-HuBERT） | 72.60 | 90.67 | +18.07 |
| `miku_jpzh`（jp+zh 拼接 1536） | **53.58** | **75.61** | +22.03 |
| `miku_dualview` + zh 查询 + 混合库 | 81.95 | 87.07 | +5.12 |
| `miku_dualview` + jp 查询 + 混合库 | 80.22 | 92.61 | +12.39 |

观察：Miku 整体 CER 明显高于 viola/EMA（原模型 r0 已 63.63%，输出夹杂英/日文，部分句子因插入使 CER>100%）；新臂中 **jpzh 最好**（r0 53.58 / r075 75.61，分别比原模型低约 10pp / 1.7pp）；zh 与原模型接近；jp 更差；dualview 在 Miku 上明显不如 zh/jpzh；检索对所有臂都带来显著退化（+5~22pp）。相关脚本：`scripts/prep_miku_arms.py`、`scripts/build_miku_indices.py`、`scripts/run_miku_ablation_all.sh`；结果 CSV：`work/results/miku_cer_summary_zh.csv`。

### 7.6 三个数据集总表（CER %，n=389）

| 数据集 | 臂 | r=0 | r=0.75 |
|---|---|---:|---:|
| Viola（48k，130e，bs1） | cv | 29.79 | 38.90 |
| Viola | zh | 31.29 | 34.36 |
| Viola | jp | 33.11 | 42.59 |
| Viola | jpzh | 28.04 | 31.59 |
| Viola | dualview(zh 查询+混合库) | 34.60 | **30.37** |
| Viola | dualview(jp 查询+混合库) | 32.87 | 41.07 |
| EMA（48k，50e，bs16） | cv | 26.82 | 34.13 |
| EMA | zh | 26.72 | **28.55** |
| EMA | jp | 29.65 | 35.10 |
| EMA | jpzh | **26.21** | 28.95 |
| EMA | dualview(zh 查询+混合库) | 28.72 | 31.17 |
| EMA | dualview(jp 查询+混合库) | 30.89 | 38.31 |
| Miku（40k，50e+20e，bs8） | cv（原模型） | 63.63 | 77.29 |
| Miku | zh | 65.29 | 78.51 |
| Miku | jp | 72.60 | 90.67 |
| Miku | jpzh | **53.58** | **75.61** |
| Miku | dualview(zh 查询+混合库) | 81.95 | 87.07 |
| Miku | dualview(jp 查询+混合库) | 80.22 | 92.61 |

总体结论：三个数据集中，**jpzh（jp+zh 拼接 1536）或 zh 始终优于/持平 ContentVec**（Miku r0 领先尤其明显）；**纯 jp 始终最差**；dualview 在 viola 最优、在 EMA 良好、在 Miku 较差，跨数据集稳定性不如 jpzh/zh；检索在 viola/EMA 上对 zh/jpzh 伤害小（甚至 dualview 可受益），在 Miku 上则普遍退化。

## 8. 复现命令（简版）

```bash
# 1) 干净数据 + cv 特征/臂（GPU 任选）
python Applio/scripts/prep_official_repro.py
# 2) 训练 cv（官方复现，bs=1, 130 epochs = 17290 steps）
bash Applio/scripts/run_train_repro_arm.sh viola_repro_cv 6 assets/pretrained_v2/f0G48k.pth 1
# 3) zh / jpzh / jp / dualview 臂准备
python Applio/scripts/prep_clean_ablation.py
python Applio/scripts/prep_jp_dualview.py
# 4) 训练各臂（pretrainG 用 work/official_repro/pretrained/ 下对应的重置 emb_phone 版本）
bash Applio/scripts/run_train_repro_arm.sh viola_repro_zh 0 .../viola_repro_zh_f0G48k.pth 1
bash Applio/scripts/run_train_repro_arm.sh viola_repro_jpzh 6 .../viola_repro_jpzh_f0G48k.pth 1
bash Applio/scripts/run_train_repro_arm.sh viola_repro_jp 0 .../viola_repro_jp_f0G48k.pth 1
bash Applio/scripts/run_train_repro_arm.sh viola_repro_dualview 6 .../viola_repro_dualview_f0G48k.pth 2
# 5) 转换 + ASR + 汇总
bash Applio/scripts/run_convert_one_repro.sh viola_repro_zh zh 0 0.75
python Applio/scripts/eval_arms.py --asr --language zh --arms viola_repro_zh_r075
python Applio/scripts/eval_arms.py --report --language zh --arms ...
```

## 9. 注意事项 / 踩坑记录

- **RVC 训练 loss 正常不代表训练数据对齐**：必须校验 48k wav 与 16k wav/特征/f0 同源（resample 后波形相关≈1、f0 与 RMVPE 一致），并用自重建 ASR 验证模型（应能复述原句）。
- `RVC_CUDA_GRAPH=0`：在当前环境开启 cudagraph 会在 HuBERT 特征提取路径报 `NoneType` 错误。
- 48k 模型与 RVC 原生 `SynthesizerTrnMs768NSFsid`：模型输入维默认 768；超过 768 维（如 jpzh 1536）需要在构造后替换 `enc_p.emb_phone` 并重灌权重（`convert_arm.py` 已实现）。
- 训练时 `batch_size` 与切分数共同决定 `epoch × steps`：`steps/epoch = sum_b ceil(n_b / bs)`（bucket 采样器按长度分桶、桶内补齐到 bs 的倍数），要复现官方 130 ep / 17290 step 需 133 slice×bs1 或 266 样本×bs2。
- SenseVoice 在日语歌手音色上自动语种识别经常误判 ja/nospeech，中文评测需强制 `language=zh`。
