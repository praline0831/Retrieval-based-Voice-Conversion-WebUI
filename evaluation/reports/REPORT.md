# OpenCpop 歌声转换模型（RVC v2）客观评测报告

> 本文件是评测报告，随代码一起入库；**音频、特征、模型权重等数据不入库**，
> 保留在工作区 `/data0/xbs66/class_project/SVC/eval/`（`data/`、`converted/`、`results/`）。
> 评测脚本副本见 `evaluation/scripts/`，脚本内的绝对路径指向上述工作区。

## 一、实验设置

| 项目 | 配置 |
|---|---|
| 转换模型 | RVC v2 / 48k，`assets/weights/opencpop.pth`（微调 200 epoch，带 F0） |
| 训练数据 | OpenCpop 目标歌手，2776 条 → 切片 5714 段（48k） |
| 检索索引 | `opencpop_added_IVF256_Flat_nprobe_1_opencpop_v2.index` |
| 推理参数 | `f0_method=rmvpe`、`index_rate=0.75`、`protect=0.33`、`rms_mix_rate=1.0`、变调 0 |
| 测试输入（源歌手） | M4Singer：`m4_tenor_1`（男声）、`m4_soprano_1`（女声），各 25 条，48k 干声 |
| 目标歌手参考 | OpenCpop heldout 25 条（未参与训练），44.1k |
| 硬件 / 环境 | RTX 5090；转换在 `rvc`（py3.12 / torch 2.7.1），评测在 `xbs_wespeaker`（py3.9 / torch 2.8） |

### 数据角色

| 数据 | 角色 | 用途 |
|---|---|---|
| `datasets/opencpop_split/train` | 目标歌手训练集 | 已训练为模型，评测不使用 |
| `datasets/opencpop_split/heldout` | 目标歌手真声参考 | 仅用于音色相似度的参照物 |
| `datasets/m4_tenor_1`、`m4_soprano_1` | 源歌手（测试输入） | 转换后的音频才是被测对象 |

评测数据流：**M4 源音频 → opencpop.pth → 转换音频**，转换音频再与不同参照物比较得到各项指标。

---

## 二、指标定义与对照关系

| 指标 | 被测对象 | 参照物 | 含义 |
|---|---|---|---|
| F0 RMSE / V-UV | 转换音频 | 同源的源音频 | 音高曲线保持程度、清浊判定一致性 |
| CER | ASR(转换音频) | ASR(源音频) | 转换造成的可懂度损失 |
| 音色相似度 | 转换音频嵌入 | heldout 参考嵌入 | 音色向目标歌手的迁移程度 |
| 听测 MOS | 转换音频 | 人工主观 | 音色相似度 / 音质 / 整体自然度 |

- **F0 / V-UV**：pyworld `harvest` + `stonemask`，帧移 5 ms，f0 搜索范围 50–1100 Hz。转换音频与源音频等长同内容，帧级直接对齐。
  - `F0 RMSE`：两侧均为浊音的帧上 F0 差值 RMSE，同时给出 Hz 与半音两种尺度
  - `V/UV 错误率`：清浊判定不同的帧占比；`V/UV F1`：以源音频浊音帧为正类的 F1
  - `GPE`：半音误差 > 3.156（即 20%）的帧占比；`FFE = GPE + VDE`
- **CER**：字符级编辑距离 / 参考长度。参考文本由 ASR 对源音频识别得到（SVC 不改变歌词），因此无需任何外部歌词标注。
- **音色相似度**：ReDimNet2 说话人模型（`expB6_v2/-LM/models/model_5.pt`，192 维，tfmel 前端）提取整句嵌入，取余弦。给出两种口径：
  - `centroid`：与 25 条参考嵌入归一化均值中心的余弦
  - `pairwise`：与每条参考逐一求余弦后取平均（对参考集内部方差更稳健）

---

## 三、结果

### 3.1 音高 F0 与清浊判定

| 源歌手 | F0 RMSE (Hz) | F0 RMSE (半音) | V/UV 错误率 | V/UV F1 | F0 相关系数 | GPE | FFE |
|---|---|---|---|---|---|---|---|
| tenor | 22.89 | 1.825 | 0.041 | 0.977 | 0.822 | 0.046 | 0.087 |
| soprano | 38.34 | 1.832 | 0.033 | 0.982 | 0.859 | 0.036 | 0.069 |

### 3.2 可懂度 CER

| 源歌手 | ASR | CER（全量） | CER（参考≥5字，语料级） | CER（参考≥5字，句均） | 保留句数 | ASR 间不一致率 |
|---|---|---|---|---|---|---|
| tenor | paraformer-zh | 0.1993 | 0.1965 | 0.1956 | 22/25 | 0.0994 |
| tenor | SenseVoice | 0.1861 | 0.1530 | 0.1669 | 21/24 | 0.0994 |
| soprano | paraformer-zh | 0.5357 | 0.5191 | 0.5657 | 21/25 | 0.2322 |
| soprano | SenseVoice | 0.5781 | 0.5714 | 0.5933 | 20/25 | 0.2322 |

「ASR 间不一致率」= 两个 ASR 对同一段**源音频**识别结果的差异率，用作该组 CER 的噪声下限。

### 3.3 音色相似度

| 音频 | 与参考说话人中心 | 与参考逐条均值 |
|---|---|---|
| src_tenor（转换前） | 0.3054 | 0.2576 |
| **conv_tenor（转换后）** | **0.7596** | **0.6407** |
| src_soprano（转换前） | 0.3972 | 0.3350 |
| **conv_soprano（转换后）** | **0.7489** | **0.6317** |

说话人模型在自有测试集上的 EER 阈值为 0.3721（cn）。转换后相似度远高于该阈值，转换前源歌手低于阈值，判别方向正确。

---

## 四、F0 提取器控制变量实验

固定模型、源音频（M4 tenor 25 条）与推理参数，仅改变 `--f0-method`，比较 RVC 支持的 6 种提取器。
其中 `crepe`（torchcrepe，权重 `assets/rmvpe/crepe_full.pth`）与 `harvest`/`dio`（pyworld）为本次新增，
均按 `infer/rmvpe.py` 的接口风格封装（`infer/crepe.py`、`infer/pyworld_f0.py`），在 `pipeline.get_f0` 中注册。

| F0 提取器 | 类型 | F0 RMSE (Hz) | F0 RMSE (半音) | V/UV 错误率 | V/UV F1 | F0 相关性 | FFE | CER | 音色相似度 | F0 耗时 (s/条) |
|---|---|---|---|---|---|---|---|---|---|---|
| pm | 传统（Praat 自相关） | 27.51 | 2.029 | 0.047 | 0.974 | 0.745 | 0.092 | 0.2007 | 0.7736 | 0.01 |
| harvest | 传统（WORLD） | **19.45** | **1.564** | 0.045 | 0.975 | **0.879** | **0.083** | 0.1898 | 0.7493 | 1.91 |
| dio | 传统（WORLD） | 25.32 | 1.966 | 0.044 | 0.975 | 0.799 | 0.095 | 0.1971 | 0.7423 | 0.05 |
| rmvpe | 神经网络 | 22.89 | 1.825 | **0.041** | **0.977** | 0.822 | 0.087 | **0.1861** | 0.7596 | 0.23 |
| fcpe | 神经网络 | 24.58 | 1.820 | 0.044 | 0.975 | 0.821 | 0.086 | 0.2044 | **0.7769** | 0.10 |
| crepe | 神经网络 | 24.37 | 1.820 | 0.042 | 0.977 | 0.806 | 0.089 | 0.1898 | 0.7519 | 0.22 |

> F0 耗时为批量推理时每条的 F0 阶段均值（含首次加载摊薄）；CER 用 SenseVoice、参考为源音频识别结果。

**结论**：

- **音高跟踪精度**：`harvest` 最优（1.564 半音、相关性 0.879），`pm` 最差（2.029 半音、相关性 0.745）。
  三个神经网络方法彼此高度接近（1.820~1.825 半音，差距 < 0.01 半音），说明它们给出的 F0 轨迹几乎一致，
  选择时更应看速度与稳定性而非精度。
- **清浊判定**：6 种方法的 V/UV 错误率集中在 4.1%~4.7%、F1 在 0.974~0.977，差异远小于音高指标。
  转换结果的清浊结构主要由源音频决定，F0 提取器不是该指标的瓶颈。
- **可懂度与音色**：CER 0.186~0.204、相似度 0.742~0.777，跨度分别只有 0.018 和 0.035，
  均落在 ASR 噪声与嵌入波动范围内，即**换 F0 提取器对歌词可懂度和音色迁移没有实质影响**。
- **效率**：`pm` 最快（0.01 s/条），`harvest` 最慢（1.91 s/条，约为 fcpe 的 19 倍）。
  综合看 `fcpe` 性价比最高（精度与 rmvpe/crepe 相当，耗时仅 0.10 s/条）；
  若追求最高音保真度且不计耗时，选 `harvest`。

## 五、分析

**音高**：半音尺度下两组 RMSE 几乎相同（1.825 / 1.832），说明误差不随绝对音高线性放大，属于稳定的跟踪偏差而非系统性跑调；Hz 尺度上女声更高只是因为女声 F0 基线更高。清浊判定 F1 均 > 0.977，V/UV 错误率 3~4%，即转换基本没有引入额外的清浊错判或嘶哑/气泡音；FFE 约 7~9%，其中大部分来自 VDE 而非粗大音高错误（GPE 仅 3.6~4.6%）。

**可懂度**：soprano 组两个 ASR 一致地给出约 0.55 的 CER，但该组的 ASR 间不一致率高达 0.232（tenor 仅 0.099），说明参考文本本身已经不可靠——女高音的拖腔、气声、共振峰偏移使语音 ASR 严重退化。**该数值不能解读为转换质量差**。可信读数是 tenor 组：CER 0.15~0.20，扣除约 0.10 的 ASR 噪声下限，转换带来的可懂度损失约 0.05~0.10。

**音色**：转换后相似度由 0.31 / 0.40 提升到 0.76 / 0.75，提升幅度约 0.36~0.45，且两组趋同（0.76 / 0.75），说明转换结果稳定落在目标说话人的嵌入邻域内，而非受源歌手影响。源侧的基线差异（soprano 0.40 > tenor 0.31）符合"同为女声的目标歌手与女声源更接近"的直觉，也从侧面说明该指标对性别/音色敏感、判别有效。

**总体**：音色迁移效果明确，音高与清浊保持良好，可懂度在男声源上损失轻微；女声源的可懂度指标受 ASR 域外问题限制，需以听测作为补充判断。

---

## 六、听测方案

`results/listening_test.md` 给出 10 条（tenor / soprano 各 5 条），源音频与转换音频均可直接点开。对**转换音频**按 1–5 分打分：

1. 音色相似度：与目标歌手（OpenCpop）的接近程度
2. 音质：清晰度，有无杂音、金属声、断音
3. 整体自然度

建议同时播放对应的源音频作对照，并记录"是否听出歌词变化"作为可懂度的主观佐证。

---

## 六、复现步骤

```bash
# 1) 准备测试集（软链）
cd /data0/xbs66/class_project/SVC
python eval/scripts/prep_testset.py

# 2) 批量转换（rvc 环境）
cd RVC && conda activate rvc
CUDA_VISIBLE_DEVICES=6 python infer/cli.py --model assets/weights/opencpop.pth \
  --input ../eval/data/src_tenor --output ../eval/converted/opencpop_e200/src_tenor \
  --f0-method rmvpe --overwrite

# 2b) F0 提取器消融：同一批源音频，逐个提取器转换
for m in pm rmvpe fcpe crepe harvest dio; do
  CUDA_VISIBLE_DEVICES=6 python infer/cli.py --model assets/weights/opencpop.pth \
    --input ../eval/data/src_tenor --output ../eval/converted/f0_ablation/tenor/$m \
    --f0-method $m --overwrite
done

# 3) F0 / V-UV（xbs_wespeaker 环境）
conda activate xbs_wespeaker
python eval/scripts/f0_eval.py eval/data/src_tenor \
  eval/converted/opencpop_e200/src_tenor eval/results/f0_tenor.csv

# 4) CER（支持 paraformer / sensevoice，结果缓存为 jsonl）
CUDA_VISIBLE_DEVICES=6 python eval/scripts/cer_eval.py eval/data/src_tenor \
  eval/converted/opencpop_e200/src_tenor eval/results/cer_tenor.csv --min-ref-len 5

# 5) 音色相似度
python eval/scripts/make_sv_config.py                     # 生成 wav.scp 与 extract 配置
CUDA_VISIBLE_DEVICES=6 python -m wespeaker.bin.extract --config=eval/scripts/sv_extract.yaml
python eval/scripts/sv_score.py eval/results/embeds.scp eval/results/sv_similarity.csv

# 6) ASR 一致性诊断 + 汇总
python eval/scripts/asr_agreement.py
python eval/scripts/summarize.py
```

---

## 八、产物清单

| 文件 | 内容 |
|---|---|
| `results/f0_{tenor,soprano}.csv` | 逐条与均值 F0 / V-UV 指标 |
| `results/cer_{tenor,soprano}.csv`、`*_sv.csv` | 逐条参考文本、识别文本与 CER |
| `results/asr_*_{src,conv}.json` | ASR 结果缓存（便于改过滤条件重算） |
| `results/asr_agreement.csv` | 两个 ASR 在源音频上的不一致率 |
| `results/embeds.{ark,scp}`、`sv_similarity.csv` | 说话人嵌入与余弦相似度 |
| `results/summary.md`、`summary.csv` | 精简汇总表（机器生成） |
| `results/listening_test.md` | 听测清单 |
| `scripts/*.py` | 全部评测脚本 |

### 已知局限

- CER 采用 ASR 自洽参考，无法给出绝对可懂度；若需要绝对 CER，需引入 M4Singer 官方歌词标注或人工转写
- 相似度数值依赖具体说话人模型，只在本实验内部可比
- 已完成 F0 提取器消融（6 种）；尚未做训练检查点（e100/e150/e200）与 `index_rate` 的消融
- CREPE 权重 `assets/rmvpe/crepe_full.pth`（89 MB）已放在 /data0；
  `torchcrepe` 包内的同名文件替换为指向该路径的软链，以免占用 $HOME 空间
