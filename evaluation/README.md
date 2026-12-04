# 评测代码与报告

歌声转换（OpenCpop 目标歌手）的客观评测脚本与结果报告。

VCTK `p225` 底模回归评测已单独整理到 [`../evaluation_ptn/`](../evaluation_ptn/)，包含关键脚本、协议、逐条结果和汇总。

```
evaluation/
├── scripts/    # 评测脚本（复现实验用）
│   ├── prep_testset.py    # 挑选测试集（软链）
│   ├── f0_eval.py         # F0 RMSE / V-UV / FFE（pyworld）
│   ├── cer_eval.py        # CER（paraformer / SenseVoice，参考 = ASR(源音频)）
│   ├── asr_agreement.py   # 两个 ASR 在源音频上的不一致率（CER 噪声下限）
│   ├── make_sv_config.py  # 生成 wespeaker extract.py 所需的 wav.scp 与配置
│   ├── sv_score.py        # 音色相似度（ReDimNet2 嵌入余弦）
│   ├── ablation.py        # F0 提取器控制变量实验
│   └── summarize.py       # 汇总指标表与听测清单
└── reports/
    ├── REPORT.md          # 完整评测报告
    ├── summary.md         # 精简汇总表（脚本生成）
    ├── f0_ablation.md     # F0 提取器消融结果
    └── listening_test.md  # 听测清单
```

## 运行方式

脚本按双环境设计（Python 版本不同，不能互相 import，靠文件传递）：

- **rvc**（py3.12）：跑 `infer/cli.py` 生成转换音频
- **xbs_wespeaker**（py3.9）：跑 F0（pyworld）、CER（funasr）、相似度（wespeaker）

数据默认位于工作区 `/data0/xbs66/class_project/SVC/eval/`（未入库，含音频、特征、权重），
脚本内的绝对路径指向该目录，换机器时改脚本顶部的 `EVAL` 常量即可。

详细复现命令见 `reports/REPORT.md` 第七章。
