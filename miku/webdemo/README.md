# Miku 微调 Web Demo

一个基于 FastAPI 的本地演示：上传初音歌曲后自动分离干声、过滤间奏、微调并导出模型；上传另一首歌时可用已注册模型转换。任务串行排队，避免多个训练/推理任务抢占 GPU。

## 启动

依赖：

```bash
pip install -r miku/webdemo/requirements.txt
```

启动：

```bash
bash miku/webdemo/run_webdemo.sh
```

默认监听 `127.0.0.1:8000`。可用环境变量覆盖：

- `PY`：Python 解释器，默认 `/home/xbs66/.conda/envs/rvc/bin/python`
- `HOST`：监听地址，默认 `127.0.0.1`
- `PORT`：端口，默认 `8000`

打开 `http://127.0.0.1:8000/` 即可使用。

## 目录说明

- `app.py`：FastAPI 服务、任务队列、注册表读取与音频接口。
- `static/index.html`：前端界面和管线状态展示。
- `pipeline_train.sh`：干声分离、后处理、微调、建索引、导出模型。
- `pipeline_convert.sh`：干声分离后用指定模型转换。
- `postprocess.py`：丢弃纯伴奏/静音窗口。
- `registry.json`：可用模型列表。模型权重与索引文件本身不入库。

训练产物在 `assets/weights/`、`logs/` 和上级 `miku/exp/`，均按仓库忽略规则留在本地。
