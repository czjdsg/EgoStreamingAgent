# EgoStreamingAgent

面向第一人称视频的单前台 JSON ReAct harness。视频、任务、工具、记忆和交付状态由运行时维护；一个可替换的视觉语言模型负责回复与动作选择。

这是 **2026-11-03 当前实现的迁移快照**，包版本 `2026.11.3`：协议 `30`，prompt/runtime revision 为 `autonomous-tasks-20261103`。委托后台现使用官方 **Pi coding-agent SDK 1.5.0**。仓库包含当前源码、配置模板、回归测试、迁移说明和数据集目录；运行数据与个人凭据单独管理。

```mermaid
flowchart LR
    A[视频帧 / 用户输入 / 可选ASR] --> B[增量上下文与任务状态]
    B --> C[唯一前台 VLM / JSON]
    C --> D[发言与实际交付]
    C --> E[任务操作与工具执行]
    A --> F[窗口末独立记忆调用]
    E --> B
    E --> P[可选 Pi 委托 Agent]
    P --> B
    F --> G[文字检索 / 原图 inspect]
    G --> B
```

## 当前行为

- 输入按视频时间保持因果顺序；普通轮只追加历史。图像预算默认为128，新增批次与完整可见上下文是不同概念。
- 完整窗口由独立记忆调用只输出 `memory`。模型选择活动 `id`，对既有条目按 ID 增量修改描述、地点或追加事实；新活动可用 `from_frame` 指定起点。普通前台轮不写记忆。
- 活动与交互使用第一人称。交互引用0–3张已观察原图；每张原始采样帧自动存档，代表帧不决定是否保存图像。
- `memory_retrieve` 使用时间与固定语义字段；按交互/实体查询只返回匹配的子项。`memory_inspect` 可查看活动原图、交互代表帧及邻近上下文、实体视图；`image_crop` 查看已可见图的细节。
- 模型在 `tasks.add` 中声明唯一 `task_id`。正式单题答案取 `terminate` 同轮且实际交付的 `speech`；任务结束与工具进度独立。
- 模型可按用户目标自主创建和调整任务，也可直接发言。持续指导和监测直接使用 speech/tools；当前协议已移除 `trigger/rearm`。
- `delegate` 通过 Pi 的 read/bash/edit/write 工具循环完成后台工作，异步回传结果；支持独立工作目录、轨迹、图片证据和取消回收。
- 可选 embedding、ASR、后台委派和画像存储。没有embedding时，当前活动检索使用词项匹配；配置embedding后才使用对应字段向量。
- 模型通过完整JSON请求循环交互；音频输入经外部ASR进入文本证据。原生语音codec、TTS及单次生成内持续接收新帧属于所接模型/服务的独立能力。

详见 [协议](docs/PROTOCOL.md)、[架构](docs/ARCHITECTURE.md)、[数据集](docs/DATASETS.md)和[迁移](docs/MIGRATION.md)。

## 1. 在另一台机器安装

需要 Python **3.11+**。harness自身不需要安装PyTorch/vLLM或模型权重；推理服务可在独立环境或其他机器运行。

```bash
git clone https://github.com/czjdsg/EgoStreamingAgent.git
cd EgoStreamingAgent
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python examples/scripted_smoke.py
python -m unittest discover -s streaming_agent/tests -t .
```

`scripted_smoke.py` 是明确标记的固定回复协议测试，没有模型调用或视频理解结果。完整验证范围见 [TESTING.md](docs/TESTING.md)。

处理本地视频时再安装：

```bash
python -m pip install -e '.[video]'
```

## 2. 配置视觉语言服务

```bash
cp configs/minimal.example.json configs/local.json
```

修改 `foreground.base_url` 和 `foreground.model`，指向支持图像输入与JSON输出的OpenAI兼容服务。若服务要求认证，在对应配置中增加 `"api_key_env": "EGO_VLM_API_KEY"`，然后在shell导出该变量。运行时不会自动读取 `.env`。

最小配置仅需前台服务，使用base64图片。全部可选服务的结构见 [configs/services.example.json](configs/services.example.json)，只添加已部署的组件。

启用 Pi 委托需 **Node.js >=22.19**，在仓库根目录安装锁定依赖：

```bash
npm ci --prefix streaming_agent/pi_backend --ignore-scripts --no-audit --no-fund
```

将 services 模板的 `background` 块加入本地配置，填写支持流式 Chat Completions 和工具调用的 `base_url`、`model`。认证可添加 `api_key_env` 或 `api_key_file`。默认使用 PATH 中的 `node` 和包内安装的 SDK；其他位置用 `node_binary`、`pi_package_dir` 指定。配置及证据流程见 [Pi 说明](streaming_agent/pi_backend/README.md)。

## 3. 启动 HTTP harness

```bash
python -m streaming_agent.gateway \
  --config configs/local.json \
  --run-dir /mnt/ego-runs/gateway \
  --host 127.0.0.1 --port 8200
```

另一个终端：

```bash
curl http://127.0.0.1:8200/health
curl -X POST http://127.0.0.1:8200/sessions \
  -H 'Content-Type: application/json' -d '{"session_id":"demo"}'
curl -X POST http://127.0.0.1:8200/fh/step \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"demo","video_time":0,"text":"Hello","request_id":"demo-1"}'
```

`/health`只说明harness服务状态，不验证模型端点。`answer_ready`表示文本已生成；客户端实际消费后调用 `/sessions/demo/ack` 并提交 `receipt_id`，才算交付。开放到非loopback地址前需设置 `STREAMING_AGENT_TOKEN`。

## 4. 回放本地视频

视频至少3秒时，可使用提供的示例提问时间；其他视频请自行修改 `examples/instructions.jsonl`。

```bash
python -m streaming_agent.replay \
  --config configs/local.json \
  --video /mnt/videos/demo.mp4 \
  --instructions examples/instructions.jsonl \
  --fps 1 --mode offline \
  --output /mnt/ego-runs/demo
```

也可使用 `--inputs /path/events.jsonl`。每行包含 `video_time`，可附 `frame_path`、`frame_id`、`text`、`request_id`；相对图像路径以JSONL所在目录解析。参考 [输入格式](docs/PROTOCOL.md#输入事件)。

回放的采样视频时间、模型处理轮次和真实墙钟分别记录。`offline`回放会等待本批处理；不能将它的时间线等同于固定墙钟下的原生全双工部署。

## 5. 数据与新机器的存储

- [数据集目录](docs/DATASETS.md)：重点五项工作的实际开放情况、使用优先级及转换缺口；另列当前评测适配器。
- [data/datasets.json](data/datasets.json)：机器可读来源、用途、许可与固定revision记录。
- `scripts/fetch_dataset.py`：先列文件/估算体积，再按指定文件或glob下载；默认不下载，下载默认预算128MiB。
- 数据、模型、帧缓存、数据库和运行输出放到新机器的大盘。代码仓库不备份已有运行会话；需要续跑时应按 [迁移说明](docs/MIGRATION.md)复制相应checkpoint、数据库和原帧存档。

```bash
python scripts/fetch_dataset.py --list
python -m pip install -e '.[datasets]'
python scripts/fetch_dataset.py --dataset joyai --files README.md
python scripts/fetch_dataset.py --dataset joyai --files README.md \
  --download --output /mnt/ego-data/joyai-metadata
```

项目不包含统一SFT trainer。公开文本/时机能提供部分监督，完整的窗口记忆、工具结果、任务状态和交付轨迹需要额外标注与运行时重放。
