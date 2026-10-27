# 运行组件

| 模块 | 责任 |
|---|---|
| runtime / action_binding / task_contract | 唯一前台循环、任务事务、可信用户来源、焦点、工具并发与交付 |
| foreground / agent_protocol / window_memory | OpenAI兼容图文请求、动态JSON合同、窗口审阅 |
| agent_context / memory_schedule | 只追加上下文、图像预算、换窗和尾窗flush |
| activity_memory / activity_evidence / activity_keyframes | 第一人称活动条目、字段检索、代表帧、原图回看 |
| evidence_store / memory_images | 原帧归档与证据读写；兼容内部存储辅助功能 |
| transcription / audio_input / egolife_audio | 因果音频切块、外部ASR、可用转写时间 |
| checkpoints / recording_eval | 状态、数据库、原图引用的一致快照；长录制续跑 |
| gateway / replay | HTTP与本地回放入口 |

## 服务接口

前台需要 `POST /v1/chat/completions` 等兼容路由，`foreground.base_url`通常以`/v1`结尾。模型必须能看图、返回合法JSON，且上下文足以处理选定图像预算。JSON模式与具体服务的受限解码支持独立配置。

embedding使用 `/embeddings`，输入是包含文字content块的messages，输出读取 `data[0].embedding`。服务需要支持这种消息式embedding请求，而不只是普通的字符串input。当前只索引记忆字段文字；不配置embedding时退化为词项匹配。

可选ASR使用 `/chat/completions` 和 `audio_url` WAV data URL，不是 `/audio/transcriptions`；转写按segment增量更新。可选后台服务需要实现 `/v1/solve`，接收 `question/context/frames/video_cutoff`，返回 `text` 等结果；不能把普通LLM端点不经适配直接配置为background。

## 图片传输

默认`image_transport=base64`，无需图片服务器或隧道。若外部模型只接受HTTPS图片URL，可使用`image_transport=url`，配置：

```json
{"image_transport":"url","image_publish_dir":"/mnt/ego-images","image_url_base_file":"/path/private-image-base.txt"}
```

`ImageTransport`按图片内容hash生成不可变路径；`image_services`提供独立图片origin，不再读取旧机器其他项目的脚本或token文件。用已有反向代理/隧道将该origin接到HTTPS，配置文件放运行目录之外。

```bash
export EGO_IMAGE_URL_PREFIX='choose-a-private-url-prefix'
python -m streaming_agent.image_services server \
  --directory /mnt/ego-images --host 127.0.0.1 --port 38081
```

`tunnel`子命令可使用PATH中的cloudflared和`EGO_CLOUDFLARE_TUNNEL_TOKEN`；不会自动创建云端隧道或从旧机器寻找凭据。

## Embedding启动助手

模型服务环境独立准备。启动助手只使用显式配置的本地权重与PATH中的vLLM，不自动下载模型：

```bash
export EMBEDDING_MODEL_PATH=/mnt/models/Qwen3-VL-Embedding-8B
export EMBEDDING_GPUS=0
export EMBEDDING_VLLM=/path/to/serving-env/bin/vllm
export EMBEDDING_RUN_DIR=/mnt/ego-runs/embedding
python -m streaming_agent.launch_embedding
```

启动参数沿用当前实现，具体权重/vLLM版本兼容性由独立服务环境负责。服务未启用时，使用最小配置即可。
