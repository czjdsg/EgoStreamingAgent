# 运行组件

| 模块 | 责任 |
|---|---|
| runtime / action_binding / task_contract | 外部输入驱动的前台决策、显式发言归属、异步工具与交付 |
| foreground / agent_protocol / session_prompt / prompt_schema | 按真实会话能力编译提示词、普通轮合同、模型可读schema |
| window_memory / activity_patches | 独立窗口记忆调用、活动ID与稀疏增量修改 |
| agent_context / memory_schedule | 只追加上下文、图像预算和换窗；评测入口按各自时点策略处理尾窗 |
| activity_memory / activity_evidence / activity_keyframes | 第一人称活动条目、匹配子项检索、代表帧、原图回看 |
| workers / pi_delegate / pi_backend | 异步委托、Pi SDK桥接、证据打包、进程组取消 |
| evidence_store / memory_images | 原帧归档与证据读写；兼容内部存储辅助功能 |
| transcription / audio_input / egolife_audio | 因果音频切块、外部ASR、可用转写时间 |
| checkpoints / recording_eval | 状态、数据库、原图引用的一致快照；长录制续跑 |
| gateway / replay | HTTP与本地回放入口 |

每轮前台决策最多发起一个公开工具。后台结果只更新状态，不自行唤起前台；下一次外部观察消费这些结果，回放可以继续接收帧。填满窗口的普通轮与独立记忆轮可并行。启用两阶段换窗时，活动分段写入结束便释放旧窗，后续归档与新窗并行。新窗只续接任务状态和活动摘要。评测最后一批标记 EOF，前台在固定末帧时间继续工具循环，直到没有新的工具调用。这些轮沿用普通输出协议。`speech.focus` 是唯一发言归属；输入批次保留来源记录，不把一条回复自动算作批次内每个问题的答案。

## 服务接口

### 按日沉淀用户画像

在配置中设定 `runtime.profile_memory_enabled=true`，启动网关时传入 `--recording-day YYYY-MM-DD`。同一天的会话轨迹和活动库写入 `<run-dir>/daily/<日期>/`，外部录制的视频放在该目录的 `videos/`。停止当天的录制后，用相同配置和运行目录调用沉淀入口。

```bash
python -m streaming_agent.profile_consolidation --config config.json --run-dir recordings --day 2026-11-20
```

`profile_consolidation.codex.executable` 指向 Codex 的本机可执行文件，`home` 可以指定已有配置和登录所在目录。A6000 可以复用 `/mnt/lc_share/czj/.codex`，对应的可执行文件位于 `/mnt/lc_share/czj/envs/ppt-rl-a6000/codex-cli/node_modules/@openai/codex-linux-x64/vendor/x86_64-unknown-linux-musl/bin/codex`。

Codex 逐个读取当天导出的记忆文件，参考上次画像、当天原帧索引和此前保留的关键帧，返回条目更新、可选的任务注册 JSON 和已审阅文件清单。框架将引用的原始关键帧保存在 `profile.md` 旁的 `evidence/` 中，验证内容后原子发布画像，再删除当天的记录目录。失败时保留原数据。发布后清理中断时再次执行同一命令即可继续清理。

每条画像可通过 `important` 进入新会话的前台提示词，也可以附带 `startup_task` 自动注册到任务表。两条路径在会话创建时生效。启动任务沿用普通 `add` 的 JSON，支持 `guidance` 和各类 `watch`。既有会话的 checkpoint 恢复时沿用该会话原来的提示词和任务状态。

前台需要 `POST /v1/chat/completions` 等兼容路由，`foreground.base_url`通常以`/v1`结尾。模型必须能看图、返回合法JSON，且上下文足以处理选定图像预算。JSON模式与具体服务的受限解码支持独立配置。

embedding使用 `/embeddings`，输入是包含文字content块的messages，输出读取 `data[0].embedding`。服务需要支持这种消息式embedding请求，而不只是普通的字符串input。当前只索引记忆字段文字；不配置embedding时退化为词项匹配。

可选ASR使用 `/chat/completions` 和 `audio_url` WAV data URL；转写按segment增量更新。

可选后台由本地 `PiDelegate` 启动独立 Node.js 进程，运行固定版本的官方 Pi SDK。`background.base_url` 是 OpenAI兼容模型API根地址，通常以 `/v1` 结尾；Pi 向其 `/chat/completions` 发流式工具请求。模型需支持 function tool calls，视觉证据还需要图像输入能力。旧版 `/v1/solve` 配置需迁移。

每次委托的冻结证据写入独立 `work/evidence/context.json`，图片按原始字节保存；Pi 的工具在该工作目录起步。结果按普通异步工具回执交还前台。超时/取消会终止对应进程组；凭据经 stdin 传入并从宿主轨迹中遮盖。安装、工具配置和图片URL发布见 [Pi说明](../streaming_agent/pi_backend/README.md)。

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
