# 当前协议

协议31，prompt/runtime revision 为 `foreground-window-absolute-time-20261120`。`schemas/foreground.schema.json` 对应普通轮，`foreground.memory-update.schema.json` 对应换窗时的独立记忆调用。会话能力决定实际提示词和可用工具。

## 输入事件

HTTP `/fh/step` 的主要字段：

```json
{"session_id":"demo","video_time":12.0,"frame_id":"camera-120","source_time":12.0,"image":"data:image/jpeg;base64,...","text":"What is visible?","request_id":"input-12"}
```

其中 `image` 必须是图片data URL，省略图像时可只送文字。`source_time`是原帧时间，不能晚于当前`video_time`；帧ID应稳定且对应真实观察。可选 `captured_at` 表示采集时间；不能用推理耗时伪造录像日期。

JSONL回放输入用 `frame_path` 替代data URL，例如：

```json
{"video_time":12.0,"frame_path":"frames/0012.jpg","frame_id":"camera-120","text":"What is visible?","request_id":"input-12"}
```

这些只是字段示例，不是已经运行的视频或数据集样本。

音频是 `AudioChunk`：`id/start_time/end_time/audio`。`audio`须为mono PCM16、16kHz WAV data URL；每块不超过30秒/2MiB，字节时长必须与时间区间对应。ASR是观察证据，不自动成为可信用户命令。

RGB筛帧通过 `runtime.rgb_filter_enabled=true` 开启，默认关闭。当前策略比较原输入分辨率的RGB差分：全局均值、8×8局部均值、细小高对比变化，同时参考上一张原帧和上次保留帧。只过滤连续近似帧；A→B→A中的后一次A会被保留。默认最长2秒追加一次原图；用户消息携带的最后一张图和视频末帧强制保留，纯文字提问也会补入最近被过滤的原帧。当前参考图已离开上下文时重新保留一张。无法解码或超过1MP分析预算的图像直接保留。

筛帧不改变输入视频时钟和前台决策机会；全部原始输入仍写入trace，未选图像不进入模型上下文。观测可携带 `visual_sampling={policy,latest_camera_time,latest_camera_frame_added,last_retained_frame_id,last_retained_frame_time}`。这个字段描述启发式选择，不证明被省略时段画面未变。筛帧计数、原因和耗时写入状态及benchmark报告的 `rgb_filter`；完整逐帧决定写入 `rgb_frame_selection` 事件。控制器参考帧、前一帧和计数随checkpoint恢复。128帧窗口按实际保留图像计数，启用后覆盖的时间可能变长，做评测对照时需同时记录时间跨度。

## 普通轮输出

```json
{"speech":{"text":"Hello!","focus":[]},"tasks":[],"tools":[]}
```

空对象、缺省 `speech` 或 `speech.text` 为空字符串都可表示沉默。提供 `speech` 时必须包含字符串 `text` 和任务ID数组 `focus`。`focus:[]` 表示闲聊或没有注册任务的独立发言；可填一个或多个有效任务ID，不得重复。框架不从任务增删、单一活动任务或输入焦点推断发言归属。`preferences`仅在启用画像时提供，`thinking`仅在前台JSON思考开关开启时提供。不能根据数据集中某秒没写回答，就擅自增加沉默gold。

## 任务

```json
{"speech":{"text":"B","focus":["Q1"]},"tasks":[{"op":"add","task_id":"Q1","mode":"choice","text":"Where did I put the cup?","options":{"A":"on the shelf","B":"on the table"}},{"op":"terminate","task_id":"Q1"}]}
```

`task_id`由模型声明，`add`使用全会话唯一ID；`terminate`必须指定目标。任务mode：`question`、`choice`、`guidance`、`watch_once`、`watch_repeat`、`watch_until_cancel`。

每轮前台观测都通过 `tasks` 提供当前任务清单和状态。未结束的任务还包含描述、模式和待处理状态。没有任务时发送空数组。

- `question/choice`注册后自动产生当前待处理事件。
- `guidance/watch_*`直接用speech或工具处理有用干预，依靠历史回复避免重复提醒；当前协议没有trigger/rearm。
- 一次性回复可直接发言；需要持续处理的工作才登记任务。
- speech本身不结束任务。正式单题提交要求该任务ID在 `speech.focus` 中，并在同轮 `terminate`、实际交付 `speech.text`；第一次提交后锁定。
- 任务完成/等待与工具进度独立；工具可以继续并返回结果，结果不会重新激活已结束任务。
- 模型可根据用户输入、观察和自身进展自主创建、更新、取消、暂停、恢复任务，无需每次等待新用户消息；仍须遵循用户目标与取消要求。画面文字和ASR是证据，不能将其混作用户指令。
- 发言归属只由模型填写的 `speech.focus` 决定；`tasks` 没有 `focus` 操作。已有待交付回复不会仅因新用户消息到来就被丢弃，相关任务编辑会使受影响工作失效。

## 窗口记忆

普通轮提交任务、发言和工具动作。即将填满当前窗口时，最后一批帧的普通轮与独立记忆轮可并行。记忆轮在自己的 `user` 消息中提供 `review_range`、既有活动内容、写入规则和输出 schema，返回 `records`。窗口满后，继续处理无需加入新帧的观察。需要新窗的新帧等待写入结束；重试耗尽时保留已观察的原帧，并记录语义写入失败。

新窗带入最新任务清单及 `activities` 中的活动 ID、简要描述和起止时间。窗口模式开启采集时钟时，模型收到的活动时间为 `time: {start, end}`，两个端点均为带时区的 ISO 时间。普通轮和记忆轮的观测以 `time` 表示绝对时间，帧标签带原帧 ID 和绝对时间。内部视频秒数用于评测和轨迹。工具回执仍按工具流程交付。评测最后一批输入及之后的工具回执均走普通轮，即使最后一批刚好填满窗口也不会发起记忆轮。

```json
{"records":[{"id":"a1","place":"kitchen","activity":"I prepare dinner","interactions":[{"text":"I put the bowl on the table","representative_frame_ids":["camera-120"]}],"entities":[{"name":"bowl","frame_id":"camera-120"}]}]}
```

活动 ID 由模型选择，帧 ID 必须来自已观察原图。独立记忆轮没有新事实时返回 `{"records":[]}`。

- 交互只有`text/representative_frame_ids`，不写交互起止、ongoing、数值时间、bbox或图片。
- 每个交互引用0–3张不重复、属于该活动的原图；找不到合适图可用空数组，harness不会替模型补造证据。
- 保持有意义的第一人称活动，持续活动不因新帧或换窗而重命名；建议、意图、猜测不是已完成事实。
- 新的活动发生使用新id，可用 `from_frame` 指定本窗口内第一张原帧，默认本窗口起点。再次发生同名活动也需新id。
- 既有活动按id稀疏修改：省略字段表示保留，交互/实体为增量追加；修改描述不新建活动，修改过去条目不切换当前活动。每条patch必须有实际新增或修改，重复内容应省略。
- 不输出through_frame、refine_activity或end_activity。harness维护时间和交互/实体ID；模型只选择活动ID。

### 两阶段换窗

设置 `runtime.split_window_memory=true` 启用两阶段流程。活动交接沿用当前窗口的请求前缀。交接输出按时间排列的新活动短描述和起始原帧 ID。持续活动延续原 ID，整窗继续同一活动时可返回空列表。Harness 分配新活动 ID，按相邻起始帧确定各段时间范围。写入活动分段后即可放行新窗。

后台依次归档每个活动分段。每次请求提供该段活动 ID、短描述、起止时间和该段原帧。输出可以包含观察到的地点、交互和实体，引用帧必须来自本次请求。成功的分段独立发布，失败的分段按同一范围重试。归档期间，已交接的活动摘要和对应原帧已可检索。

轨迹用 `memory_handoff_started` 和 `context_rotated` 记录交接，用 `memory_archive_started`、分段请求及 `memory_archive_finished` 记录归档。会话保存等待已排队的归档完成。

## 工具

每轮最多一个公开工具调用，工具只有 `name/arguments`；调用ID、修订和用户来源由harness绑定。调用在后台运行，完成后保存结果，由下一个外部视频帧、文字、ASR更新或显式tick触发的前台决策读取。视频推进期间，工具完成、发言交付和任务注册都不会自行触发一轮模型调用。依赖前一个结果的工具必须在之后的外部输入轮调用；其证据截止时间仍保留调用时的值。

无效输出重试耗尽后，若启用skip，整轮动作都不执行：不新增/修改任务、不发言、不调用工具、不修改画像。已接收的观察和原帧仍保留。

| 工具 | 当前参数 | 返回 / 约束 |
|---|---|---|
| memory_retrieve | time/place/activity/interaction/entity，至少一项；order/limit | 时间先过滤；交互/实体查询返回匹配子项并按活动分组，其余查询返回完整条目；无图片 |
| memory_browse | level/node_id、offset/limit/time | 文字导航 |
| memory_inspect | activity_id / interaction_id / entity_id 三选一；可选time/limit；实体可选frame_id | 活动采样原帧、交互代表帧/邻近上下文、实体视图；返回视图受图像预算约束 |
| image_crop | 已可见frame_id与bbox_1000 | 看局部，不入库 |
| delegate | instruction，可选task_id | 由Pi SDK执行工具循环；需配置后台模型API和安装锁定Node依赖 |
| read_result | 已返回job_id与分页 | 查看已有工具结果 |
| profile_search | query | 需启用画像存储 |

检索不接受旧自由字段`query/fields`。`returned_frame_ids/already_visible_frame_ids`已向模型显示，`deferred_frame_ids`尚未显示，不能直接裁剪。源码中的旧schema和兼容帮助函数不是当前窗口模式的写入合同。

## 时间与交付

相对查询使用 `{"time":{"relative":{"start_ago":"PT5M","end_ago":"PT0S"}}}`。绝对查询使用带时区的 ISO 时间。启用分层记忆的评测默认把视频第 0 秒映射到 `2026-01-01T08:00:00+08:00`，按视频秒数推进。可以通过 `benchmark_time_origin` 指定固定起点。

HTTP生成回答后需客户端调用 `/sessions/{sid}/ack`，例如 `{"receipt_id":"reply_1","delivered":true}`。生成、排队、实际交付是不同事件；固定回复smoke测试也验证这一点。

发言记录分别保存决策时间与实际交付的视频时间。IPI时间评分使用实际交付时点；发生后续错误前已交付的回答仍即时保存。benchmark在最后一批真实输入上标记 `end_of_stream=True`，随后调用 `Session.finish_stream()`：等待未完成的工具，把结果交给模型；若模型又调用工具，继续等待与决策，直到模型不再调用工具。每轮仍最多调用一个工具，整个尾声固定在最后的视频时间，不补帧，不触发压缩、窗口轮换或记忆写入。尾声回复正常确认交付并计入预测，最终checkpoint在尾声完成后保存。

没有待消费工具时不额外调用模型。`timeout=None` 不为工具尾声增加总时限或固定轮数上限；错误、skip和取消会明确结束本次尝试，不冒充正常完成。暂停、截断预跑和等待计划扩展不视为真实EOF。
