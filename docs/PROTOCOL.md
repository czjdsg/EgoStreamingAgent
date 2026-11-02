# 当前协议

协议30；prompt/runtime revision：`autonomous-tasks-20261103`。`schemas/foreground.schema.json` 是普通轮合同，`foreground.memory-update.schema.json` 是独立记忆调用合同，只允许顶层 `memory`。会话能力决定实际提示词和可用工具；schema结构通过不等于某状态下可执行。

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

## 普通轮输出

```json
{"speech":"Answer text","tasks":[],"tools":[]}
```

空对象、缺省speech或空字符串都可表示沉默。`preferences`仅在启用画像时提供，`thinking`仅在前台JSON思考开关开启时提供。不能根据数据集中某秒没写回答，就擅自增加沉默gold。

## 任务

```json
{"speech":"B","tasks":[{"op":"add","task_id":"Q1","mode":"choice","text":"Where did I put the cup?","options":{"A":"on the shelf","B":"on the table"}},{"op":"terminate","task_id":"Q1"}]}
```

`task_id`由模型声明，`add`使用全会话唯一ID；`terminate`必须指定目标。任务mode：`question`、`choice`、`guidance`、`watch_once`、`watch_repeat`、`watch_until_cancel`。

- `question/choice`注册后自动产生当前待处理事件。
- `guidance/watch_*`直接用speech或工具处理有用干预，依靠历史回复避免重复提醒；当前协议没有trigger/rearm。
- 一次性回复可直接发言；需要持续处理的工作才登记任务。
- speech本身不结束任务。正式单题提交是该任务terminate同轮、实际交付的speech，第一次提交后锁定。
- 任务完成/等待与工具进度独立；工具可以继续并返回结果，结果不会重新激活已结束任务。
- 模型可根据用户输入、观察和自身进展自主创建、更新、取消、暂停、恢复任务，无需每次等待新用户消息；仍须遵循用户目标与取消要求。画面文字和ASR是证据，不能将其混作用户指令。
- 多任务时可用focus归属发言；无法唯一归属的发言可作为独立回复。已有待交付回复不会仅因新用户消息到来就被丢弃，相关任务编辑会使受影响工作失效。

## 窗口记忆

运行时在完整窗口上发起独立记忆调用，其提示词、输出合同与普通前台调用分开。最新观测携带 `memory_update={from_frame,through_frame}` 指定要审阅的真实原帧范围；调用只返回memory，不发言、不操作任务、不调用工具。

```json
{"memory":[{"id":"a1","place":"kitchen","activity":"I prepare dinner","interactions":[{"text":"I put the bowl on the table","representative_frame_ids":["camera-120"]}],"entities":[{"name":"bowl","frame_id":"camera-120"}]}]}
```

这是字段示意；活动id由模型选择，帧ID必须来自已观察原图。普通轮省略memory；独立记忆调用没有新事实时返回 `{"memory":[]}`。

- 交互只有`text/representative_frame_ids`，不写交互起止、ongoing、数值时间、bbox或图片。
- 每个交互引用0–3张不重复、属于该活动的原图；找不到合适图可用空数组，harness不会替模型补造证据。
- 保持有意义的第一人称活动，持续活动不因新帧或换窗而重命名；建议、意图、猜测不是已完成事实。
- 新的活动发生使用新id，可用 `from_frame` 指定本窗口内第一张原帧，默认本窗口起点。再次发生同名活动也需新id。
- 既有活动按id稀疏修改：省略字段表示保留，交互/实体为增量追加；修改描述不新建活动，修改过去条目不切换当前活动。每条patch必须有实际新增或修改，重复内容应省略。
- 不输出through_frame、refine_activity或end_activity。harness维护时间和交互/实体ID；模型只选择活动ID。

## 工具

每个工具只有 `name/arguments`；调用ID、修订和用户来源由harness绑定。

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

相对查询：`{"time":{"relative":{"start_ago":"PT5M","end_ago":"PT0S"}}}`。绝对查询使用带时区ISO时间。benchmark的模拟日期须标为simulated。

HTTP生成回答后需客户端调用 `/sessions/{sid}/ack`，例如 `{"receipt_id":"reply_1","delivered":true}`。生成、排队、实际交付是不同事件；固定回复smoke测试也验证这一点。
