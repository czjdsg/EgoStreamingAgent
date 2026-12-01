# 换机器继续处理

## 重新开始

1. clone本仓库，按README创建Python3.11+环境。
2. 将 `configs/minimal.example.json` 复制为 `configs/local.json`，填写新机器实际的前台URL与served-model-name。
3. 需要时分别配置embedding、ASR和background，认证信息使用环境变量或机器上的私有文件。
4. 数据与模型下载到大盘；保留原始数据集目录、媒体manifest及时间基。用 `data/datasets.json` 和数据集文档重新获取。
5. 先跑固定回复smoke和当前回归测试，再进行真实模型回放。

从2026-10-27快照更新时，当前协议为31。窗口记忆已改为独立调用及活动ID增量修改，任务也可自主调整；旧版schema、提示词与checkpoint不能直接当作本版等价状态使用。

协议30客户端升级时，把 `speech:"text"` 改为 `speech:{"text":"text","focus":["task_id"]}`，闲聊使用 `focus:[]`，移除 `tasks.focus`。每轮最多调用一个公开工具；工具结果由下一次外部输入消费，客户端不再等待工具循环。旧协议checkpoint不会被当作本版状态直接恢复。

后台委托已改为Pi。安装Node.js >=22.19，并在仓库根目录执行：

```bash
npm ci --prefix streaming_agent/pi_backend --ignore-scripts --no-audit --no-fund
```

将旧background配置替换为 [services模板](../configs/services.example.json)中的Pi配置，填写模型API的base_url和model。base_url通常以 `/v1` 结尾，由Pi请求 `/chat/completions`。默认在包内查找SDK，使用PATH中的node；也可配置外部 `pi_package_dir/node_binary`。`background:null`关闭委托。配置worker_timeout应大于Pi超时。细节见 [Pi说明](../streaming_agent/pi_backend/README.md)。

```bash
python examples/scripted_smoke.py
python -m unittest discover -s streaming_agent/tests -t .
python scripts/validate_bundle.py
```

只clone代码不能续跑已有实验。仓库没有上传原机器的运行状态、SQLite、媒体或模型；新会话可以直接重新开始。

## 需要续跑某个既有会话时

保留同一代码、配置语义与提示词哈希，并复制：

- `checkpoints/latest.json`指向的完整checkpoint代目录和匹配SQLite快照。
- checkpoint/数据库实际引用的原始帧存档与采样manifest。
- 原始视频/音频或恢复后尚未消费的输入来源。
- 用于核对历史行为的原始轨迹与配置。它们属于独立实验归档，不进入Git。

恢复验证会检查会话身份、功能配置、数据库和提示词；代码路径相同不代表不同revision可互换。现有checkpoint可能引用旧机器绝对路径。应迁移相应数据目录并核验引用，或重新开始新会话；不要直接搜索替换checkpoint内容绕过校验。

`Session.save_checkpoint()`要求推理、工具和ASR空闲。进程内future不序列化；执行状态不明的外部工具不能靠重启自动重放。结果已完成的工具按保存回执恢复。普通回放的周期checkpoint在异步任务未完成时延后；需要可恢复的暂停时才等待其完成并保存。

恢复共享数据库时只替换本会话的记忆行，不覆盖其他会话。共享画像保留当前数据库中的较新状态和删除历史；空目标数据库可导入快照。每个命名checkpoint仅清理自己拥有且没有被其他指针引用的旧代。

## 存储布局

建议将代码、数据和输出分开：

```text
EgoStreamingAgent/           # 小型Git仓库
/mnt/ego-data/               # 标注、视频与可验证帧缓存
/mnt/ego-models/             # 单独管理模型权重
/mnt/ego-runs/               # SQLite、原图、轨迹、checkpoint
```

运行输出使用显式 `--output/--run-dir`。长期视频的原帧、逐轮轨迹和checkpoint可能很大；按任务下载所需标注/媒体，不先拉取全部tar/bin。`fetch_dataset.py`默认只预览文件，真正下载需指定模式和预算。

## 此次移植修改

- 前台、任务、窗口记忆、检索与checkpoint行为保留当前源码。
- 图片origin变为自包含实现，去掉跨项目绝对路径和私有token文件依赖。
- embedding启动助手改用 `EMBEDDING_MODEL_PATH` 与可配置的vLLM/Python。
- 评分脚本不再默认使用旧机器proxy端口。
- OVO完整官方数据集集成测试通过 `OVOBENCH_ROOT` 指定；未提供数据时明确跳过。
- 旧模式冲突测试不作为当前版本的验收，详见TESTING与 `artifacts/test-selection.json`。
- Pi桥接与锁定的npm依赖清单随源码及wheel发布，node_modules在目标机器安装；独立记忆schema按实际writer合同导出。

benchmark结束时将最后一次 `submit()` 标为 `end_of_stream=True`，然后 `await session.finish_stream(timeout=None, on_round=...)`。`on_round(remaining)` 在每轮尾声决策后负责消费与确认回答。成功结果含 `status=completed` 和尾声轮数；错误通过异常报告。EOF状态随checkpoint保存，已完成尾声恢复后不重复推理或交付。未完整消费的计划不能标EOF。
