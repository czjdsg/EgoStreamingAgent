# 可用数据集与当前harness的适配范围

以下是2026-10-27对官方文件、索引和真实小标注的核对结果。仓库只保存来源与自己编写的映射说明，不托管原始/转换数据、模型或视频。可变网页的当前状态以原始发布方为准；固定revision可在 `data/datasets.json` 中复用。

2026-11-06源码更新至协议31，使用显式speech.focus与异步单工具轮，委托使用Pi。数据可用性核对日期仍为上述日期；旧映射需按本版独立记忆调用、活动ID增量修改、自主任务规则重放。当前新增IPI评测入口 `streaming_agent.ipibench` 与 `streaming_agent.ipibench_scoring`，使用外部官方标注/评分源码。

## 优先训练候选

| 数据 / 官方入口 | 实际核定与获取 | 可以复用 | 仍需补齐 |
|---|---|---|---|
| [OneStreamer-1M](https://huggingface.co/datasets/MCG-NJU/OneStreamer-1M) | 133个公开JSONL；1M为库名/报告规模，未全量数行。Core媒体另见下方 | 提醒/QA、显式response及silence区间；Observe/Summary语义原料 | 当前tasks生命周期；第一人称place/activity记忆；代表帧与检索工具链 |
| [OneStreamer-Core媒体](https://huggingface.co/datasets/yyd7/OneStreamer-Core-SourceVideo) | 独立tar分片和配对manifest；已核对一个标注视频可匹配manifest | 真实原视频/帧及hash可用于重采样 | 只取所选视频对应分片，不先下载全部媒体 |
| [JoyAI-VL-Interaction](https://huggingface.co/datasets/jdopensource/JoyAI-VL-Interaction) | 9个训练标注JSON，共2,647,453,672 bytes；>4M为官方声明。本次小前缀读取75条完整记录 | question/response时间、回复文本；嵌入式delegation入口 | 原视频另找回；未知秒不擅自补负例；没有完整后台回执/结果回注 |
| [Venus HEARTBEAT](https://huggingface.co/inclusionAI/Realtime-Venus/tree/main/data/HEARTBEAT_Challenge) | 模型仓内实际含数据：127,371 train、5,200 dev；不是论文>2.8M全量。bin由ReferenceFS/Zarr索引读取 | T2显式音视频/音频发言时点；T1词/句与打断监督 | 当前图文前台会损失声学信息；任务状态、窗口记忆、交付和委派回执需补 |
| [Realtime-QA-100K](https://huggingface.co/datasets/OpenMOSS-Team/Realtime-QA-100K) | 实取viewer确认100,000条；属于MOSS-Video-Preview上游，不是MOSS-VL-Realtime本体0.56M。CC-BY-NC-4.0 | 逐帧时间、显式silence与回答更新 | 视频仅给YouTube引用；跨帧回复需重组并重新定时；无当前记忆/工具gold |
| [MMDuet2-data](https://huggingface.co/datasets/wangyueqian/MMDuet2-data) | SFT/RL目录分开；已核RL表train7,972、validation883，不能当作全部SFT规模 | SFT显式NO REPLY；RL回答与评分容许窗 | 容许窗不压成唯一开口点；工具状态与窗口记忆仍缺 |

OneStreamer混合语料已经包含JoyAI/JoyVL、MMDuet2、StreamForest等上游，不应将各库规模直接相加。先按原始来源、视频ID/hash、片段时间基和问题/回复去重，再按视频/场景分组留出。

### 获取建议

```bash
python scripts/fetch_dataset.py --list
python -m pip install -e '.[datasets]'
# 只预览，不下载；可以反复指定--files。
python scripts/fetch_dataset.py --dataset onestreamer --files README.md
python scripts/fetch_dataset.py --dataset venus --files 'data/HEARTBEAT_Challenge/*'
```

真正下载时增加 `--download --output /mnt/ego-data/...`，并选择具体小文件。默认128MiB预算会阻止意外拉取大量分片；确认容量后才显式调整 `--max-bytes`。官方card的下载只是验证来源访问，不代表已取得训练数据或媒体。

JoyAI当前viewer有异构response cast错误，原始文件仍可直接读；background.response可能嵌套，时间可能是字符串。官方 `datasets/convert_data.py` 会补未列秒为silence，属于作者转换政策，不能称作原始逐秒人工gold。

HEARTBEAT应优先使用官方 [examples/heartbeat_access.py](https://huggingface.co/inclusionAI/Realtime-Venus/blob/main/examples/heartbeat_access.py) 和索引，限制`max_rows`。它使用fsspec、Zarr v2、NumPy、PyArrow；需要时在数据处理环境单独安装，而不把这些重量依赖加入harness运行环境。原始二进制音视频随该数据打包，读取小标注不需要先下载全部bin。

## 有限制或未核实完整开放

| 来源 | 处理方式 |
|---|---|
| [TimeChat-Online-139K](https://huggingface.co/datasets/yaolily/TimeChat-Online-139K) | 有训练QA与帧caption，但原始LICENSE限定非商业学术研究并禁止再发布/托管。只在许可允许的本地环境使用；本Git仓库不包含任何原始或派生问答/caption。 |
| [MOSS-VL-Realtime](https://github.com/OpenMOSS/MOSS-VL) | 未核实到对应0.56M本体语料完整可下载。205社区来源清单不是已统一、可直接训练的语料；demo全silence占位不能当gold。 |
| [MiniCPM-o4.5](https://github.com/OpenBMB/MiniCPM-o-Demo) | 核实了权重、推理代码和demo输入，没有核实完整同版本原生全双工训练集。text_min_length/has_audio等测试断言不提供golden回答。 |

数据标注、上游视频和模型可能有不同条款。OneStreamer/JoyAI等根metadata的许可证不自动替代全部上游媒体许可；尤其不能由模型仓Apache-2.0推定其中所有第三方数据都可以重发布。具体记录见机器可读目录的license_notes。

## 当前评测适配器

| 基准 | 获取与用途 | 仓库中的入口 |
|---|---|---|
| [Wearable AI / EgoProactive、EgoConv、EgoLongQA](https://huggingface.co/datasets/facebook/wearable-ai) | 按官方权限获取700例验证标注/视频；保持评测身份，原片无音轨 | `python -m streaming_agent.wearable`，sources模板 `data/wearable.sources.example.json` |
| [EgoLife / EgoLifeQA](https://huggingface.co/datasets/lmms-lab/EgoLife) | A1_JAKE 500题评测与原始分片；保持录制空档与20fps时钟，答案/证据不进模型输入 | `streaming_agent.egolife`的扫描/计划/单题API |
| [EgoMemReason](https://github.com/Ziyang412/EgoMemReason) | 公共问题，依赖匹配EgoLife原片；按官方方式评分，问题文件不是训练集 | `streaming_agent.egomemreason` + `recording_eval.run_recording`；评分模块 `egomemreason_scoring` |
| [OVO-Bench](https://github.com/JoeLeelyf/OVO-Bench) | 官方标注/视频/评分代码；本地完整标注展开为3,035评测项，非原始视频数 | `streaming_agent.ovobench`的加载/计划/运行/评分API；外部测试用OVOBENCH_ROOT |
| [ESTP-Bench / EyeWO](https://github.com/zhangyl4/EyeWO) | 未来回答时机基准，使用官方SQ/CQ标注、原始视频和匹配/评分函数 | `streaming_agent.estp`与`estp_scoring` API |

这些是协议适配器，不包含官方评测源码、隐藏答案、评测账号或视频，也不保证每个模块都提供独立CLI。先对照其函数接口准备官方数据。

Wearable CLI示例，先复制并填写sources模板中的实际目录和官方run_evaluation.py路径：

```bash
cp data/wearable.sources.example.json configs/wearable.sources.local.json
python -m streaming_agent.wearable inventory \
  --sources configs/wearable.sources.local.json --output /mnt/ego-runs/inventory.json
python -m streaming_agent.wearable prepare-missing \
  --sources configs/wearable.sources.local.json --sample-fps 1 \
  --output /mnt/ego-data/prepared
python -m streaming_agent.wearable run \
  --sources configs/wearable.sources.local.json --config configs/local.json \
  --task egoproactive --max-samples 1 --frame-batch 1 --concurrency 1 \
  --output /mnt/ego-runs/egoproactive-smoke
```

`prepared_roots`须包含prepare-missing所用的输出根目录。不要把现有benchmark题目/参考答案、时间定位证据或官方字幕混入训练输入。

## 到harness训练数据还差什么

目前没有统一SFT exporter/trainer。建议先构建带来源的中间事件：媒体manifest、可信用户请求、source时点、原始回答、适配政策、未监督字段和train/eval身份，再通过harness重放生成状态。

1. 普通轮可复用speech和部分响应时机；speech.text/focus与任务ID/mode/add/terminate的包装要标为规则派生，当前没有trigger/rearm。
2. 按实际图像预算和完整窗口策略，用本窗已观察原图重新标独立记忆调用的活动ID、稀疏修改、交互、实体和代表帧，不能每帧caption直接套memory。
3. 在真实执行器中采集retrieve→inspect→回答、Pi工具执行/失败/晚回、取消/焦点以及实际发言交付。文字“我去后台处理”不产生工具回执。
4. 分开验证文件可读、JSON结构、视觉/时间因果、运行状态和实际收益。小样本结构通过不是整个数据集可转换率。
