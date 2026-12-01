# 验证范围

```bash
python -m pip install -e '.[test]'
npm ci --prefix streaming_agent/pi_backend --ignore-scripts --no-audit --no-fund
python -m unittest discover -s streaming_agent/tests -t .
python examples/scripted_smoke.py
python scripts/validate_bundle.py
```

测试使用构造帧、固定回复、临时数据库和本地/mock HTTP，不调用真实模型或下载视频。Pi集成测试使用真正的官方SDK，在本地fixture端点上执行write/read/bash、图片传递、鉴权、并发隔离和取消；不证明真实模型质量。Node.js需要>=22.19。SDK未安装时，Pi测试明确skip；CI会安装锁定SDK后执行。

以下模块数量与验收文件描述2026-11-03迁移快照；当前协议31在此基础上新增回归。该次导出保留46个测试模块。延续前次快照对21个历史冲突模块的处理：只保留被引用的 `fixtures_*.py` 辅助函数，不导出这些旧TestCase。2026-10-27的完整开发目录基线是522项、62失败、39错误、3跳过；这是历史记录，不是本次协议30的全目录结果。

本次保留模块的首次检查发现18条旧合同断言，以及13条缺少外部IPI数据资源guard的错误。已为后者添加显式可选资源检查；18条旧断言保留原测试正文并显式skip，逐条注明原因和替代的当前测试模块。它们涉及旧trigger/rearm、同轮记忆写入、用户专有任务授权及固定调用顺序；不能计为通过。详见 [test-selection.json](../artifacts/test-selection.json)。没有修改运行时去满足这些旧断言。

新增当前合同检查覆盖：独立记忆调用、活动ID与稀疏修改、按能力生成提示词、可读schema、直接任务发言、检索匹配子项、活动/交互原图读取、Pi委托，以及IPI输入和评分。

OVO的两项外部集成测试需要取得官方标注与评分源码：

```bash
OVOBENCH_ROOT=/mnt/ego-data/OVO-Bench \
  python -m unittest streaming_agent.tests.test_ovobench
```

没有该数据时会显示skip，而不是伪造通过。`scripted_smoke.py`同样明确标记SCRIPTED，并验证回答实际交付前没有正式提交。

IPI官方标注与评分源码也由外部提供，目录内应有 `Benchmark/` 和 `Evaluate/`：

```bash
IPIBENCH_ROOT=/mnt/ego-data/IPI \
  python -m unittest streaming_agent.tests.test_ipibench streaming_agent.tests.test_ipibench_window_hits
```

Pi SDK装在包外时，可用 `STREAMING_PI_TEST_PACKAGE_DIR` 指定安装目录，`STREAMING_PI_TEST_NODE` 指定node可执行文件。此次本地验收复用了已有的锁定SDK和IPI源码，未把它们打入Git；OVO和ESTP外部官方数据测试仍按资源可用情况明确跳过。

`artifacts/source-snapshot.json`记录原始当前源码和导出文件hash，`artifacts/verification.json`记录本次实际结果，包括各模块通过数、跳过原因、smoke与wheel校验。GitHub Actions配置了Python3.11/3.12/3.13和Node22；本地实际版本以验收文件为准，配置矩阵不代表已全部运行。

协议31新增检查覆盖：显式单/多任务发言与空focus闲聊、拒绝tasks.focus、每轮最多一个公开工具、慢工具不阻塞下一帧、工具完成不自动续调模型、skip不提交部分动作、共享数据库恢复隔离、命名checkpoint清理隔离，以及帧缓存源文件身份校验。旧测试中的构造回复同步到本版合同；历史验收文件保留原始记录。

EOF回归覆盖最后一批恰满窗口时不写记忆、连续工具链直到无工具、末帧时间冻结、尾声答案交付与保存、无工作不增调模型、失败与取消、保存恢复，以及三种记忆模式的EOF合同和实际HTTP schema。

RGB筛帧回归覆盖连续静态帧、2秒刷新、局部文字/颜色/单像素变化、缓慢累积变化、重复事件、输入尺寸变化、解码失败、迟到帧、提问补图、EOF保留、时间/决策机会不减少，以及checkpoint续接。

真实视频审阅使用 `python -m streaming_agent.rgb_audit --manifest /mnt/ego-data/rgb-selection.json --output /mnt/ego-runs/rgb-review`，可用 `--config configs/rgb-filter.example.json` 指定参数。manifest含 `clips` 数组，条目使用 `{id,query,kind:"ipi",directory,start,end}`、`{id,query,kind:"cache",root,manifest}`，或 `{id,query,kind:"video",source_video,start,end,fps}`。输出为逐帧JSON、完整输入/保留输入交互页面、被过滤帧与局部细节放大对照图，另含不带局部保护的全局差分对照。人工审阅结论需单独记录，工具不会自动宣称无信息损失；它不调用语言模型，也不输出benchmark得分。
