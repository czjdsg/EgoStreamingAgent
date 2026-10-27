# 验证范围

```bash
python -m pip install -e '.[test]'
python -m unittest discover -s streaming_agent/tests -t .
python examples/scripted_smoke.py
python scripts/validate_bundle.py
```

测试使用构造帧、固定回复、临时数据库和mock HTTP，不调用付费模型或下载视频。这能验证协议、任务ID、任务/工具独立执行、交付、窗口记忆、代表帧、因果采样和服务封装；不证明模型识别、召回质量或真实时钟吞吐。

当前导出保留适用于最新合同的回归模块。原目录混合了多轮历史协议：完整发现522项时，62失败、39错误、3跳过；典型冲突是旧`hm_frames`表、已移除的手动写图和旧speech/任务状态假设。没有通过更改当前运行时去满足旧合同。冲突模块的TestCase未导出，仍被当前测试引用的构造辅助函数以 `fixtures_*.py` 保留。清单及最初检查计数见 [test-selection.json](../artifacts/test-selection.json)。

OVO的两项外部集成测试需要取得官方标注与评分源码：

```bash
OVOBENCH_ROOT=/mnt/ego-data/OVO-Bench \
  python -m unittest streaming_agent.tests.test_ovobench
```

没有该数据时会显示skip，而不是伪造通过。`scripted_smoke.py`同样明确标记SCRIPTED，并验证回答实际交付前没有正式提交。

`artifacts/source-snapshot.json`记录原始当前源码hash，`artifacts/verification.json`记录本次导出验收。GitHub Actions配置了Python3.11/3.12/3.13；本地实际执行的版本以验收文件为准，不能把配置矩阵当成已经运行的结果。
