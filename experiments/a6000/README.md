# A6000 实验源码

这些脚本对应 IPIBench、EgoProactive、EgoLongQA、HD-EPIC 和 HubEgo 的实测运行。仓库根目录的 `streaming_agent/` 是合并后的 harness。各次实验的脚本保留当时的模型名、抽帧方式、端口和运行目录，便于把轨迹与产生它的代码对应起来。

| 目录 | 用途 |
| --- | --- |
| `flash/` | Flash 服务上两项基准的评测、运行交接和 IPI 窗口计分 |
| `paired_27b/` | 三组 27B 服务的部署交接、并发评测与恢复 |
| `egolongqa_download/` | 从已获授权的数据源下载 EgoLongQA |
| `egolongqa_first100/`、`egolongqa_all700/` | 首批 100 题评测和复用首批结果的完整 700 题评测 |
| `egolongqa_analysis/` | 检索回执、原帧和失败案例导出，换窗延迟、前缀缓存及 9B 对照 |
| `hd_epic/` | P07 三天的抽样及全量回放、逐日画像沉淀和审计导出 |
| `hubego/` | 两位佩戴者的素材选择、跨日回放、四档推理强度对照和画像导出 |

重放历史实验时，评测入口读取原运行目录里的配置、官方标注和数据文件。服务器端脚本使用 A6000 原部署的 `/mnt/lc_share/czj` 布局，其中 `runs/` 保存各次运行和固定的 harness 副本，`benchmarks/` 保存基准和视频。首次运行的筛选结果也是后续扩展实验的输入。带 SSH 的客户端脚本使用本机已有的 `A6000` 主机配置。

单独运行框架和离线测试的入口见[项目说明](../../README.md)。日级画像通过 `python -m streaming_agent.profile_consolidation` 运行，数据布局、原帧引用和增量更新规则见[框架设计](../../docs/ARCHITECTURE.md)。
