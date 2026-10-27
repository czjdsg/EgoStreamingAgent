# 数据存放

Git只保存 `datasets.json` 与 `.sources.example.json` 模板，不保存数据集内容。`datasets.json`记录2026-10-27审计时的来源与用途，不把声明规模当成本地全量数行。

将数据下载到新机器大盘，例如 `/mnt/ego-data/`，然后填写本机配置。代码仓库中的data子目录也默认忽略下载文件，但仍建议放到代码目录以外，方便控制存储和备份。

完整说明见 [docs/DATASETS.md](../docs/DATASETS.md)。
