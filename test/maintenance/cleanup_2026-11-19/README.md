# 2026-11-19 仿真产物清理

本轮只删除明确可重建、且不属于当前验收证据的三类内容：

- `experiment/results/`：旧的 ad hoc 试跑结果；
- `experiment/s1024_attribution_20261117/interrupted_20261117/`：明确中断的试跑；
- 工作区内所有 `__pycache__/`：Python 可重建缓存。

未删除源码、报告、配置、当前 S256/S512/S1024 baseline/selected 证据、已选方案及其验证文件。具体路径和字节数见 `deleted_manifest.json`。
