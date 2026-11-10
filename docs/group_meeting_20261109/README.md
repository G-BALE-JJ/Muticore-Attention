# 组会 PPT：11/2–11/9

## 当前修订版

原四页压缩为三页，另增一页 SFU / TE 架构重构，合计仍为四页：

1. 平台闭环与实验认识（原平台页和回退实验页合并）。
2. **SFU / TE 专页**：32-lane FP16 ALU、4 special banks，各 bank 的 EXP / SiLU / SQRT / RCP ROM，以及 TE 独占的 FP32→FP16 转换单元。
3. 三组独立配对收益：短序列映射、片上驻留、大 N Decode GEMV。
4. 最新完整规模重构验收与后续计划。

原版 PPTX、PDF 和生成脚本保留在 `archive_v1/`。

## 文件

- `LLM_Dataflow_Weekly_20261109.pptx`：4 页可编辑版本，16:9。
- `LLM_Dataflow_Weekly_20261109.pdf`：渲染检查与放映备份。
- `overview.png`：四页总览。
- `slide-1.png` 至 `slide-4.png`：逐页预览。
- `SPEAKER_NOTES.md`：详细说明、配置、数值边界和证据；同样已写入 PPT 演讲者备注。
- `build_slides.py`：可重新生成 PPT 的 Python 源码，依赖 `python-pptx`。

正文文本、流程图、箭头、对照条形图均为 PowerPoint 原生对象，可直接修改文字、位置、颜色与大小，没有整页图片。条形图使用可编辑形状绘制，各组按自己的对照缩放，未混用横轴尺度。

字体使用 Noto Sans CJK SC（思源黑体对应系列）。Mac 上建议安装该字体以保持换行；也可在 PowerPoint 中统一替换为本地中文字体，并检查页面。PDF 已固定渲染效果，可直接作为放映备份。

数据来自制作计划及最新正式验收 `prefill-decode-hybrid/experiment/optimized_dataflow_20261109/acceptance.json`。最新绝对延迟与此前三组独立配对收益分开呈现；旧失败运行不作加速比基线。全部加速器延迟为 cycles。

## 2026-11-10 算子占用与下界统计

[完整分析报告](operator_analysis/REPORT.md)分别列出 Prefill / Decode 的 QKV、WO、Gate/Up、Down、LM Head、Attention 占用，提供计算与内存端点流量下界，以及 PNG / PDF / SVG 图和 CSV / JSON 数据。所有延迟单位为 cycles；占用图不包含时间利用率。

## 2026-11-10 Decode 流水正式对照

[完整报告](decode_pipeline_20261110/REPORT.md)：同构建、固定资源的五组端到端对照。选定仅 Decode 逐 TU 流水，不合并搬运；平均 TPOT 下降 2.65%，端到端下降 0.53%，TTFT 不变。Prefill LM Head 的 N 并行候选因回退未采用。
