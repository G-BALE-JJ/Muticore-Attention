# 组会 PPT 演讲者备注

对应 LLM_Dataflow_Weekly_20261109.pptx，约 7–9 分钟。

## 第 1 页

本周完善了 Prefill–Decode 执行闭环。Prefill 生成实际 token，下一步 Decode 用它读取 embedding，并在同一 KV 基址追加。真实链路为 LTCM/GlobalMemory → Merlin → Directory → MemController → Ramulator2。每 worker 固定 64 TU、4 special banks、32 FP16 ALU。TE 持有唯一的 FP32→FP16 转换器：32 lanes、latency 2 cycles、II 1、最多 2 beats；2 cycles 是架构假设。SFU v5 ROM 88 KiB/worker。转换器模型补全不属于纯软件加速。当前为单请求，切换阶段仍排空。
来源：prefill-decode-hybrid/experiment/README.md；architecture_20261109/REPORT.md；最新 optimized_dataflow_20261109/REPORT.md。

合并后的实验认识：
三组是分别开展的同构建正式Prefill配对。Softmax：control 7,935,248.75，stream 7,959,663.75cycles（+0.3077%），用户选择保留stream作为未来研究起点，不称其加速。FFN ACK数据流：7,959,663.75→8,296,331.75cycles（+4.23%）。非抢占C-tile调度：7,959,663.75→8,311,855.75cycles（+4.42%）；新增input-wait park与C scratch流量为0，不表示所有C流量消失。不能把后两项候选差值作为严格同构建三步消融，也没有把所有回退定位到唯一瓶颈。小N完整模型：prompt17/decode2/H256/FFN256/V128，4workers，serial_n Decode67,639cycles，parallel_n_prefetch74,661cycles（+10.38%）。N128/256按64列分块只有2/4个输出tile，分到4worker每worker至多1TU。这些结果说明形状与端到端共享资源约束同等重要，为依赖调度和片上复用重构提供研究动机；不将其作为最新正式规模的性能对照。

## 第 2 页

SFU重构将基础算术与特殊函数资源明确拆分。当前worker固定64TU、32lane FP16 ALU、4独立special banks，ALU执行Add/Sub/Mul/Fma/Compare/Max/Min/Neg/Abs，归约使用已有ALU与存储资源，没有额外归约硬件。每bank包含4类独立单读ROM：EXP8192B（负区间与正区间各1024段，base/delta FP16 packed），SiLU4096B（1024段），SQRT4096B（2048归一化尾数/指数奇偶项），RCP6144B（三组1024舍入子表）；合计22528B=22KiB/bank，4bank90112B=88KiB/worker。EXP/SiLU采用Q0.8区间分数PWL，FP16输出舍入；SQRT和RCP使用各自查表规则，不能将全部表称为同一PWL算法。RSQRT删去独立表，使用FP16 SQRT再FP16 RCP。RMSNorm仍使用既有SQRT和divide路径，不称全部除法由RCP实现。不同函数独立日历，online和vector EXP共享同一EXP读日历。一个向量token的元素读按单端口逐次完成；4banks不意味着每函数每bank无限端口。ROM大小仅指表数据，不是综合面积。
TE从原WorkerCommandProcessor更名，独占唯一FP32→FP16转换器，拥有队列、仲裁、时钟事件、在途beat和统计；SFU只有非拥有服务接口和依赖上下文，内部转换器数0。32元素/beat、latency2cycles、II1cycle、depth2，RNE和渐进下溢，必须在FP32 score读ACK后转换完成再进行FP16 scale/mask。原生FP16输入不重复转换，算术结果舍入照旧。2cycles是架构建模假设，尚无RTL综合验证。不增加payload FIFO、SRAM容量或独立内存端口。转换建模和ROM数值契约修订不能直接表述为同硬件软件加速。SiLU v5当前最大绝对误差预算0.001，历史实测0.0009765625，旧0.0005预算失败保留为历史记录。正式TE迁移后Y/Norm/logits与迁移前显式转换快照逐位一致。
来源：20261104_worker_math_revision/SPEC.md；20261107_single_port_lut/REPORT.md；20261109_te_conversion/REPORT.md；prefill-decode-hybrid/experiment/architecture.py。

## 第 3 页

每组图形按自身对照缩放，百分比不能累加。1）短序列真实 NoC/HBM，prompt17、hidden/FFN/vocab2048、1层、4workers：row_m 4,206,720 → adaptive_2d 1,256,229 cycles；185/185张量逐位一致，逻辑MAC数相同。旧映射17行切成5/5/5/2行，各worker算完整N；新映射每worker算17行但不同N区间（N2048时各512列）。M≤64切N，M>64按最多64行切M。ReuseWindowGemm仍复用A：最多4个N tile共享输入窗口，K window默认最多32个64元素tile，保留权重预取及部分和。2）上游固定资源S1024/H2048/FFN8192/L2/V128256，16workers；驻留组合7,954,167.75 → 7,692,431.75 cycles（3.291%），边界token-ID DMA到最终logits ACK，不能将组合收益全归因删除DMA。3）纯GEMV，M1/K128/N16384，真实网络，固定每worker64TU，仅软件预算1→64，120,456→76,618cycles，降低36.39%，边界首GEMV派发到最终manager completion。不是完整token加速。三个实验不同版本与配置，不作累计曲线。详细来源见页脚和制作计划。

## 第 4 页

本轮当前适配版本正式PASS，不表示主项目所有专用流水迁移完成。配置：单request，S1024/H2048/HQ32/HKV8/d64/FFN8192/L2/V128256，4manager/16workers/1024TU，每TU64CU，4HBM节点每节点2GiB，合成权重。完成Attention独立作业负载排布、producer/consumer DAG（454,905依赖）、单worker有界LTCM驻留（46,312输出）、稳定64行所有权、相邻同worker/同形状Add→Norm交接、既有A prefetch/early A/B window bridge，Decode parallel_n_prefetch，eager final norm。现有驻留区域共786432B/worker，无额外容量/端口；跨worker和KV保留HBM。实际驻留读取1176651264B、写入422184448B，不直接等于HBM净节省。
验收66783/66783张量、968281347值逐位一致；KV有效区、前缀、未用区一致。token=[5124,24428,60750]。TTFT44550922cycles，两步Decode11114247cycles，分别5555623/5558624cycles，平均TPOT5557123.5cycles/token，首步含56cycles切换；端到端55665169cycles。计时HBM prompt准入到最后token manager completion，含ACK与phase排空；排除初始化/tokenizer/CPU指令和宿主wall time，1000ticks/cycle。利用率按TU真实start/done×group TU数/阶段cycles/1024，不是有效MAC效率，Prefill4.431298%、Decode0.107970%、整链3.568091%，峰值416/128TU。
旧122885456cycles运行未通过数值/KV验收，最早偏差来自FP32→FP16 exponent=-25下溢边界，正式前修复，不能算严格加速比。下一步同构建重跑正确基线。尚未完整迁入：专用FFN producer/down分组流水、跨worker PV→Wo直接片上handoff、全部层输出/残差驻留。保留Hybrid tile64 Attention数值契约，不静默替换为上游8+8 PV-window。
来源：prefill-decode-hybrid/experiment/optimized_dataflow_20261109/REPORT.md；acceptance.json；formal/{validation,performance,tu_utilization,provenance}.json。
