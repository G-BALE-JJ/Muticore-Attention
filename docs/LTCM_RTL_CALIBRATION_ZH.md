# 单 worker LTCM 管理器 RTL 与 SST 校准

SystemVerilog 控制器管理 2 MiB 数据 SRAM 对应的 512 个 4 KiB 页和 64 个目录项。每对象最多 4 或 8 段，以 21 位末字节偏移检查访问边界。RTL 管理位图、目录、4 项翻译缓存和访问保护计数。数据读写仍由外部 SRAM 接口和 SST 的 GM 数据通路负责。

## 接口和计时

- 分配入口接收一条事务头，再逐拍接收对象描述符。事务最多容纳 16 个描述符，包括仅用于进展保护试算的描述符。事务头说明新增目录项数。分配器用试算位图选择连续区间或按长度选段，整批通过后逐项写目录，最后统一发布 grant。DMA 与工作区共用分配入口。系统端由现有运行时调用次序仲裁，worker 常规 tick 先提交 DMA，后派发计算任务。
- 翻译入口每次处理一笔请求，返回一个或多个物理区间。接纳时固定该笔请求所见的段映射，并将访问计入在途额度。响应未被接收时保留结果并拉低入口 ready。关闭禁止后续 pin，最后一次 unpin 后才允许回收。
- 回收每 cycle 归还一页。在分配事务之间，已经可以回收的对象优先使用位图，目录项在其最后一页归还时释放。保留计数覆盖从 pin 接纳到真实 SRAM 或 DMA 完成，不以页表查找完成作为回收条件。
- SST 用同一分配/翻译算法的操作次数推进时序。当前同步 C++ API 可在调用时返回失败原因，分配入口按 RTL 的处理耗时保持忙碌。这个模型的端到端结果仍保留调用方对失败结果的提前可见性。带输出反压的 RTL 接口以独立测试台验证，SST 调用方自动接收管理器响应。

Verilator 4.038 在两种几何上测得以下周期。分配延迟从事务头被接纳算到 grant 可用，表中连续接纳间隔假设响应及时接收且同时无回收。

| 操作 | 测量值 |
|---|---:|
| 单页分配 | 7 cycles |
| 连续单页分配最小接纳间隔 | 8 cycles |
| 单段翻译缓存命中 | 1 cycle |
| 未命中且第一段匹配 | 1 cycle |
| 测试中的跨两段未命中 | 3 cycles |
| 回收一个已可回收的页 | 1 cycle |

多段分配按实际描述符、扫描的自由段、选中的段及写目录次数计费。微测包含满页表、满目录、成组失败回滚、保护与认领、4/8 段碎片边界、对象扩展、页尾越界、旧代句柄、pin 与关闭，以及翻译与分配并行。随机测试和定向测试生成的 RTL 轨迹由 SST 管理器重放。4 段和 8 段分别匹配 3,996 和 4,007 个事件，并逐项核对 3,224 和 3,232 次物理页归还的页号和周期。

## 综合

完整控制器在 Yosys 0.23 和 ABC 的通用门映射下通过结构检查。这里把元数据阵列映射成逻辑和触发器，数据 SRAM 在控制器之外。

| 最大段数 | 通用单元数量 | 最长拓扑路径（逻辑级） |
|---|---:|---:|
| 4 | 155,584 | 126 |
| 8 | 207,083 | 131 |

4 段减少 51,499 个通用单元，约 24.9%。将顺序优先选择改为分层二分选择后，两种配置的最长拓扑路径从 208 级降到 126 和 131 级。修改前后的 Verilator 周期和物理页归还结果一致。目标工艺的面积、静态功耗和时钟裕量需要 Design Compiler 和目标库。本机未找到 `dc_shell`，仓库提供 [DC 脚本](../experiment/rtl/ltcm_manager/compile_dc.tcl)。

通用门结果可用同版本 Yosys 和 ABC 复现。

```bash
for segments in 4 8; do
    yosys -p "read_verilog -sv experiment/rtl/ltcm_manager/ltcm_manager.sv; \
        chparam -set SEGMENTS $segments ltcm_manager; \
        synth -top ltcm_manager -noabc; abc -g simple; check; stat; ltp -noff"
done
```

## Prefill 同构建对照

12 组真实后端仿真通过张量逐位、KV 精确、架构审计和页与目录项归还检查。每对运行使用同一二进制、程序镜像、任务 DAG 和目录几何。首 token 从请求开始计至结果写回确认。4 段和 8 段的校准组在三个长度上的首 token 周期相同。

| 长度 | 段上限 | 原时序（cycles） | RTL 校准（cycles） | 周期变化 |
|---|---:|---:|---:|---:|
| S65 | 4 / 8 | 2,472,703 | 2,501,694 | +28,991 |
| S512 | 4 | 4,675,085 | 4,667,053 | −8,032 |
| S512 | 8 | 4,660,832 | 4,667,053 | +6,221 |
| S1024 | 4 | 9,102,117 | 9,216,198 | +114,081 |
| S1024 | 8 | 9,129,660 | 9,216,198 | +86,538 |

以 8 段为例，校准使 S65、S512、S1024 的首 token 分别晚 1.17%、0.13%、0.95%。S1024 累计分配器忙时间增加 489,151 worker·cycles，HBM 总读写减少 27,619,328 B。不同 worker 的忙周期可重叠。首 token 和流量变化包含仲裁及分配时机对后续请求的反馈。逐组容量时间和已发布驻留量见 [结果汇总](../experiment/results/ltcm_rtl_20261209/summary.csv)。仿真清单记录的是优先编码优化前的 RTL 源文件，最终 RTL 重新跑过逐拍测试，校准周期规则一致。42 项 Python 回归与原有三组 SST 内存微测也通过。

## 复现

以下命令在 LLM 仓库根目录执行。标准 SST 组件继续使用工程本地构建。Verilator 可以使用 10 月 GM bank 验证留下的工具。

```bash
archive="$PWD/experiment/results/ltcm_rtl_replay"
prefix=/data/jjgong/.cache/gm-alignment-tools/verilator-4.038/usr
export VERILATOR_ROOT="$prefix/share/verilator"
python3 experiment/rtl/ltcm_manager/run_verilator.py \
    --verilator "$prefix/bin/verilator" --out "$archive/verilator"

python3 experiment/build.py
mkdir -p "$archive/sst-micro"
g++ -std=c++17 -O1 -shared -fPIC -Wno-deprecated-declarations \
    -I/local/sstcore/include -Isrc -Iexperiment/build \
    experiment/tests/ltcm_fragmentation.cc -Lexperiment/build \
    -Wl,--no-as-needed -lgolem -o "$archive/sst-micro/libltcmtest.so"
net="$PWD/build/hybrid-elements/src/sst/elements"
libs="$PWD/experiment/build:$net/merlin/.libs:$net/memHierarchy/.libs:$archive/sst-micro"
export LD_LIBRARY_PATH="$libs:/local/packages/dramsim3:$PWD/deps/ramulator2-2.1"
for segments in 4 8; do
    run="$archive/verilator/seg$segments"
    LTCM_TEST_GEOMETRY_SEGMENTS="$segments" LTCM_TEST_RTL_EVENTS="$run/events.txt" \
        LTCM_TEST_RTL_FREE_TRACE="$run/sst-ownership.csv" \
        /local/sstcore/bin/sst --no-env-config --lib-path="$libs" \
        experiment/tests/ltcm_fragmentation.py
done
python3 experiment/rtl/ltcm_manager/verify_results.py "$archive" --releases-only
```

端到端对照使用 `experiment/ltcm_geometry.py --segments 4` 或 `--segments 8`，校准组加 `--rtl-timing`。各形状两组重用同一标准输入、任务图和独立 oracle，采样通过 `GOLEM_LTCM_SAMPLE_OCCUPANCY=1` 启用。结果目录命名为 `runs/s<长度>-control<段数>` 和 `runs/s<长度>-rtl<段数>`。汇总运行 `python3 experiment/rtl/ltcm_manager/verify_results.py "$archive"`。
