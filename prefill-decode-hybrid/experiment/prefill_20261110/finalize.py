"""Validate fixed-resource S=512 comparisons and publish measured results."""
import csv
import hashlib
import json
import mmap
import struct
import sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from tu_utilization import summarize
from weight_layout import unpack_nk

VARIANTS={'S512_control':'原规则','S512_packed_retain':'连续权重 tile＋A 复用',
          'S512_exact':'再修正切片依赖','S512_exact_n_split':'再启用空闲 worker 的 N 分列'}


def verify_oracle(base,path):
    """Prove the layout transformation preserves the original independent oracle."""
    manifest=json.loads((path/'manifest.json').read_text())
    names=set(manifest['config'].get('packed_weight_tensors',[]))
    tensors=sorted((t for t in manifest['checks'] if t['name'] in names),key=lambda t:t['address'])
    for filename,header in [('golden.bin',0),('program.bin',32)]:
        size=(base/'golden.bin').stat().st_size
        with (base/filename).open('rb') as a,(path/filename).open('rb') as b:
            with mmap.mmap(a.fileno(),0,access=mmap.ACCESS_READ) as aa,mmap.mmap(b.fileno(),0,access=mmap.ACCESS_READ) as bb:
                previous=0
                def same(lo,hi):
                    for off in range(lo,hi,1<<20):
                        end=min(hi,off+(1<<20))
                        assert aa[header+off:header+end]==bb[header+off:header+end],(path,filename,off)
                for t in tensors:
                    same(previous,t['address'])
                    n,k=t['rows'],t['cols']
                    for row in range(0,n,64):
                        address=header+t['address']+row*k*2
                        x=np.ndarray((64,k),dtype='<u2',buffer=aa,offset=address)
                        y=np.ndarray((64,k),dtype='<u2',buffer=bb,offset=address)
                        assert np.array_equal(x,unpack_nk(y,64,k)),(path,filename,t['name'],row)
                        del x,y
                    previous=t['address']+n*k*2
                same(previous,size)
    return 'PASS: every initialized/oracle byte unchanged except reversible in-place static weight permutations'


def main():
    records=[];base=HERE/'S512_control'
    base_prov=json.loads((base/'provenance.json').read_text())['sha256']
    binaries={k:v for k,v in base_prov.items() if k.endswith('.so')}
    assert binaries
    base_manifest=json.loads((base/'manifest.json').read_text())
    base_config=base_manifest['config']
    fields=('prompt','hidden','intermediate','vocab','layers','managers','workers','heads','kv_heads','dim','hbm_node_mib','architecture','ltcm')
    for name,label in VARIANTS.items():
        path=HERE/name
        assert not (path/'INCOMPLETE.json').exists()
        v=json.loads((path/'validation.json').read_text());assert v['passed'] and v['cache_exact'] and v['architecture_audit']=='PASS'
        m=json.loads((path/'performance.json').read_text());manifest=json.loads((path/'manifest.json').read_text())
        for key in fields:assert manifest['config'][key]==base_config[key],(name,key)
        assert manifest['tokens']==base_manifest['tokens']
        prov=json.loads((path/'provenance.json').read_text())['sha256']
        assert {k:prov[k] for k in binaries}==binaries,'Compiled simulator libraries differ'
        proof=verify_oracle(base,path)
        u=summarize(path)['phases']['prefill']
        timing=json.loads((path/'host_timing.json').read_text())
        config=manifest['config']
        records.append(dict(variant=name,label=label,prefill_cycles=m['ttft_cycles'],
            tu_busy_cycles=int(u['tu_busy_cycles']),tu_utilization_percent=u['compute_utilization_percent'],
            peak_tus=u['peak_simultaneously_computing_tus'],total_cycles=m['total_latency_cycles'],
            decode_cycles=m['decode']['latency_cycles'],hbm_read_bytes=m['prefill']['hbm_read_bytes'],
            hbm_write_bytes=m['prefill']['hbm_write_bytes'],tensors=v['total_tensors'],passed=True,
            oracle_equivalence=proof,dependency_edges=manifest['dataflow']['dependency_edges'],
            options={k:config.get(k,False) for k in ('packed_weights','retain_prefill_input','exact_dependencies','prefill_n_split')},
            host_timing=timing))
    assert len({r['tu_busy_cycles'] for r in records})==1,'Work/compute timing changed'
    baseline=records[0]
    for r in records:r['prefill_reduction_percent']=100*(baseline['prefill_cycles']-r['prefill_cycles'])/baseline['prefill_cycles']
    selected=min(records,key=lambda r:r['prefill_cycles'])
    result=dict(unit='cycles',shape={k:base_config[k] for k in fields if k not in ('architecture','ltcm')},
        contract=base_config['architecture'],same_compiled_libraries=binaries,records=records,selected=selected['variant'],
        selection='Lowest complete Prefill/TTFT latency among bitwise accepted fixed-resource candidates; not a proof of global optimality')
    (HERE/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    with (HERE/'comparison.csv').open('w') as f:
        cols=['variant','prefill_cycles','tu_busy_cycles','tu_utilization_percent','peak_tus','hbm_read_bytes','hbm_write_bytes','prefill_reduction_percent']
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows({k:r[k] for k in cols} for r in records)
    flags=' '.join('--'+k.replace('_','-') for k,v in selected['options'].items() if v)
    (HERE/'selected_config.json').write_text(json.dumps(dict(shape=result['shape'],variant=selected['variant'],
        options=selected['options'],prefill_cycles=selected['prefill_cycles'],tu_utilization_percent=selected['tu_utilization_percent'],
        scope='S=512 formal workload only; retain original defaults for other shapes'),indent=2)+'\n')
    lines=['# Prefill S=512 固定资源优化验收','',
        '配置：S=512、hidden=2048、FFN=8192、2 层、32 Q heads / 8 KV heads、head_dim=64、vocab=128256；4 manager / 16 worker，每 worker 64 TU、每 TU 64 CU。保留原 HBM/NoC、LTCM 容量和端口、TE 转换器与 FP16 数值契约。',
        '', '## 正式结果','',
        '| 策略 | 完整 Prefill / TTFT cycles | TU 计算利用率 | 峰值 TU / 1024 | Prefill 延迟下降 |',
        '|---|---:|---:|---:|---:|']
    for r in records:lines.append(f"| {r['label']} | {r['prefill_cycles']:,} | {r['tu_utilization_percent']:.6f}% | {r['peak_tus']} | {r['prefill_reduction_percent']:.3f}% |")
    lines+=['',f"选定：**{selected['label']}**。相对本轮同构建原规则，Prefill 延迟下降 **{selected['prefill_reduction_percent']:.3f}%**。",
        '', '## 实现与正确性','',
        '- 将完整静态投影权重从 [N,K] 原地排列为 [N/64,K/64,N64,K64]，每个 64×64 tile 连续 DMA。权重容量不增加；尾形状保留原布局。真实 DMA 仍通过原 16 个 landing slot、LTCM 端口、Merlin 和 Ramulator2。',
        '- 当完整 K 输入已装进原 A scratch 后，跨 N 窗口保留该副本，避免重复读取/写入；大 K 放不下时保持原路径，不添加缓存或 operand context。',
        '- 原依赖图只比较矩阵切片的地址包围区间，对不同列产生虚假的 RAW/WAR/WAW。新候选在同一物理 tensor 的可证明对齐矩形上精确判断重叠，其他 strided 视图继续保守处理；保留真实依赖、每 worker 顺序、phase 排空、KV 可见性和 ACK。',
        '- S=512 的 8 个 64-row 投影块原来通常只占 8 worker。N 分列候选把互不重叠输出交给空闲 worker，保留每组 M=64 和每输出 K 累加顺序；跨 worker 数据仍走真实 HBM。',
        f"- 每个正式候选均通过 **{selected['tensors']:,} 个张量逐位校验**、KV 完整性和架构审计；生成 token 一致。另独立还原所有 packed 权重，逐字节核对原输入/原 oracle；所有非权重输入与期望输出完全不变。",
        '- 四个对照使用完全相同的编译库。Python 调度/布局开关及不同版本源码哈希均保存在各目录 provenance.json；不把调度图变化称为二进制资源变化。',
        '- TU 忙周期总量在全部候选间严格相等；利用率提高来自阶段缩短/排布改善，没有增加模拟计算工作或更改 TU 计算延迟。',
        '', '## 测量边界和局限','',
        '- Prefill/TTFT：HBM prompt 准入到首个 greedy token 写回 ACK 并由 manager 收到完成，包含 embedding、全部两层算子、final norm、LM head 和调度/搬运。',
        '- TU 利用率 = 实际 TU start/done 区间的 TU-cycles 之和 / (完整 Prefill cycles × 1024 TU)。1000 simulator ticks/cycle；不把 worker busy 或空间分配当成计算利用率。',
        '- 此次只选择本 S=512 形状下通过验收的最低 Prefill 延迟，不宣称已达到全局最优或阵列饱和。FFN producer/down、Attention 与 Wo 的更深流水仍需单独建模和验收。',
        '- S=1024 的探索测试按用户改为 S=512 的要求中止，带 INCOMPLETE.json；不计入性能结论。粗依赖 N 分列诊断同样未计入。',
        '', '## 宿主 wall time（秒）','',
        '这些是独立宿主耗时，不是加速器延迟。正式测试并发执行，因此不可直接视为独占机器上的速度比较。准备包括序列化/复制、构建检查和 HBM 图像准备；不含初次 oracle 生成。',
        '', '| 策略 | 准备 | SST 仿真 | 输出收集 | 校验 | 合计 |','|---|---:|---:|---:|---:|---:|']
    for r in records:
        t=r['host_timing'];lines.append('| '+r['label']+' | '+' | '.join(f"{t[k]:.2f}" for k in ('preparation','simulation','output_collection','validation','total'))+' |')
    lines+=['','## 复现选定策略','','```bash','cd /data/jjgong/LLM/prefill-decode-hybrid',
        'HYBRID_HOST_FP16_SIMD=1 HYBRID_REFERENCE_BACKEND=simd OMP_NUM_THREADS=8 \\',
        'GOLEM_CRITICAL_PATH_TRACE=1 GOLEM_RESOURCE_TRACE_DOMAINS=array \\',
        'python3 experiment/run.py --optimized-dataflow --backend real --managers 4 \\',
        '  --prompt 512 --decode 2 --layers 2 --heads 32 --kv-heads 8 --dim 64 \\',
        '  --intermediate 8192 --vocab 128256 --hbm-node-mib 2048 \\',
        '  --decode-mapping parallel_n_prefetch --gemv-pipeline \\',
        f'  {flags} \\',
        '  --sim-timeout 86400 --max-cycles 10000000000 \\',
        '  --out experiment/results/prefill_s512_selected','```','',
        '常规运行可关闭 GOLEM_CRITICAL_PATH_TRACE，避免大量诊断日志；如需重新计算原生 TU 利用率，则保留 array 跟踪。',
        '', '证据：comparison.json / comparison.csv / selected_config.json；各 S512_* 正式目录中的 validation.json、architecture_audit.json、performance.json、tu_utilization.json、host_timing.json、provenance.json 和真实 HBM 输出。','']
    (HERE/'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
