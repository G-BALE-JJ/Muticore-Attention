#!/usr/bin/env python3
"""Hybrid acceptance suites and TU utilization analysis."""
import argparse
import csv
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from architecture import CONTRACT
from build import ROOT, BUILD
from decode_gemv import run_gemv, validate_gemv
from metrics import summarize_tu_utilization
from sst_log import read_sst_log
from run import run

EXP = ROOT / 'experiment'
RESULTS = EXP / 'results'


def run_regressions():
    subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'experiment/tests', '-v'],
                   cwd=ROOT, check=True)
    with tempfile.TemporaryDirectory(prefix='hybrid-control-') as temp:
        binary = Path(temp) / 'control_test'
        subprocess.run(['g++', '-std=c++17', '-Isrc', str(EXP / 'tests/control_test.cpp'),
                        '-o', str(binary)], cwd=ROOT, check=True)
        subprocess.run([str(binary)], check=True)
    subprocess.run([sys.executable, '-m', 'unittest', 'test_reuse_window_gemm', '-v'],
                   cwd=ROOT / 'test/golem/small/muticore_attention', check=True)


def ramulator_commands(text):
    # Field boundaries matter: last_rd/first_rd are timestamps, not rd counts.
    return [dict((k,int(v)) for k,v in re.findall(r'(?:^|\s)(node|channel|rd|wr)=(\d+)',line))
            for line in text.splitlines() if line.startswith('RAMULATOR2_COMMAND_SUMMARY')]

def transport_evidence(path,result):
    with (path / 'stats.csv').open() as stream:
        rows = list(csv.DictReader(stream, skipinitialspace=True))
    def total(stat,prefix=''):
        return sum(int(r.get('Sum.u64') or 0) for r in rows
                   if r['StatisticName']==stat and r['ComponentName'].startswith(prefix))
    received=total('gmem_control_received','hybrid_request')
    expected=2*result['performance']['total_counters']['tasks']+2*result['workers']
    if received!=expected or total('gmem_control_send_rejected','hybrid_request'):
        raise AssertionError(f'Control transport mismatch: {received} != {expected}')
    packets=total('send_packet_count','rtr_')
    reads=total('requests_received_GetS','memory_')
    writes=total('requests_received_Write','memory_')
    if min(packets,reads,writes)<=0:raise AssertionError('Missing actual NoC/HBM traffic')
    text=read_sst_log(path)
    commands=ramulator_commands(text)
    if len(commands)!=32 or {c['node'] for c in commands}!={0,1,2,3}:
        raise AssertionError('Not all four Ramulator2 HBM stacks completed')
    rd=sum(c['rd'] for c in commands);wr=sum(c['wr'] for c in commands)
    if min(rd,wr)<=0:raise AssertionError('No physical HBM commands')
    # SFU bulk streams must split at the actual 4 KiB GM request limit.
    image=(path/'program.bin').read_bytes();header=struct.unpack_from('<4Q',image)
    stream_chunks=0
    for i in range(header[2]):
        task=struct.unpack_from('<40Q',image,32+header[3]+i*320)
        if task[3]==4:stream_chunks+=(task[7]*task[8]*4+4095)//4096
    stream_reads=sum(map(int,re.findall(r'sfu_tensor_tile_stream_read_requests=(\d+)',text)))
    stream_writes=sum(map(int,re.findall(r'sfu_tensor_tile_stream_write_requests=(\d+)',text)))
    if stream_reads!=stream_chunks or stream_writes!=stream_chunks:
        raise AssertionError(f'SFU stream chunk count mismatch: {stream_reads}/{stream_writes}, expected {stream_chunks}')
    commits=re.findall(r'\[KV_COMMIT\] layer=(\d+) head=(\d+) k=(\d+) v=(\d+) valid=(\d+) prefix_unchanged=1',text)
    manifest=json.loads((path/'manifest.json').read_text());cfg=manifest['config']
    for entry in manifest['cache']:
        actual=[tuple(map(int,row[2:])) for row in commits
                if tuple(map(int,row[:2]))==(entry['layer'],entry['head'])]
        wanted=[(entry['k_address'],entry['v_address'],n)
                for n in range(cfg['prompt'],cfg['prompt']+cfg['decode']+1)]
        if actual!=wanted:raise AssertionError('KV address/prefix/append sequence changed')
    return dict(control_messages_received=received,expected_control_messages=expected,
        router_packet_hops=packets,memory_read_requests=reads,memory_write_requests=writes,
        ramulator_read_commands=rd,ramulator_write_commands=wr,ramulator_channels=len(commands),
        sfu_stream_read_chunks=stream_reads,sfu_stream_write_chunks=stream_writes,
        kv_append_and_prefix_checked=True)

def tensors(path):
    manifest=json.loads((path/'manifest.json').read_text());data=(path/'output.bin').read_bytes()
    return {t['name']:np.ndarray((t['rows'],t['cols']),dtype='<f2' if t['elem']==2 else '<f4',
                    buffer=data,offset=t['address'],strides=(t['rs'],t['cs'])).tobytes()
            for t in manifest['checks']}


def check_interface(out):
    run_regressions()
    cases=[dict(managers=1,prompt=17,decode=2),dict(managers=2,prompt=65,decode=2),
           dict(managers=3,prompt=17,decode=2),dict(managers=4,prompt=9,decode=3,layers=2)]
    results=[]
    for case in cases:
        layers=case.get('layers',1)
        name=f"m{case['managers']}_s{case['prompt']}_d{case['decode']}_l{layers}"
        path=out/name
        r=run(**case,out=path,backend='interface')
        manifest=json.loads((path/'manifest.json').read_text())
        cache_lines=re.findall(r'\[KV_COMMIT\] layer=(\d+) head=(\d+) k=(\d+) v=(\d+) valid=(\d+) prefix_unchanged=1',
                               read_sst_log(path))
        for entry in manifest['cache']:
            matched=[tuple(map(int,row[2:])) for row in cache_lines if tuple(map(int,row[:2]))==(entry['layer'],entry['head'])]
            expected=[(entry['k_address'],entry['v_address'],n) for n in range(case['prompt'],case['prompt']+case['decode']+1)]
            if matched!=expected:raise AssertionError(f'Unexpected cache commit sequence: {matched}, expected {expected}')
        summary=dict(case=name,prompt=case['prompt'],decode_steps=case['decode'],layers=layers,
                     kv_prefix_preserved=True,**r)
        results.append(summary)
        print(json.dumps(summary),flush=True)
    run(managers=3,heads=12,kv_heads=3,dim=16,prompt=17,decode=3,capacity=20,
        out=out/'dynamic_12_heads',backend='interface')
    summarize_interface(out, results)


def summarize_interface(out, results):
    # Same tensors, same input and SFU contract on two different topologies.
    if results[0]['tokens']!=results[2]['tokens']:raise AssertionError('topology-dependent tokens')
    paired_paths=[out/results[i]['case'] for i in (0,2)]
    paired = [tensors(path) for path in paired_paths]
    if paired[0] != paired[1]:
        raise AssertionError('topology-dependent tensor output')
    dynamic_path=out/'dynamic_12_heads'
    dynamic=json.loads((dynamic_path/'validation.json').read_text())
    dynamic_meta=json.loads((dynamic_path/'manifest.json').read_text())
    active={phase:sorted({a['worker'] for a in dynamic_meta['attention'] if a['phase']==phase}) for phase in (0,1)}
    if not dynamic['passed'] or any(ids!=list(range(12)) for ids in active.values()):
        raise AssertionError('12-head dynamic Attention did not cover all 12 workers')
    dynamic.update(prefill_attention_workers=active[0],decode_attention_workers=active[1],
                   prompt=17,decode_steps=3,heads=12,dim=16,capacity=20)
    provenance={name:hashlib.sha256((BUILD/name).read_bytes()).hexdigest() for name in ('libgolem.so','libhybrid.so')}
    (out/'acceptance.json').write_text(json.dumps(dict(passed=True,cases=results,
        dynamic_attention=dynamic,paired_4_vs_12_workers=dict(tensors_bitwise_equal=True,tensors=len(paired[0]),performance_comparison=False),
        build_sha256=provenance),indent=2)+'\n')


def check_real(out):
    run_regressions()
    os.environ['HYBRID_NOC_BW']='100GB/s'
    cases=[dict(managers=1,prompt=17,decode=2),dict(managers=2,prompt=65,decode=2),
           dict(managers=3,prompt=17,decode=2),dict(managers=4,prompt=9,decode=3,layers=2),
           dict(managers=3,prompt=17,decode=3,heads=12,kv_heads=3,dim=16,capacity=20)]
    results=[];paths=[];build_hashes=None
    for i,case in enumerate(cases):
        name=f"real_m{case['managers']}_s{case['prompt']}_d{case['decode']}_l{case.get('layers',1)}"
        if i==4:name='real_dynamic_12_heads'
        path=out/name
        result=run(**case,out=path)
        result['transport_evidence']=transport_evidence(path,result)
        provenance=json.loads((path/'provenance.json').read_text())['sha256']
        binary={k:v for k,v in provenance.items() if k.endswith('.so')}
        if build_hashes is not None and binary!=build_hashes:raise AssertionError('Acceptance build changed')
        build_hashes=binary
        results.append(dict(case=name,config=case,**result));paths.append(path)
        p=result['performance']
        print(f"PASS {name}: TTFT={p['ttft_cycles']} TPOT={p['tpot_cycles']} total={p['total_latency_cycles']} cycle",flush=True)
    if tensors(paths[0])!=tensors(paths[2]):raise AssertionError('Worker topology changed numerical results')
    dynamic=json.loads((paths[4]/'manifest.json').read_text())
    active={str(phase):sorted({a['worker'] for a in dynamic['attention'] if a['phase']==phase}) for phase in (0,1)}
    if any(ids!=list(range(12)) for ids in active.values()):raise AssertionError('Dynamic Attention did not use all 12 workers')
    fixture=out/'paired_interface_m1'
    reference=run(**cases[0],backend='interface',out=fixture)
    if tensors(paths[0])!=tensors(fixture):raise AssertionError('Real memory changed functional results')
    os.environ['HYBRID_NOC_BW']='25GB/s'
    slow_path=out/'paired_real_25GBps'
    slow=run(**cases[0],out=slow_path)
    slow['transport_evidence']=transport_evidence(slow_path,slow)
    if tensors(paths[0])!=tensors(slow_path):raise AssertionError('Network bandwidth changed functional results')
    if slow['performance']['total_latency_cycles']<=results[0]['performance']['total_latency_cycles']:
        raise AssertionError('Lower network bandwidth did not affect end-to-end timing')
    slow_hashes=json.loads((slow_path/'provenance.json').read_text())['sha256']
    if {k:v for k,v in slow_hashes.items() if k.endswith('.so')}!=build_hashes:
        raise AssertionError('Paired network experiment build changed')
    report=dict(passed=True,unit='cycle',cases=results,build_sha256=build_hashes,
        dynamic_attention_workers=active,
        paired_topology=dict(tensors_bitwise_equal=True,performance_comparison=False),
        paired_interface=dict(tensors_bitwise_equal=True,performance_comparison=False,validation=reference),
        paired_bandwidth=dict(tensors_bitwise_equal=True,baseline_bw='100GB/s',comparison_bw='25GB/s',
            baseline_total_cycles=results[0]['performance']['total_latency_cycles'],validation=slow),
        limitations=['Deterministic synthetic weights and small shapes, not pretrained model quality or full-scale throughput',
                     'CPU instructions/tokenizer/initial untimed HBM population excluded; prompt embedding, manager NoC control, all functional DMA included',
                     'Gather/swizzle and greedy selection implemented in the runtime; no CPU instruction cost or dedicated selector latency model',
                     'Raw component stats are cumulative; phase/step DMA payload traffic and manager-visible latency are separately traced'])
    (out/'real_acceptance.json').write_text(json.dumps(report,indent=2)+'\n')
    lines=['# 真实 NoC / HBM 端到端验收','',
           '使用独立实验区源码及同一批动态库。所有延迟单位为 **cycle**；worker/manager/GM 为 1 GHz，1000 SST ticks/cycle。','',
           '| Manager / Worker | Prompt | 层数 | Decode 步数 | Prefill / TTFT | Decode 合计 | TPOT（均值） | 总延迟 |',
           '|---|---|---|---|---|---|---|---|']
    for r in results:
        p=r['performance'];c=r['config']
        lines.append(f"| {r['managers']} / {r['workers']} | {c['prompt']} | {c.get('layers',1)} | {c['decode']} | {p['ttft_cycles']} | {p['decode']['latency_cycles']} | {p['tpot_cycles']:g} | {p['total_latency_cycles']} |")
    lines.extend(['','第五行为 12 Q heads / 3 KV heads / head_dim=16 的动态 Attention 验收，其余为 4 / 2 / 64。',
        '所有中间张量、输出 token 与同址 KV Cache 对独立参考逐位一致；四个 HBM stack 均有真实 Ramulator2 读写命令。',
        '4 与 12 worker 的相同输入逐位一致；真实内存与接口模型逐位一致，未据此比较性能。','',
        '## 统计边界','',
        '- 起点：HBM 中的 prompt token ID 被请求接纳；计入实际 embedding 读取和全部 manager→worker 网络下发。',
        '- TTFT：起点到首个 greedy token 的 HBM 写 ACK 且 manager 收到完成消息。',
        '- Decode：首 token 到最后 token；含一次全 worker 模式切换与 ACK，每步单独记录。',
        '- N 个 Decode 步产生 N 个后续 token，加上 Prefill 产生的第一个，共 N+1 个；TPOT = Decode 合计 / N。',
        '- 总延迟 = TTFT + Decode 合计 + 最终排空；不累加并行 worker 的任务耗时。',
        '- `phases.csv` / `performance.json` 单独记录两阶段及各 Decode 步的延迟、HBM 有效负载字节、任务数和 reuse-window；`stats.csv` 为全程组件计数。','',
        '## 同构建网络敏感性检查','',
        f"仅将 NoC 链路/交叉开关带宽从 100GB/s 调整为 25GB/s，首项用例总延迟从 {results[0]['performance']['total_latency_cycles']} 增至 {slow['performance']['total_latency_cycles']} cycle，输出逐位一致。其余硬件及数值规则相同。",'',
        '## 范围','',
        '这是小规模合成模型的架构仿真验收，未运行预训练 LLM 权重。保留实际 TU/TE/FP16 SFU、有限 GM、Merlin、目录控制器和 Ramulator2；CPU 指令、tokenizer、初始权重载入，以及运行时 gather/swizzle 和 greedy 比较指令本身尚无独立执行延迟模型。',
        '初始化在计时前完成，计时包含运行中全部权重读取。未声称真实大模型服务延迟或吞吐已验收。',
        '详细每步数据、链路计数、数值检查及动态库 SHA256 见 `real_acceptance.json`。各用例原始证据与本报告位于同一目录。'])
    (out/'real_acceptance.md').write_text('\n'.join(lines)+'\n')


ARCHITECTURE_CASES = [('real_m1_s17_verified',dict(managers=1,prompt=17,decode=2)),
       ('real_m2_s65_verified',dict(managers=2,prompt=65,decode=2)),
       ('real_m4_l2',dict(managers=4,prompt=9,decode=3,layers=2)),
       ('real_m3_gqa',dict(managers=3,prompt=17,decode=2,heads=12,kv_heads=3,dim=16)),
       ('real_parallel_n',dict(managers=1,prompt=2,decode=2,heads=4,kv_heads=2,dim=16,intermediate=1025,vocab=513,decode_mapping='parallel_n')),
       ('real_parallel_prefetch',dict(managers=1,prompt=2,decode=2,heads=4,kv_heads=2,dim=16,intermediate=1025,vocab=513,decode_mapping='parallel_n_prefetch'))]


def check_architecture(out):
    rows={};build=None
    for name,args in ARCHITECTURE_CASES:
        path=out/name
        if (path/'validation.json').exists():r=json.loads((path/'validation.json').read_text())
        else:r=run(**args,out=path)
        assert r['passed'] and r['architecture_audit']=='PASS'
        r['transport_evidence']=transport_evidence(path,r)
        p=json.loads((path/'provenance.json').read_text())['sha256']
        binary={k:v for k,v in p.items() if k.endswith('.so')}
        if build is None:build=binary
        assert build==binary,'acceptance changed build'
        check_source_hashes(p, path)
        rows[name]=r
        (out/'progress.json').write_text(json.dumps(rows,indent=2)+'\n')
        print(name,'PASS',r['performance']['total_latency_cycles'],'cycles',flush=True)
    assert tensors(out/'real_parallel_n')==tensors(out/'real_parallel_prefetch')
    interface=out/'interface_accepted'
    if not (interface/'validation.json').exists():
        run(**ARCHITECTURE_CASES[0][1],out=interface,backend='interface')
    assert tensors(interface)==tensors(out/'real_m1_s17_verified')
    report=dict(status='PASS',architecture=CONTRACT,cases=rows,build_sha256=build,
                real_interface_tensors_bitwise_equal=True,parallel_mappings_tensors_bitwise_equal=True,
                ticks_per_cycle=1000,latency_boundary='HBM-resident prompt admission to final manager completion, including phase switch and write ACKs')
    (out/'acceptance.json').write_text(json.dumps(report,indent=2)+'\n')


DECODE_CASES = [('real_1',dict(k=128,n=16384,tu_limit=1,backend='real')),
       ('real_64',dict(k=128,n=16384,backend='real')),
       ('interface_64',dict(k=128,n=16384,backend='interface')),
       ('real_tail_multiwave',dict(k=65,n=16385,backend='real')),
       ('interface_tail_multiwave',dict(k=65,n=16385,backend='interface'))]


def check_decode(out):
    results={};build=None
    for name,args in DECODE_CASES:
        path=out/name
        if not (path/'validation.json').exists():run_gemv(out=path,**args)
        result=validate_gemv(path)
        hashes=json.loads((path/'provenance.json').read_text())['sha256']
        binary={f:h for f,h in hashes.items() if Path(f).name in ('libgolem.so','libhybrid.so')}
        if build is None:build=binary
        assert binary==build,'Different golem/hybrid build in paired evidence'
        check_source_hashes(hashes, path)
        results[name]=result
        print(name,'PASS',result['gemv_cycles'],'cycles',flush=True)
    assert all(len(ids)==64 for ids in results['real_64']['tu_ids_per_worker'].values())
    assert (out/'real_1/output.bin').read_bytes()==(out/'real_64/output.bin').read_bytes()==(out/'interface_64/output.bin').read_bytes()
    assert (out/'real_tail_multiwave/output.bin').read_bytes()==(out/'interface_tail_multiwave/output.bin').read_bytes()
    a=results['real_1']['gemv_cycles'];b=results['real_64']['gemv_cycles']
    report=dict(status='PASS',cases=results,paired_build_sha256=build,
                output_bits_equal_across_mapping_and_transport=True,
                latency_reduction_percent=(a-b)*100/a,speedup=a/b,
                note='Single-request GEMV-only result, not full-token latency or time-averaged TU utilization')
    (out/'acceptance.json').write_text(json.dumps(report,indent=2)+'\n')


def check_source_hashes(hashes, run_path):
    for name, expected in hashes.items():
        is_source = name.startswith('src/') or (
            name.startswith('experiment/') and '/build/' not in name and
            not name.endswith('program.bin')
        )
        if is_source:
            path = ROOT / name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise AssertionError(f'Stale evidence in {run_path}: {name}. Use a fresh --out directory.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command')

    interface = commands.add_parser('interface', help='Run interface-model acceptance')
    interface.add_argument('--out', type=Path, default=RESULTS)
    interface.add_argument('--summarize', action='store_true', help='Summarize an existing interface run')

    real = commands.add_parser('real', help='Run NoC/HBM acceptance and bandwidth comparison')
    real.add_argument('--out', type=Path, default=RESULTS)

    architecture = commands.add_parser('architecture', help='Run the current architecture acceptance')
    architecture.add_argument('--out', type=Path, default=RESULTS / 'architecture')

    decode = commands.add_parser('decode', help='Run Decode-only mapping acceptance')
    decode.add_argument('--out', type=Path, default=RESULTS / 'decode')

    utilization = commands.add_parser('tu-utilization', help='Measure TU occupancy from a recorded run')
    utilization.add_argument('path', type=Path)

    arguments = sys.argv[1:]
    if not arguments or arguments == ['--summarize']:
        arguments = ['interface', *arguments]
    args = parser.parse_args(arguments)
    if args.command == 'tu-utilization':
        print(json.dumps(summarize_tu_utilization(args.path), indent=2))
        return

    out = args.out.resolve()
    if args.command == 'interface' and args.summarize:
        summarize_interface(out, json.loads((out / 'acceptance.json').read_text())['cases'])
        return
    checks = {
        'interface': check_interface,
        'real': check_real,
        'architecture': check_architecture,
        'decode': check_decode,
    }
    checks[args.command](out)


if __name__ == '__main__':
    main()
