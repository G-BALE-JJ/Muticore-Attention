#!/usr/bin/env python3
from pathlib import Path
import argparse
import csv
import json
import os
import re
import subprocess
import time
import numpy as np
from architecture import LTCM_LAYOUT
from build import ROOT, build
from program import Program
from network_build import network_libraries
from metrics import write_metrics

def record_provenance(path,libraries,backend):
    import hashlib
    files=[ROOT/'experiment/real_config.py' if backend=='real' else ROOT/'experiment/sst_config.py',
           ROOT/'experiment/program.py',ROOT/'experiment/metrics.py',path/'program.bin']
    files.extend(sorted((ROOT/'src/sst/elements/golem').rglob('*.h')))
    files.extend(sorted((ROOT/'src/sst/elements/golem').rglob('*.cc')))
    files.extend([ROOT/'experiment/resident_evidence.py',ROOT/'experiment/dataflow_plan.py',ROOT/'experiment/reference_gemm.py',ROOT/'experiment/reference_gemm.cpp',ROOT/'experiment/architecture.py',ROOT/'experiment/weight_layout.py',ROOT/'experiment/attention_pipeline.py',ROOT/'experiment/run.py',ROOT/'experiment/build.py',ROOT/'experiment/elements.cpp',
                  ROOT/'test/attention_cluster_8qk_8pv/sfu_fp16_v5_reference.py'])
    files.extend(ROOT/'experiment'/name for name in (
        'network_build.py', 'prefill_optimized.py', 'prefill_experiment.py', 'scheduling.py', 'replay_pipeline.py'))
    if json.loads((path/'manifest.json').read_text())['config'].get('ltcm_rtl_timing'):
        files.append(ROOT/'experiment/ltcm_geometry.py')
        files.append(ROOT/'experiment/rtl/ltcm_manager/ltcm_manager.sv')
    if (path / 'prefill_guest').exists() and os.environ.get('HYBRID_PREFILL_ROCC') == '1':
        files.extend([path / 'prefill_guest', ROOT / 'experiment/prefill_guest_config.py',
                      ROOT / 'software/native/apps/prefill_guest.cpp'])
    for directory in libraries:
        files.extend(directory.glob('lib*.so'))
    if backend=='real':
        files.extend([ROOT/'deps/ramulator2-2.1/libramulator.so',
                      ROOT/'test/golem/architecture/ramulator/hbm2e_2500.yaml'])
    hashes={str(f.relative_to(ROOT) if f.is_relative_to(ROOT) else f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (path/'provenance.json').write_text(json.dumps(dict(sha256=hashes,sst_core='/local/sstcore',
        library_paths=list(map(str,libraries)),backend=backend),indent=2)+'\n')

def validate(path):
    path=Path(path);manifest=json.loads((path/'manifest.json').read_text())
    actual=(path/'output.bin').read_bytes();expected=(path/'golden.bin').read_bytes()
    if manifest['config'].get('optimized_dataflow') and manifest.get('dataflow',{}).get('resident_outputs'):
        from resident_evidence import overlay
        actual=overlay(path,actual)
    if len(actual)!=len(expected):raise AssertionError('HBM image size differs')
    failures=[];maximum=0.;checked=0;bitwise=0
    for t in manifest['checks']:
        def arr(data):return np.ndarray((t['rows'],t['cols']),dtype='<f2' if t['elem']==2 else '<f4',buffer=data,
                                       offset=t['address'],strides=(t['rs'],t['cs']))
        a=arr(actual);e=arr(expected);checked+=a.size
        # Strict independent numerical contract check: binary16/32 storage bits.
        if a.tobytes()==e.tobytes():bitwise+=1;continue
        delta=np.abs(a.astype(float)-e.astype(float));maximum=max(maximum,float(np.nanmax(delta)))
        different=np.argwhere(a.view('<u2' if t['elem']==2 else '<u4')!=e.view('<u2' if t['elem']==2 else '<u4'))
        first=tuple(different[0]);failures.append(dict(name=t['name'],different=len(different),max_abs=float(np.nanmax(delta)),first=list(map(int,first)),actual=float(a[first]),expected=float(e[first])))
    trace=list(csv.DictReader((path/'trace.csv').open()))
    mode_rows={m:[r for r in trace if r['mode']==m] for m in ('0','1')}
    windows=sum(int(r['reuse_windows']) for r in trace if r['mode']=='0' and r['kind']=='1')
    decode_gemm=[r for r in trace if r['mode']=='1' and r['kind']=='1']
    config=manifest['config']
    if not windows:raise AssertionError('Prefill reuse-window path missing')
    prefill_end=max(int(r['end_cycle']) for r in mode_rows['0'])
    switch=None
    if config['decode']:
        if not decode_gemm:raise AssertionError('Decode GEMV path missing')
        switch=int(mode_rows['1'][0]['start_cycle'])
        if switch<prefill_end:raise AssertionError('Mode switched before Prefill drain')
    elif mode_rows['1']:
        raise AssertionError('Unexpected Decode tasks in a Prefill-only run')
    # Verify final cache, unmodified unused capacity, and Prefill prefix against
    # the oracle after multiple in-place appends. No cache migration exists.
    cache_ok=True
    for rec in manifest['cache']:
        for key in ('k_address','v_address'):
            off=rec[key];n=rec['capacity']*rec['dim']*2
            cache_ok &= actual[off:off+n]==expected[off:off+n]
    first_launch=min(int(r['start_cycle']) for r in trace)
    last_ack=max(int(r['end_cycle']) for r in trace)
    result=dict(passed=not failures and cache_ok,bitwise_tensors=bitwise,total_tensors=len(manifest['checks']),
                checked_values=checked,failures=failures[:20],max_abs=maximum,cache_exact=cache_ok,
                managers=config['managers'],workers=config['workers'],prefill_reuse_windows=windows,
                decode_gemv_tasks=len(decode_gemm),tokens=manifest['tokens'],
                prefill_end_cycle=prefill_end,decode_start_cycle=switch,
                first_launch_cycle=first_launch,last_ack_cycle=last_ack,total_cycles=last_ack-first_launch,
                memory_backend=config['memory_backend'],
                cycle_boundary=('first_task_launch_to_last_ack_including_phase_barrier' if config['decode']
                                else 'first_prefill_task_launch_to_last_prefill_ack'))
    if (path/'events.csv').exists():result['performance']=write_metrics(path)
    (path/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    from audit_architecture import audit
    result['architecture_audit']=audit(path)['status']
    (path/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    if not result['passed']:raise AssertionError(json.dumps(result,indent=2))
    return result

def prepare_hbm(path,size,node_bytes=128<<20):
    if size>4*node_bytes:raise ValueError('Logical image exceeds the four HBM nodes')
    image=(path/'program.bin').read_bytes()[32:32+size]
    files=[(path/f'hbm_init_node{i}.bin').open('wb') for i in range(4)]
    try:
        for offset in range(0,size,4096):
            page=offset//4096;node=page%4
            files[node].seek((page//4)*4096);files[node].write(image[offset:offset+4096])
        for f in files:f.truncate(node_bytes)
    finally:
        for f in files:f.close()

def collect_hbm(path,size,sparse=False):
    files=[(path/f'hbm_out_node{i}.bin').open('rb') for i in range(4)]
    try:
        with (path/'output.bin').open('wb') as out:
            for offset in range(0,size,4096):
                page=offset//4096;f=files[page%4];f.seek((page//4)*4096)
                data=f.read(min(4096,size-offset))
                if len(data)!=min(4096,size-offset):raise AssertionError('short HBM output')
                if sparse and data.count(0)==len(data):
                    out.seek(len(data),1)
                else:
                    out.write(data)
            out.truncate(size)
    finally:
        for f in files:f.close()

def run(managers=1,prompt=17,decode=2,layers=1,heads=4,kv_heads=2,seed=11,out=None,backend="real",sim_timeout=600,max_cycles=100000000,**kwargs):
    suffix='_parallel_n' if kwargs.get('decode_mapping') in ('parallel_n','parallel_n_prefetch') else ''
    path=Path(out or ROOT/f'experiment/results/{backend}_m{managers}_s{prompt}_d{decode}_l{layers}{suffix}').resolve()
    program=Program(managers=managers,prompt=prompt,decode=decode,layers=layers,heads=heads,kv_heads=kv_heads,seed=seed,**kwargs).build()
    return run_prepared(program,path,backend,sim_timeout=sim_timeout,max_cycles=max_cycles)

def run_prepared(program,path,backend='real',validator=validate,sim_timeout=600,max_cycles=100000000):
    wall_start=time.perf_counter()
    path=Path(path).resolve()
    program.config['ltcm']=LTCM_LAYOUT
    program.config['memory_backend']='merlin_ramulator2' if backend=='real' else 'bounded_interface_not_noc_or_ramulator'
    program.config['max_cycles']=max_cycles
    program.config['host_fp16_simd']=os.environ.get('HYBRID_HOST_FP16_SIMD','0')=='1'
    if program.config.get('optimized_dataflow'):
        program.config['projection_prefetch']=dict(input=True,early_input=True,weight_window_bridge=True)
    prefill_rocc = os.environ.get('HYBRID_PREFILL_ROCC') == '1'
    if prefill_rocc and (backend != 'real' or not program.config.get('prompt')):
        raise ValueError('HYBRID_PREFILL_ROCC requires a real-backend Prefill request')
    if prefill_rocc:
        program.config['prefill_rocc'] = True
    else:
        program.config.pop('prefill_rocc', None)
    if program.config.get('ltcm_segments') and (backend != 'real' or not program.config.get('optimized_dataflow')):
        raise ValueError('Dynamic LTCM requires the optimized Hybrid DAG and real backend')
    image=program.save(path);library=build()
    libraries=[library]+(network_libraries() if backend=='real' else [])
    if prefill_rocc:
        vanadis = Path(os.environ['HYBRID_VANADIS_LIB_DIRECTORY']).resolve()
        if any(not (vanadis / name).is_file() for name in ('libvanadis.so', 'libmmu.so')):
            raise ValueError('HYBRID_VANADIS_LIB_DIRECTORY must contain libvanadis.so and libmmu.so')
        libraries.append(vanadis)
        compiler = os.environ.get('HYBRID_RISCV_CXX',
            '/local/scratch/src/riscv64-linux-musl-cross/bin/riscv64-linux-musl-g++')
        subprocess.run([compiler, '-std=c++17', '-O2', '-static', '-no-pie',
            '-I' + str(ROOT / 'src'), str(ROOT / 'software/native/apps/prefill_guest.cpp'),
            '-o', str(path / 'prefill_guest')], check=True)
    record_provenance(path,libraries,backend)
    if backend=='real':prepare_hbm(path,len(program.initial),program.config.get('hbm_node_mib',128)<<20)
    configuration='real_config.py' if backend=='real' else 'sst_config.py' 
    env=dict(os.environ,HYBRID_MANAGERS=str(program.config['managers']),HYBRID_PROGRAM=str(image),HYBRID_OUTPUT=str(path/'output.bin'),HYBRID_TRACE=str(path/'trace.csv'),HYBRID_EVENTS=str(path/'events.csv'))
    if os.environ.get('GOLEM_LTCM_PROFILE') == 'shadow':
        env['GOLEM_LTCM_BLOCK_TRACE']=str(path/'ltcm_blocks.bin')
    if program.config.get('retain_prefill_input'):
        env['GOLEM_REUSE_WINDOW_RETAIN_A']='1'
    if program.config.get('optimized_dataflow'):
        env.update(GOLEM_REUSE_WINDOW_A_PREFETCH='1',GOLEM_REUSE_WINDOW_EARLY_A='1',GOLEM_REUSE_WINDOW_B_WINDOW_BRIDGE='1')
    env['GOLEM_SST_ENABLE_ALL_STATS']='1'
    compact_artifacts=program.config.get('compact_artifacts',False)
    if compact_artifacts:
        env['GOLEM_RESOURCE_TRACE_COMPUTE_ONLY']='1'
    env['LD_LIBRARY_PATH']=str(ROOT/'deps/ramulator2-2.1')+':'+':'.join(map(str,libraries))+(':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    with (path/'sst.log').open('w') as log:
        sim_start=time.perf_counter()
        subprocess.run(['/local/sstcore/bin/sst','--no-env-config','--lib-path='+':'.join(map(str,libraries)),str(ROOT/'experiment'/configuration)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=sim_timeout)
        sim_end=time.perf_counter()
    if backend=='real':
        collect_hbm(path,len(program.initial),sparse=compact_artifacts)
    validation_start=time.perf_counter()
    if prefill_rocc:
        with (path / 'sst.log').open() as log:
            timings = [line for line in log if line.startswith('[PREFILL_ROCC]')]
        ticks = {}
        for name in ('submit_tick', 'wait_reply_tick'):
            matches = re.findall(rf'{name}=(\d+)', ''.join(timings))
            if len(matches) != 1:
                raise RuntimeError(f'Expected one guest Prefill {name} in sst.log')
            ticks[name] = int(matches[0])
        if ticks['wait_reply_tick'] <= ticks['submit_tick']:
            raise RuntimeError('Guest Prefill completed out of order')
        (path / 'prefill_rocc_timing.json').write_text(json.dumps(
            dict(**ticks, ticks_per_cycle=1000,
                 submit_to_wait_cycles=(ticks['wait_reply_tick'] - ticks['submit_tick']) / 1000),
            indent=2) + '\n')
    result=validator(path)
    if isinstance(result, dict) and result.get('passed') is True and program.config.get('ltcm_policy'):
        from metrics import summarize_tu_utilization
        summarize_tu_utilization(path)
    end=time.perf_counter()
    (path/'host_timing.json').write_text(json.dumps(dict(unit='host_wall_seconds',
        preparation=sim_start-wall_start,simulation=sim_end-sim_start,
        output_collection=validation_start-sim_end,validation=end-validation_start,total=end-wall_start,
        boundary='run_prepared: serialization/build checks/HBM preparation through validation; excludes oracle generation',
        accelerator_latency_unit='cycles'),indent=2)+'\n')
    if backend == 'real' and isinstance(result, dict) and result.get('passed') is True:
        for node in range(4):
            (path / f'hbm_init_node{node}.bin').unlink(missing_ok=True)
            (path / f'hbm_out_node{node}.bin').unlink(missing_ok=True)
    return result
if __name__=='__main__':
    # The standard model now uses the selected policy at every prompt length.
    # Keep the configurable low-level runner explicitly available for diagnostics.
    import sys
    if '--legacy' not in sys.argv:
        from prefill_optimized import main
        main()
        sys.exit(0)
    sys.argv.remove('--legacy')
    p=argparse.ArgumentParser();p.add_argument('--managers',type=int,default=1);p.add_argument('--prompt',type=int,default=17);p.add_argument('--decode',type=int,default=2);p.add_argument('--layers',type=int,default=1)
    p.add_argument('--heads',type=int,default=4);p.add_argument('--kv-heads',type=int,default=2);p.add_argument('--seed',type=int,default=11);p.add_argument('--out')
    p.add_argument('--backend',choices=['real','interface'],default='real')
    p.add_argument('--decode-mapping',choices=['serial_n','parallel_n','parallel_n_prefetch'],default='serial_n')
    p.add_argument('--decode-tu-limit',type=int,default=64,help='Software TU budget per worker, 1..64; used by parallel mappings')
    p.add_argument('--prefill-mapping',choices=['row_m','adaptive_2d'],default='adaptive_2d')
    p.add_argument('--optimized-dataflow',action='store_true')
    p.add_argument('--gemv-coalesce',action='store_true',help='Coalesce up to four N tiles for wide projections with full K tiles')
    p.add_argument('--gemv-pipeline',action='store_true',help='Stream ready N tiles using existing four weight slots')
    p.add_argument('--packed-weights',action='store_true',help='Pack full static projection tiles in place for contiguous HBM DMA')
    p.add_argument('--retain-prefill-input',action='store_true',help='Reuse the existing complete A scratch window across N tiles')
    p.add_argument('--prefill-n-split',action='store_true',help='Split projection N stripes onto otherwise unused workers')
    p.add_argument('--exact-dependencies',action='store_true',help='Avoid false dependencies between disjoint matrix column slices')
    p.add_argument('--prefill-single-row-n',action='store_true',help='Use N-parallel TU mapping for wide single-row Prefill projections')
    p.add_argument('--hbm-node-mib',type=int,default=128);p.add_argument('--sim-timeout',type=int,default=600);p.add_argument('--max-cycles',type=int,default=100000000)
    p.add_argument('--dim',type=int,default=64);p.add_argument('--intermediate',type=int,default=256);p.add_argument('--vocab',type=int,default=128);p.add_argument('--capacity',type=int)
    print(json.dumps(run(**vars(p.parse_args())),indent=2))
