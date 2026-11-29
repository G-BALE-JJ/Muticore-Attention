"""Audit actual worker ownership and exact FP32 score conversion coverage."""
import json
import re
import struct
from collections import defaultdict
from pathlib import Path
from architecture import CONTRACT
from sst_log import open_sst_log

def fields(line):
    return dict(re.findall(r'(\w+)=([^\s]+)',line))

def audit(path):
    path=Path(path);manifest=json.loads((path/'manifest.json').read_text())
    workers=manifest['config']['workers']
    with open_sst_log(path) as log:
        text=log.read()
    if '[SFU_INPUT_CONVERTER]' in text:raise AssertionError('SFU still owns conversion hardware')
    converters={};nonlinear={};resources={};roms=defaultdict(set);rom_reads=defaultdict(int)
    for line in text.splitlines():
        if '[TE_INPUT_CONVERTER]' in line:
            f=fields(line);core=int(f['core'])
            if core in converters:raise AssertionError('duplicate TE converter')
            converters[core]=f
        elif '[SFU_NONLINEAR]' in line:
            f=fields(line);nonlinear[int(f['core'])]=f
        elif '[HYBRID_WORKER_ARCH]' in line:
            f=fields(line);resources[int(f['core'])]=f
        elif '[SFU_ROM_BANK]' in line:
            f=fields(line);core=int(f['core']);key=(f['function'],int(f['bank']))
            if key in roms[core] or f['read_ports']!='1':raise AssertionError('ROM duplicate or multi-port')
            roms[core].add(key);rom_reads[f['function']]+=int(f['reads'])
    if set(converters)!=set(range(workers)) or set(resources)!=set(converters) or set(nonlinear)!=set(converters):
        raise AssertionError('worker architecture/converter declarations incomplete')
    image=(path/'program.bin').read_bytes();header=struct.unpack_from('<4Q',image)
    expected=defaultdict(int)
    for i in range(header[2]):
        t=struct.unpack_from('<40Q',image,32+header[3]+i*320)
        if t[3]==4:expected[t[1]]+=t[7]*t[8]
    for core,f in converters.items():
        for k,v in dict(enabled='1',units='1',lanes='32',latency_cycles='2',ii_cycles='1',depth='2',
                        pending='0',pending_beats='0',owner='tile_engine',rounding='rne',subnormals='gradual',payload_fifo_bytes='0').items():
            if f[k]!=v:raise AssertionError((core,k,f[k],v))
        if int(f['elements'])!=expected[core] or int(f['max_inflight'])>2:
            raise AssertionError('score conversion count/capacity mismatch')
        for k,v in dict(tu='64',special_banks='4',alu_lanes='32',te_converters='1',sfu_converters='0').items():
            if resources[core][k]!=v:raise AssertionError((core,k))
        for k,v in dict(implementation='fp16-rom-v5-packed-single-port',banks='4',logical_rom_bytes='22528',
                        replicated_rom_bytes='90112',exp_ports='1',reciprocal_ports='1',root_ports='1',silu_ports='1',rsqrt='sqrt_then_rcp').items():
            if nonlinear[core][k]!=v:raise AssertionError((core,k))
        wanted={(function,bank) for function in ('exp','reciprocal','silu_direct_rom','norm_sqrt') for bank in range(4)}
        if roms[core]!=wanted:raise AssertionError('missing single-port ROM bank')
    result=dict(status='PASS',contract=CONTRACT,workers=workers,
                converted_score_elements=sum(int(f['elements']) for f in converters.values()),
                expected_score_elements=sum(expected.values()),max_inflight=max(int(f['max_inflight']) for f in converters.values()),
                rom_reads=dict(rom_reads),per_worker=converters)
    (path/'architecture_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
