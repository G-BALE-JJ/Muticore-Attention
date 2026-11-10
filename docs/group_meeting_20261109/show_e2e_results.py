#!/usr/bin/env python3
"""Print the latest accepted end-to-end result as an ANSI-colored table."""
from pathlib import Path
import json
import re
import unicodedata

root = Path(__file__).resolve().parents[2]
a = json.loads((root / 'prefill-decode-hybrid/experiment/optimized_dataflow_20261109/acceptance.json').read_text())
assert a['status'] == 'PASS'
p = a['validation']['performance']
f = p['ttft_cycles']
d = p['decode']['latency_cycles']
total = p['total_latency_cycles']
RESET='\033[0m'; GOLD='\033[1;33m'; GREEN='\033[1;32m'; CYAN='\033[1;36m'; PINK='\033[1;35m'; DIM='\033[90m'; WHITE='\033[97m'
widths=[12,12,20,20,16,16]
def visible_width(s):
    plain=re.sub(r'\x1b\[[0-9;]*m','',s)
    return sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in plain)
def cell(s,w,c,right=True):
    pad=' '*max(0,w-visible_width(s))
    return c+(pad+s if right else s+pad)+RESET
def row(vals,colors):
    return '  '.join(cell(str(v),w,c) for v,w,c in zip(vals,widths,colors))
print()
print(f'{CYAN}  LLM Prefill–Decode 端到端测试{RESET}   {GREEN}PASS{RESET}')
print(f'{DIM}  S1024 / H2048 / L2 / 16 workers / 1024 TU{RESET}')
print()
print(row(['输入token','输出token','Prefill','累计Decode','Prefill占比','Decode占比'],[GOLD]*6))
print('  '.join(DIM+'━'*w+RESET for w in widths))
print(row([a['config']['prompt'],p['generated_tokens'],f'{f:,}',f'{d:,}',f'{f/total:.2%}',f'{d/total:.2%}'],[WHITE,WHITE,CYAN,CYAN,GOLD,PINK]))
print('  '.join(DIM+'─'*w+RESET for w in widths))
print()
metrics = [
    ('首 token 延迟 TTFT', f'{f:,}', CYAN),
    ('Decode 平均每 token 延迟 TPOT', f'{p["tpot_cycles"]:,.1f}', PINK),
]
for step in p['decode']['steps']:
    metrics.append((f'Decode 第 {step["step"]} 步 token 延迟',
                    f'{step["latency_cycles"]:,}', CYAN))
metrics.append(('端到端总延迟', f'{total:,}', GREEN))
for label, value, shade in metrics:
    print('  ' + cell(label, 34, GOLD, right=False) +
          '  ' + cell(value, 16, shade) + f' {DIM}cycle{RESET}')
print()
print(f'  {GREEN}✓ {a["validation"]["bitwise_tensors"]:,}/{a["validation"]["total_tensors"]:,} 张量逐位一致  ·  KV cache / 架构 / 传输审计通过{RESET}')
print()
print(f'{DIM}  延迟单位：cycle；TPOT 为每个 Decode token 的平均生成间隔。{RESET}')
print(f'{DIM}  输出 3 token = Prefill 首 token + 2 步 Decode；首步含 56 cycle 模式切换。{RESET}')
print(f'{DIM}  计时包含写回 ACK；不含初始化、tokenizer 与宿主耗时。{RESET}')
print()
