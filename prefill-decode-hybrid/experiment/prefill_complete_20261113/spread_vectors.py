"""Distribute independent Prefill Norm/RoPE tiles over existing workers.

Only changes worker ownership, before dependency/residency planning. Every
cross-worker operand still uses the production HBM/NoC path; no peer pointer.
"""
from collections import defaultdict

def transform(replay):
 assert replay.workers==16
 next_worker=defaultdict(int);moved=0
 for t in replay.tasks:
  # Preserve fused AddNorm and Attention/KV affinity, and FFN producer ownership.
  if t[2]!=0 or t[3]!=2 or t[16] not in (1,2):continue
  # Keep round robin across consecutive eight-worker waves, not within
  # each wave, so both existing eight-worker halves receive work.
  key=(t[16],t[8],t[9]);w=next_worker[key]%replay.workers;next_worker[key]+=1
  moved+=int(w!=t[1]);t[1]=w
 replay.config['prefill_vector_spread']=True
 replay.config['prefill_vector_moved_tasks']=moved
