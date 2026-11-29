import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from metrics import summarize_tu_utilization

class TUUtilizationTests(unittest.TestCase):
    def fixture(self,path):
        (path/'manifest.json').write_text(json.dumps({'config':{'workers':1}}))
        (path/'performance.json').write_text(json.dumps(dict(ticks_per_cycle=1000,request_start_cycle=1,request_end_cycle=150,
            prefill=dict(start_cycle=1,end_cycle=75),decode=dict(start_cycle=75,end_cycle=150,steps=[dict(step=1,start_cycle=75,token_ready_cycle=150)]))))
        tasks=[]
        for rows in (2,1):
            t=[0]*40;t[3]=1;t[7]=rows;t[8]=t[9]=64;tasks.append(t)
        (path/'program.bin').write_bytes(struct.pack('<4Q',0,1,2,0)+b''.join(struct.pack('<40Q',*t) for t in tasks))
        lines=[]
        for a,b,n in ((10,74,2),(80,144,1)):
            lines.append(f'[RESOURCE_INTERVAL] domain=array resource=compute core=0 start_tick={a*1000} done_tick={b*1000} client={n} ok=1')
        (path/'sst.log').write_text('\n'.join(lines))
    def test_busy_cycles_weight_group_count_and_use_full_phase_denominator(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);self.fixture(p);r=summarize_tu_utilization(p)
            self.assertEqual(r['complete_tu_launches'],3)
            pre=r['phases']['prefill'];dec=r['phases']['decode']
            self.assertEqual(pre['tu_busy_cycles'],128)
            self.assertEqual(pre['peak_simultaneously_computing_tus'],2)
            self.assertEqual(pre['any_tu_computing_cycles'],64)
            self.assertAlmostEqual(pre['compute_utilization_percent'],100*128/(74*64))
            self.assertEqual(dec['tu_busy_cycles'],64)
            self.assertEqual(r['phases']['end_to_end']['tu_busy_cycles'],192)
    def test_missing_intervals_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);self.fixture(p)
            (p/'sst.log').write_text((p/'sst.log').read_text().splitlines()[0])
            with self.assertRaises(AssertionError):summarize_tu_utilization(p)

if __name__=='__main__':unittest.main()
