import os,sys,struct,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from program import Program
from replay_pipeline import Replay

class ConcurrentAttentionTests(unittest.TestCase):
    def test_softmax_lookahead_keeps_at_most_two_tiles_ahead_of_pv(self):
        from attention_pipeline import lookahead_qk
        p=Program(prompt=193,decode=1,layers=1,heads=4,kv_heads=2,
                  dim=8,intermediate=32,vocab=64,optimized_dataflow=True).build()
        with patch.dict(os.environ,{'HYBRID_ATTENTION_SOFTMAX_LOOKAHEAD':'1'}):
            lookahead_qk(p)
        pending={};peaks={}
        for t in p.tasks:
            if t[2]!=0:continue
            if t[3]==1 and t[16]==1:
                key=(t[1],t[4]);pending[key]=pending.get(key,0)+1
                peaks[key]=max(peaks.get(key,0),pending[key])
            elif t[3]==1 and t[16]==2:
                soft=next(s for s in p.tasks if s[3]==4 and s[6]==t[4])
                qk=next(q for q in p.tasks if q[3]==1 and q[16]==1 and q[6]==soft[4])
                key=(qk[1],qk[4]);pending[key]-=1
                self.assertGreaterEqual(pending[key],0)
        self.assertTrue(all(n==0 for n in pending.values()))
        self.assertEqual(max(peaks.values()),2)

    def test_direct_score_requires_a_single_reader(self):
        from attention_pipeline import direct_scores
        p=Program(prompt=17,decode=1,layers=1,heads=4,kv_heads=2,
                  dim=8,intermediate=32,vocab=64,optimized_dataflow=True).build()
        first=next(t for t in p.tasks if t[2]==0 and t[3]==4)
        self.assertGreater(direct_scores(p),0)
        self.assertEqual(first[38],1)
        # A second reader of the score forbids destructive handoff.
        first[38]=0;p.tasks.append(first.copy())
        direct_scores(p)
        self.assertEqual(first[38],0)

    def test_kv_pool_affinity_and_capacity_remain_bounded(self):
        from attention_pipeline import kv_affinity
        from dataflow_plan import REGIONS
        from bisect import bisect_right
        import re,json
        p=Program(prompt=65,decode=1,layers=1,heads=4,kv_heads=2,
                  dim=8,intermediate=32,vocab=64,optimized_dataflow=True).build()
        self.assertGreater(kv_affinity(p),0)
        checks=sorted(p.checks,key=lambda item:item[1].address);bases=[t.address for _,t in checks]
        for t in p.tasks:
            if t[2]!=0 or t[3] not in (1,2,4):continue
            name=checks[bisect_right(bases,t[6])-1][0]
            match=re.fullmatch(r'prefill\.l(\d+)\.head(\d+)\.q(\d+)\..+',name)
            if match:self.assertEqual(t[1]//2,int(match[2])//2)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{'HYBRID_ATTENTION_KV_CACHE':'1'}):
            p.save(Path(tmp));m=json.load(open(Path(tmp)/'manifest.json'))
            regions=m['dataflow']['reserved_ltcm_regions'];cache=m['dataflow']['attention_kv_cache_region']
            self.assertEqual(cache,[0x160000,0x180000])
            self.assertTrue(all(b<=cache[0] or a>=cache[1] for a,b in regions))
            self.assertEqual(sum(b-a for a,b in regions)+cache[1]-cache[0],sum(b-a for a,b in REGIONS))

    def test_lookahead_preserves_oracle_and_storage_reuse_dependencies(self):
        p=Program(prompt=65,decode=2,layers=2,heads=4,kv_heads=2,
                  dim=64,intermediate=256,vocab=128,optimized_dataflow=True).build()
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'source';out=Path(tmp)/'out';p.save(source)
            with patch.dict(os.environ,{'HYBRID_ATTENTION_RESIDENCY':'1','HYBRID_ATTENTION_CONCURRENT':'1','HYBRID_ATTENTION_DEEP':'1'}):
                replay=Replay(source,exact_dependencies=True);replay.save(out)
            self.assertEqual((source/'golden.bin').read_bytes(),(out/'golden.bin').read_bytes())
            a=(source/'program.bin').read_bytes();b=(out/'program.bin').read_bytes()
            self.assertEqual(a[32:32+len(p.initial)],b[32:32+len(p.initial)])
            data=(out/'schedule.bin').read_bytes();offset=8;deps=[]
            for i in range(len(replay.tasks)):
                n=struct.unpack_from('<Q',data,offset)[0];offset+=8
                d=struct.unpack_from('<'+'Q'*n,data,offset);offset+=8*n
                self.assertTrue(all(j<i for j in d));deps.append(set(d))
            data=(out/'residency.bin').read_bytes();n=struct.unpack_from('<Q',data)[0]
            slots=[struct.unpack_from('<9Q',data,8+72*i) for i in range(n)]
            pairs={}
            for slot in slots:
                if replay.tasks[slot[0]][3]==4:pairs.setdefault(slot[0],[]).append(slot)
            self.assertTrue(any(len(ss)==2 and ss[0][2]!=ss[1][2] for ss in pairs.values()))
            for old in slots:
                from dataflow_plan import memory_views,extent
                a,b=extent(old[3:])
                for reader,t in enumerate(replay.tasks):
                    if reader<=old[0] or reader>old[2]:continue
                    reads,_=memory_views(t)
                    if any(extent(v)[0]<b and a<extent(v)[1] for v in reads):
                        if reader!=old[2]:self.assertIn(reader,deps[old[2]])
                for new in slots:
                    if old[0]>=new[0] or replay.tasks[old[0]][1]!=replay.tasks[new[0]][1]:continue
                    if old[1]<new[1]+new[4]*new[5]*new[8] and new[1]<old[1]+old[4]*old[5]*old[8]:
                        self.assertIn(old[2],deps[new[0]])
            # At least one QK is now immediately after a Softmax on the same
            # worker, without that Softmax being a dependency of the QK.
            independent=False
            for i,t in enumerate(replay.tasks):
                if i and t[3]==1 and t[16]==1:
                    prev=replay.tasks[i-1]
                    if prev[3]==4 and prev[1]==t[1] and i-1 not in deps[i]:independent=True
            self.assertTrue(independent)

if __name__=='__main__':unittest.main()
