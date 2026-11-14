import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from program import Program
from dataflow_plan import REGIONS,memory_views,rectangles_overlap

class DataflowTests(unittest.TestCase):
    def test_softmax_outputs_reside_in_distinct_live_slots(self):
        import os
        from unittest.mock import patch
        p=Program(prompt=65,decode=1,layers=1,heads=4,kv_heads=2,
                  dim=8,intermediate=32,vocab=64,optimized_dataflow=True).build()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'HYBRID_ATTENTION_RESIDENCY':'1'}):
            path=Path(tmp);p.save(path)
            data=(path/'residency.bin').read_bytes()
            n=struct.unpack_from('<Q',data)[0];slots={}
            for j in range(n):
                rec=struct.unpack_from('<9Q',data,8+72*j)
                slots.setdefault(rec[0],[]).append(rec)
            multi=[records for task,records in slots.items() if p.tasks[task][3]==4]
            self.assertTrue(multi)
            for records in multi:
                self.assertEqual(len(records),2)
                a,b=records
                self.assertNotEqual(a[3],b[3])
                self.assertFalse(a[1]<b[1]+b[4]*b[5]*b[8] and b[1]<a[1]+a[4]*a[5]*a[8])

    def test_disjoint_columns_do_not_create_false_dependencies(self):
        from dataflow_plan import plan
        import numpy as np
        p=Program();a=p.allocate(2,4,'a',np.ones((2,4)));out=p.allocate(2,4,'out')
        jobs=[]
        for worker,col in enumerate((0,2)):
            x=a.view(0,col,2,2);y=out.view(0,col,2,2)
            jobs.append((worker,(),p.fields(x,None,y)))
        p.batch(3,jobs,lambda:None)
        with tempfile.TemporaryDirectory() as tmp:
            def deps():
                path=Path(tmp);plan(p,path);data=(path/'schedule.bin').read_bytes();pos=8;result=[]
                for _ in p.tasks:
                    n=struct.unpack_from('<Q',data,pos)[0];pos+=8
                    result.append(struct.unpack_from('<'+'Q'*n,data,pos));pos+=8*n
                return result
            self.assertIn(0,deps()[1])
            p.config['exact_dependencies']=True
            self.assertNotIn(0,deps()[1])
            # An actual intersecting write must retain the dependency.
            p.tasks[1][6]=out.address+2
            self.assertIn(0,deps()[1])

    def test_transpose_and_partial_row_overlap(self):
        from program import Tensor
        s=Tensor(4096,4,8,16)
        a=(4096,4,4,16,2,2)
        b=(4104,4,4,16,2,2)
        self.assertFalse(rectangles_overlap(a,b,s))
        self.assertFalse(rectangles_overlap((4096,4,4,2,16,2),b,s))
        self.assertTrue(rectangles_overlap(a,(4098,1,4,16,2,2),s))

    def test_rectangle_proof_never_misses_byte_aliases(self):
        from program import Tensor
        import random
        rng=random.Random(17);storage=Tensor(4096,8,16,32)
        def sample():
            row=rng.randrange(8);col=rng.randrange(16)
            rows=rng.randint(1,8-row);cols=rng.randint(1,16-col)
            view=(4096+row*32+col*2,rows,cols,32,2,2)
            if rng.randrange(2):
                a,r,c,rs,cs,e=view;view=(a,c,r,cs,rs,e)
            return view
        def addresses(v):
            a,r,c,rs,cs,e=v
            return {a+i*rs+j*cs+b for i in range(r) for j in range(c) for b in range(e)}
        for _ in range(1000):
            a,b=sample(),sample()
            self.assertEqual(rectangles_overlap(a,b,storage),bool(addresses(a)&addresses(b)),(a,b))
    def test_parallel_attention_and_fusion_preserve_oracle(self):
        args=dict(prompt=65,decode=1,layers=2,heads=4,kv_heads=2,dim=8,intermediate=32,vocab=64)
        base=Program(**args).build();opt=Program(**args,optimized_dataflow=True).build()
        self.assertEqual(base.initial,opt.initial);self.assertEqual(base.golden,opt.golden)
        self.assertEqual(base.phase_tokens,opt.phase_tokens)
        self.assertGreater(opt.config['fused_add_norm_tasks'],0)
        self.assertTrue(any(t[3]==9 for t in opt.tasks))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);opt.save(path)
            manifest=json.loads((path/'manifest.json').read_text())
            self.assertGreater(manifest['dataflow']['resident_outputs'],0)
            data=(path/'residency.bin').read_bytes();n=struct.unpack_from('<Q',data)[0]
            slots=[]
            for i in range(n):
                task,local,last,a,r,c,rs,cs,e=struct.unpack_from('<9Q',data,8+72*i)
                self.assertTrue(any(lo<=local and local+r*c*e<=hi for lo,hi in REGIONS))
                self.assertGreater(last,task)
                slots.append((opt.tasks[task][1],task,last,local,local+r*c*e))
            for i,(w,first,last,a,b) in enumerate(slots):
                for ww,ff,ll,aa,bb in slots[i+1:]:
                    if w==ww and first<=ll and ff<=last:self.assertFalse(a<bb and aa<b)
            data=(path/'schedule.bin').read_bytes();pos=8
            for task in range(len(opt.tasks)):
                count=struct.unpack_from('<Q',data,pos)[0];pos+=8
                deps=struct.unpack_from('<'+'Q'*count,data,pos);pos+=8*count
                self.assertTrue(all(d<task for d in deps))

if __name__=='__main__':unittest.main()
