import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from program import Program
class PlanTests(unittest.TestCase):
    def test_prefill_adaptive_2d_splits_n_for_short_m(self):
        args=dict(managers=1,prompt=17,decode=1,heads=8,kv_heads=2,dim=256,
                  intermediate=2048,vocab=2048)
        old=Program(**args,prefill_mapping='row_m').build()
        new=Program(**args,prefill_mapping='adaptive_2d').build()
        default=Program(**args).build()
        self.assertEqual(old.initial,new.initial)
        self.assertEqual(old.golden,new.golden)
        self.assertEqual(old.phase_tokens,new.phase_tokens)
        self.assertEqual(default.tasks,new.tasks)
        gemms=[t for t in new.tasks if t[2]==0 and t[3]==1 and t[16]==0 and t[7]==17 and t[8]==512]
        self.assertEqual(len(gemms)%4,0)
        self.assertTrue(all(len([t for t in gemms if t[0]==wave])==4
                            for wave in {t[0] for t in gemms}))
        self.assertTrue(all({t[1] for t in gemms if t[0]==wave}=={0,1,2,3}
                            for wave in {t[0] for t in gemms}))
        self.assertTrue(all(t[7]==17 and t[8]==512 for t in gemms))
        first_wave=min(t[0] for t in gemms)
        ranges=sorted((t[5],t[5]+t[8]*t[13]) for t in gemms if t[0]==first_wave)
        self.assertTrue(all(ranges[i][1]<=ranges[i+1][0] for i in range(len(ranges)-1)))
        self.assertTrue(all(t[7]<=64 for t in new.tasks if t[2]==0 and t[3]==1))

    def test_parallel_n_tails_and_shared_numerical_contract(self):
        import numpy as np
        args=dict(managers=1,prompt=2,decode=2,heads=4,kv_heads=2,dim=16,intermediate=1025,vocab=513)
        baseline=Program(**args).build();parallel=Program(**args,decode_mapping='parallel_n').build()
        prefetch=Program(**args,decode_mapping='parallel_n_prefetch').build()
        self.assertEqual(baseline.initial,parallel.initial)
        self.assertEqual(baseline.golden,parallel.golden)
        self.assertEqual(baseline.phase_tokens,parallel.phase_tokens)
        self.assertEqual(parallel.initial,prefetch.initial)
        self.assertEqual(parallel.golden,prefetch.golden)
        parallel_decode=[t for t in parallel.tasks if t[31]]
        prefetch_decode=[t for t in prefetch.tasks if t[31]]
        self.assertEqual(len(parallel_decode),len(prefetch_decode))
        self.assertTrue(all(t[31]==1 for t in parallel_decode))
        self.assertTrue(all(t[31]==3 for t in prefetch_decode))
        for t in parallel.tasks:
            if t[31]:
                self.assertEqual((t[2],t[3],t[7],t[16]),(1,1,1,0))
                self.assertLessEqual(t[8],4096)
        self.assertTrue(any(t[31] and t[8]>64 for t in parallel.tasks))
        # Existing 8192-element SFU request capacity is enforced by scheduling.
        p=Program(prompt=65,decode=1,heads=16,kv_heads=4,dim=64,intermediate=4096)
        a=p.allocate(65,4096,'input',np.zeros((65,4096)))
        p.vector(a,a,'large_vector',3)
        self.assertTrue(all(t[7]*t[8]<=8192 for t in p.tasks))
    def test_capacity_and_shapes(self):
        for kw in [dict(managers=0),dict(managers=17),dict(capacity=17),dict(heads=3,kv_heads=2),dict(dim=63),dict(prompt=0)]:
            with self.assertRaises(ValueError):Program(**kw)
    def test_dynamic_topology(self):
        # Compile one graph; numerical inputs unchanged when manager count changes.
        p=Program(managers=3,prompt=2,decode=1,heads=12,kv_heads=3,intermediate=64,vocab=16).build()
        assignments=p.attention_assignment
        self.assertEqual({a['worker'] for a in assignments if a['phase']==1},set(range(12)))
        self.assertTrue(all(a['manager']==a['worker']//4 for a in assignments))
        switches=[t for t in p.tasks if t[3]==7];self.assertEqual(len(switches),1)
        for t in p.tasks:
            self.assertLess(t[1],12)
            if t[3]==1 and t[2]==1:self.assertEqual(t[7],1)
        # Short-M Prefill divides N across workers while preserving each full row group.
        self.assertTrue(any(t[2]==0 and t[3]==1 and t[7]==2 and t[8]==64 and t[16]==0 for t in p.tasks))
        for rec in p.cache_records:
            writes=[t for t in p.tasks if t[3]==3 and rec['k_address']<=t[6]<rec['k_address']+rec['capacity']*rec['dim']*2]
            self.assertTrue(any(t[2]==0 for t in writes));self.assertTrue(any(t[2]==1 for t in writes))
            self.assertTrue(all(t[6]>=rec['k_address']+2*rec['dim']*2 for t in writes if t[2]==1))
if __name__=='__main__':unittest.main()
