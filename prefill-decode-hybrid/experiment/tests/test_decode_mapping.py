import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from decode_mapping import partition_n
from decode_gemv import make_program

class DecodeMappingTests(unittest.TestCase):
    def test_all_64_tus_each_worker(self):
        jobs=partition_n(16384,4)
        self.assertEqual(jobs,[(w,w*4096,4096) for w in range(4)])

    def test_tails_and_multiwave_cover_once(self):
        for n in (1,63,64,65,513,16384,16385,33001):
            for workers in (4,12):
                for limit in (1,5,64):
                    jobs=partition_n(n,workers,tu_limit=limit)
                    self.assertEqual(sum(c for _,_,c in jobs),n)
                    self.assertEqual(jobs[0][1],0)
                    for a,b in zip(jobs,jobs[1:]):self.assertEqual(a[1]+a[2],b[1])
                    for w,start,c in jobs:
                        self.assertLess(w,workers);self.assertEqual(start%64,0)
                        self.assertLessEqual(c,64*limit)

    def test_same_numerics_no_prefill_no_injected_output(self):
        args=dict(k=65,n=513)
        base=make_program(**args,mapping='serial_n')
        for mode in ('parallel_n','parallel_n_prefetch'):
            parallel=make_program(**args,mapping=mode)
            self.assertEqual(base.initial,parallel.initial)
            self.assertEqual(base.golden,parallel.golden)
            self.assertTrue(all(t[2]==1 for t in parallel.tasks))
            output=parallel.names['y']
            self.assertFalse(any(parallel.initial[output.address:output.address+output.cols*2]))

    def test_invalid_tu_limits(self):
        for limit in (0,65):
            with self.assertRaises(ValueError):partition_n(64,4,tu_limit=limit)

if __name__=='__main__':unittest.main()
