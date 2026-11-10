import os
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reference_gemm import fp16_gemm as compiled
from program import fp16_gemm as numpy_reference,Program

class LargeModelTests(unittest.TestCase):
    def test_independent_simd_oracle_matches_ordered_numpy(self):
        rng=np.random.default_rng(19)
        for m,k,n in [(1,65,513),(17,128,256),(64,129,129),(2,64,8)]:
            a=rng.normal(0,.1,(m,k));b=rng.normal(0,.1,(k,n))
            self.assertTrue(np.array_equal(compiled(a,b).astype('f2').view('u2'),numpy_reference(a,b).astype('f2').view('u2')))
        # Include gradual-underflow products, rounding ties, signed zero and
        # cancellation; check storage bits, rather than numeric allclose.
        a=np.array([[2**-12,2**-12,-2**-12,0.,-0.,1.,-1.]])
        b=np.array([[2**-13]*9,[2**-13]*9,[2**-13]*9,[1.]*9,[1.]*9,[2**-11]*9,[2**-11]*9])
        self.assertTrue(np.array_equal(compiled(a,b).astype('f2').view('u2'),numpy_reference(a,b).astype('f2').view('u2')))

    def test_token_width_and_capacity_contract(self):
        p=Program(vocab=128256,hbm_node_mib=2048)
        self.assertEqual(p.config['token_id_bytes'],4)
        self.assertEqual(p.config['hbm_node_mib'],2048)
        self.assertEqual(Program(vocab=65536).config['token_id_bytes'],2)
        for args in [dict(vocab=1048577),dict(hbm_node_mib=129)]:
            with self.assertRaises(ValueError):Program(**args)

if __name__=='__main__':unittest.main()
