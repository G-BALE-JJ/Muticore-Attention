"""Static tile packing must be a reversible in-place permutation."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weight_layout import pack_nk, unpack_nk
from program import Program

class WeightLayoutTests(unittest.TestCase):
    def test_multiple_k_and_n_tiles_preserve_every_bit(self):
        # Include arbitrary binary16 payloads, not just finite random weights.
        x=np.arange(128*192,dtype=np.uint16).reshape(128,192)
        packed=pack_nk(x)
        self.assertEqual(packed.nbytes,x.nbytes)
        np.testing.assert_array_equal(unpack_nk(packed,128,192),x)
        for nt in range(2):
            for kt in range(3):
                tile=packed.reshape(-1)[nt*64*192+kt*4096:nt*64*192+(kt+1)*4096].reshape(64,64)
                np.testing.assert_array_equal(tile,x[nt*64:(nt+1)*64,kt*64:(kt+1)*64])

    def test_graph_outputs_and_hbm_capacity_unchanged(self):
        args=dict(prompt=65,decode=1,heads=4,kv_heads=2,dim=16,intermediate=128,vocab=192,
                  optimized_dataflow=True,decode_mapping='parallel_n_prefetch',gemv_pipeline=True)
        base=Program(**args).build()
        packed=Program(**args,packed_weights=True).build()
        self.assertEqual(len(base.initial),len(packed.initial))
        self.assertEqual(base.phase_tokens,packed.phase_tokens)
        for name,t in base.names.items():
            if name in packed.config['packed_weight_tensors']:
                original=base.array(t).view('<u2')
                actual=packed.array(packed.names[name]).view('<u2')
                np.testing.assert_array_equal(unpack_nk(actual,t.rows,t.cols),original)
            else:
                self.assertEqual(base.array(t).tobytes(),packed.array(packed.names[name]).tobytes(),name)
        self.assertTrue(any(t[38] for t in packed.tasks if t[2]==0))
        self.assertTrue(any(t[38] for t in packed.tasks if t[2]==1))
        self.assertTrue(all(not t[38] for t in packed.tasks if t[3]!=1 or t[16]!=0))

    def test_tail_shapes_keep_existing_layout(self):
        p=Program(prompt=3,decode=1,heads=4,kv_heads=2,dim=16,intermediate=129,vocab=193,
                  packed_weights=True).build()
        self.assertNotIn('lm_head',p.config['packed_weight_tensors'])
        self.assertNotIn('l0.down',p.config['packed_weight_tensors'])

    def test_replay_packing_matches_fresh_preparation(self):
        import tempfile
        import struct
        from replay_pipeline import Replay
        args=dict(prompt=3,decode=1,heads=4,kv_heads=2,dim=16,intermediate=128,vocab=192,
                  optimized_dataflow=True,decode_mapping='parallel_n_prefetch',gemv_pipeline=True)
        base=Program(**args).build()
        fresh=Program(**args,packed_weights=True).build()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            base.save(root/'source')
            replay=Replay(root/'source',pipeline=True,packed_weights=True)
            replay.save(root/'packed')
            image=(root/'packed/program.bin').read_bytes()
            size=struct.unpack_from('<4Q',image)[3]
            self.assertEqual(image[32:32+size],fresh.initial)
            self.assertEqual((root/'packed/golden.bin').read_bytes(),fresh.golden)
            self.assertEqual(replay.tasks,fresh.tasks)

if __name__=='__main__':unittest.main()
