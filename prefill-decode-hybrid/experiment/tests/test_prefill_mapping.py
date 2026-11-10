"""N splitting covers the same independent outputs on fixed workers."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from program import Program
from prefill_mapping import split_n

class PrefillMappingTests(unittest.TestCase):
    def test_more_workers_same_outputs_and_oracle(self):
        args=dict(managers=1,prompt=65,decode=1,heads=4,kv_heads=2,dim=16,
                  intermediate=257,vocab=193,optimized_dataflow=True,
                  decode_mapping='parallel_n_prefetch',gemv_pipeline=True)
        old=Program(**args).build()
        new=Program(**args,prefill_n_split=True).build()
        self.assertEqual(old.initial,new.initial)
        self.assertEqual(old.golden,new.golden)
        self.assertEqual([t for t in old.tasks if t[2]],[t for t in new.tasks if t[2]])
        self.assertEqual(new.tasks,split_n(old.tasks,4))
        self.assertTrue(any(t[1]>=2 for t in new.tasks if t[2]==0 and t[3]==1 and t[16]==0 and t[7]>1))
        for old_task in old.tasks:
            if old_task[2] or old_task[3]!=1 or old_task[16]:continue
            jobs=[t for t in new.tasks if t[0]==old_task[0] and t[4]==old_task[4] and
                  old_task[5]<=t[5]<old_task[5]+old_task[8]*old_task[13]]
            jobs.sort(key=lambda t:t[5])
            self.assertEqual(sum(t[8] for t in jobs),old_task[8])
            self.assertEqual(jobs[0][5],old_task[5])
            for a,b in zip(jobs,jobs[1:]):
                self.assertEqual(a[5]+a[8]*a[13],b[5])
                self.assertEqual(a[6]+a[8]*a[15],b[6])

    def test_already_full_wave_unchanged(self):
        p=Program(managers=1,prompt=256,decode=1,heads=4,kv_heads=2,dim=16,
                  intermediate=128,vocab=128).build()
        self.assertEqual(split_n(p.tasks,4),p.tasks)

    def test_replay_mapping_and_dependencies_match_generator(self):
        import tempfile
        from replay_pipeline import Replay
        args=dict(managers=1,prompt=65,decode=1,heads=4,kv_heads=2,dim=16,
                  intermediate=128,vocab=192,optimized_dataflow=True,
                  decode_mapping='parallel_n_prefetch',gemv_pipeline=True)
        base=Program(**args).build()
        fresh=Program(**args,prefill_n_split=True,exact_dependencies=True,packed_weights=True,
                      retain_prefill_input=True).build()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            base.save(root/'base');fresh.save(root/'fresh')
            replay=Replay(root/'base',pipeline=True,packed_weights=True,retain_prefill_input=True,
                          prefill_n_split=True,exact_dependencies=True)
            replay.save(root/'replay')
            self.assertEqual(replay.tasks,fresh.tasks)
            for name in ('schedule.bin','residency.bin','program.bin','golden.bin'):
                self.assertEqual((root/'replay'/name).read_bytes(),(root/'fresh'/name).read_bytes(),name)

if __name__=='__main__':unittest.main()
