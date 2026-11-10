"""Scheduling must preserve inputs, rounding boundaries and tail coverage."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from program import Program

class PipelinePlanTests(unittest.TestCase):
 def test_prefill_single_row_and_decode_pipeline_keep_oracle(self):
  args=dict(prompt=3,decode=2,heads=4,kv_heads=2,dim=16,intermediate=257,vocab=16385,
            decode_mapping='parallel_n_prefetch',optimized_dataflow=True)
  base=Program(**args).build()
  new=Program(**args,gemv_pipeline=True,prefill_single_row_n=True).build()
  self.assertEqual(base.initial,new.initial)
  self.assertEqual(base.golden,new.golden)
  self.assertEqual(base.phase_tokens,new.phase_tokens)
  for mode in (0,1):
   tasks=[t for t in new.tasks if t[2]==mode and t[31]]
   self.assertTrue(tasks)
   self.assertTrue(all(t[31]==5 and t[7]==1 and t[16]==0 and t[8]<=4096 for t in tasks))
  # Multirow Prefill continues using its original row-reuse path.
  self.assertTrue(all(not t[31] for t in new.tasks if t[2]==0 and t[3]==1 and t[7]>1))
  # Tail jobs and multiple waves are bounded to the existing TU contexts.
  lm=new.names['lm_head'];tasks=[t for t in new.tasks if t[2]==0 and t[3]==1 and lm.address<=t[5]<lm.address+lm.rows*lm.rs]
  self.assertEqual(sum(t[8] for t in tasks),args['vocab'])
  self.assertGreater(len(tasks),new.workers)

 def test_narrow_prefill_keeps_original_mapping(self):
  args=dict(prompt=2,decode=1,heads=4,kv_heads=2,dim=16,intermediate=257,vocab=513,
            decode_mapping='parallel_n_prefetch')
  base=Program(**args).build()
  new=Program(**args,gemv_pipeline=True,gemv_coalesce=True,prefill_single_row_n=True).build()
  self.assertEqual([t for t in base.tasks if t[2]==0],[t for t in new.tasks if t[2]==0])
  self.assertEqual(base.golden,new.golden)
  self.assertTrue(all(t[31]==13 for t in new.tasks if t[2]==1 and t[31]))

 def test_frozen_replay_matches_generator(self):
  import tempfile
  from replay_pipeline import Replay
  args=dict(prompt=3,decode=2,heads=4,kv_heads=2,dim=16,intermediate=257,vocab=16385,
            decode_mapping='parallel_n_prefetch',optimized_dataflow=True)
  base=Program(**args).build()
  new=Program(**args,gemv_pipeline=True,gemv_coalesce=True,prefill_single_row_n=True).build()
  with tempfile.TemporaryDirectory() as temp:
   base.save(Path(temp))
   replay=Replay(temp,pipeline=True,coalesce=True,prefill=True)
   self.assertEqual(replay.tasks,new.tasks)
   baseline=Replay(temp)
   self.assertEqual(baseline.tasks,base.tasks)

if __name__=='__main__':unittest.main()

class PreserveOwnerReplayTests(unittest.TestCase):
 def test_preserve_owner_keeps_each_original_column_range(self):
  import tempfile
  from replay_pipeline import Replay
  args=dict(prompt=3,decode=2,heads=4,kv_heads=2,dim=16,intermediate=257,vocab=32769,
            decode_mapping='parallel_n_prefetch',optimized_dataflow=True)
  base=Program(**args).build();lm=base.names['lm_head']
  def lm_tasks(tasks):return [t for t in tasks if t[2]==0 and t[3]==1 and lm.address<=t[5]<lm.address+lm.rows*lm.rs]
  with tempfile.TemporaryDirectory() as temp:
   base.save(Path(temp));new=Replay(temp,pipeline=True,coalesce=True,prefill=True,preserve_owner=True)
   old_jobs=lm_tasks(base.tasks);new_jobs=lm_tasks(new.tasks)
   self.assertTrue(new_jobs)
   for old in old_jobs:
    jobs=sorted([t for t in new_jobs if t[1]==old[1]],key=lambda t:t[5])
    self.assertEqual(sum(t[8] for t in jobs),old[8])
    self.assertEqual(jobs[0][5],old[5]);self.assertEqual(jobs[0][6],old[6])
    self.assertTrue(all(t[8]<=4096 and t[31]==13 for t in jobs))
    for a,b in zip(jobs,jobs[1:]):
     self.assertEqual(a[5]+a[8]*a[13],b[5]);self.assertEqual(a[6]+a[8]*a[15],b[6])
