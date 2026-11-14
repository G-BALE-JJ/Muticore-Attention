import collections,copy,sys,unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))
from spread_vectors import transform
class SpreadTest(unittest.TestCase):
 def test_all_workers_across_waves_preserves_every_view_and_math_field(self):
  tasks=[]
  for wave in range(16):
   for w in range(8):
    t=[0]*40;t[0]=wave;t[1]=w;t[3]=2;t[16]=2;t[7]=4;t[8]=2048;t[4]=4096+(wave*8+w)*16384;t[6]=t[4]+10000000;tasks.append(t)
  for kind,op,mode in [(4,0,0),(2,0,0),(2,2,1),(9,2,0)]:
   t=[0]*40;t[1]=7;t[2]=mode;t[3]=kind;t[16]=op;tasks.append(t)
  before=copy.deepcopy(tasks);r=SimpleNamespace(workers=16,tasks=tasks,config={});transform(r)
  self.assertEqual(collections.Counter(t[1] for t in tasks[:128]),{w:8 for w in range(16)})
  for a,b in zip(before,tasks):
   self.assertEqual(a[:1]+a[2:],b[:1]+b[2:])
  self.assertEqual(before[128:],tasks[128:]);self.assertEqual(r.config['prefill_vector_moved_tasks'],64)
if __name__=='__main__':unittest.main()
