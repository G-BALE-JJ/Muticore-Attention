"""Regression checks for hazards the shadow analysis must not hide."""
import unittest
from shadow import block_versions,block_timeline


def row(kind,done,lo=0,hi=4096,submit=None,request=1,client=0):
    return kind,request,client,done if submit is None else submit,done,done,lo,hi,1


class ShadowTests(unittest.TestCase):
    def test_future_reader_and_partial_overwrite(self):
        rows=[row(1,10),row(0,20,0,2048),row(1,30,0,2048),
              row(0,80,2048,4096,request=2),row(0,90,0,2048,request=3)]
        versions,pins,missing,failed=block_versions(rows,100)
        self.assertEqual((missing,failed),(0,0))
        self.assertEqual([v['last'] for v in versions],[80,90])
        timeline=block_timeline(versions,pins,100)
        self.assertNotIn((20,(1,0,1)),timeline)
        self.assertIn((90,(1,0,1)),timeline)
        self.assertIn((100,(0,0,0)),timeline)

    def test_dma_pin_blocks_reclaim_until_ack(self):
        versions,pins,_,_=block_versions([row(1,10),row(0,20),row(3,70,submit=15)],100)
        self.assertIn((70,(1,0,1)),block_timeline(versions,pins,100))
        self.assertNotIn((20,(1,0,1)),block_timeline(versions,pins,100))

    def test_reused_address_has_distinct_generation(self):
        versions,_,_,_=block_versions([row(1,10),row(0,20),row(1,30),row(0,40)],50)
        self.assertEqual([v['generation'] for v in versions],[1,2])
        self.assertEqual([v['last'] for v in versions],[20,40])
        self.assertEqual(versions[0]['fragments'],[(0,4096,30)])

    def test_uninitialized_reads_are_reported(self):
        _,_,missing,_=block_versions([row(1,10,0,2048),row(0,20)],30)
        self.assertEqual(missing,2048)

    def test_split_version_reader_count_and_bytes(self):
        consumers=[]
        versions,_,missing,_=block_versions([row(1,10),row(1,15,1024,2048),row(0,20)],30,
                                             lambda *x:consumers.append(x))
        self.assertEqual(missing,0)
        self.assertEqual([v['readers'] for v in versions],[1,1])
        self.assertEqual(sum(c[-1] for c in consumers),4096)

    def test_analyzer_end_to_end(self):
        import csv,json,tempfile
        from pathlib import Path
        import numpy as np
        from shadow import analyze,DTYPE
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as d:
            p=Path(d)
            (p/'validation.json').write_text(json.dumps(dict(passed=True,workers=1,last_ack_cycle=100,cache_exact=True,architecture_audit="PASS",bitwise_tensors=1,total_tensors=1)))
            np.array([0,1,1,0]+[0]*40,dtype='<u8').tofile(p/'program.bin')
            np.array([0],dtype='<u8').tofile(p/'residency.bin')
            (p/'trace.csv.memory.csv').write_text('event,worker,task,logical_address,cycle,physical_address,bytes\n')
            np.array([(0,1,1,1,0,0,10000,0x10000,4096,1),
                      (0,0,2,2,20000,20000,30000,0x10000,4096,1)],dtype=DTYPE).tofile(p/'ltcm_blocks.bin')
            r=analyze(p,p/'analysis');w=r['workers'][0]
            self.assertTrue(r['audit_passed'])
            self.assertEqual(w['requests_by_kind'],{'1':1,'0':1})
            self.assertEqual(w['peak_initialized_block_bytes'],4096)
            self.assertEqual(w['peak_hindsight_reclaimable_block_bytes'],4096)

    def test_strided_row_gap_is_not_a_consumer(self):
        from shadow import intersect_blocks
        resident=[0,0xb0000,3,0x1000000,2,4,16,2,2]
        self.assertEqual(intersect_blocks(resident,(0x1000008,2,4,16,2,2)),set())
        self.assertEqual(intersect_blocks(resident,(0x1000000,2,4,16,2,2)),{0xb0000//4096})

    def test_transposed_reader_maps_to_same_physical_blocks(self):
        from shadow import intersect_blocks
        resident=[0,0xb0000,3,0x1000000,2,4,8,2,2]
        self.assertEqual(intersect_blocks(resident,(0x1000000,4,2,2,8,2)),{0xb0000//4096})

    def test_future_reader_discovery_does_not_trust_last_index(self):
        import tempfile
        from pathlib import Path
        import numpy as np
        from shadow import planned_readers
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as d:
            p=Path(d);tasks=np.zeros((2,40),dtype='<u8')
            t=tasks[1];t[3]=3;t[4]=0x1000000;t[7]=1;t[8]=4;t[10]=8;t[11]=2
            with (p/'program.bin').open('wb') as f:
                np.array([0,1,2,0],dtype='<u8').tofile(f);tasks.tofile(f)
            np.array([1,0,0xb0000,0,0x1000000,1,4,8,2,2],dtype='<u8').tofile(p/'residency.bin')
            result,issues=planned_readers(p,{1:100},p)
            self.assertEqual(result[(0,0,0x1000000)][0xb0000//4096],{1})
            self.assertTrue(any('beyond declared' in x for x in issues))


if __name__=='__main__':unittest.main()
