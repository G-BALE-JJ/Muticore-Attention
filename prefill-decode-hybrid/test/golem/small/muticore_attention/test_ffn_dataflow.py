"""FFN ACK-driven K publication, C parking and single-owner TU scheduling."""
from pathlib import Path
import os
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import test_decoder_stage_chain as stage_chain
from test_decoder_groups import timed_stub
from test_decoder_down_fusion import SOURCE
from test_decoder_tail import ROOT

class FfnDataflowTest(unittest.TestCase):
    def test_residency_chain_with_new_scheduling(self):
        with patch.dict(os.environ, {'GOLEM_DECODER_FFN_DATAFLOW':'1'}):
            stage_chain.DecoderStageChainTest().test_bits_traffic_lifetimes_and_shape_fallback()

    def test_boundary_schedule_preserves_bits_without_input_parks(self):
        self.check_delayed_acks(scheduled=True)

    def test_boundary_schedule_across_existing_k_windows(self):
        with patch.dict(os.environ, {'GOLEM_REUSE_WINDOW_K_TILES':'4'}):
            self.check_delayed_acks(scheduled=True)

    def test_boundary_schedule_residency_chain(self):
        with patch.dict(os.environ, {'GOLEM_DECODER_FFN_DATAFLOW':'1','GOLEM_DECODER_FFN_TU_SCHEDULE':'1'}):
            stage_chain.DecoderStageChainTest().test_bits_traffic_lifetimes_and_shape_fallback()

    def test_early_down_preserves_bits_with_delayed_reordered_acks_and_tails(self):
        self.check_delayed_acks(scheduled=False)

    def check_delayed_acks(self,scheduled):
        source=SOURCE.replace('bool residual=false) {', '''bool residual=false,bool pipeline=false) {
 setenv("GOLEM_ALL_GEMM_REUSE_WINDOW","0",1);
 setenv("GOLEM_DECODER_GEMM_REUSE_WINDOW","0",1);
 setenv("GOLEM_DECODER_FFN_LAYOUT","2",1);
 setenv("GOLEM_DECODER_ARRAY_GROUPS","1",1);
 setenv("GOLEM_DECODER_FFN_DATAFLOW",pipeline?"1":"0",1);''')
        source=source.replace('setenv("GOLEM_DECODER_FFN_DATAFLOW",pipeline?"1":"0",1);',
            'setenv("GOLEM_DECODER_FFN_DATAFLOW",pipeline?"1":"0",1);'+
            f'setenv("GOLEM_DECODER_FFN_TU_SCHEDULE",pipeline && {int(scheduled)}?"1":"0",1);')
        source=source.replace('sfu.step(t*1000);job.tick(t,t*1000);','sfu.step(t*1000);wcp.step(t);job.tick(t,t*1000);')
        source=source.replace('assert(!wcp.partialOwned);job.retire();sfu.now=0;',
            'assert(!wcp.partialOwned && wcp.events.empty());job.retire();sfu.now=0;wcp.bufferReady=0;')
        source=source[:source.index('int main()')]+r'''
int main(){
 for(auto shape:std::vector<std::pair<uint32_t,uint32_t>>{{64,0},{33,0},{65,1},{257,0},{1,0}})
  for(auto panel:{3u,16u}) {
   const auto expected=run(shape.first,shape.second,17,panel,true,true,true,false);
   assert(run(shape.first,shape.second,17,panel,true,true,true,true)==expected);
  }
}
'''
        stub=timed_stub()
        old='for(size_t i=0;i<data.size();++i)bytes[addr+i]=data[i];cb(true,tag);return true;'
        self.assertIn(old,stub)
        stub=stub.replace(old,'delayedReads.push_back([this,addr,data,tag,cb]{for(size_t i=0;i<data.size();++i)bytes[addr+i]=data[i];cb(true,tag);});return true;')
        # Deliberately keep later SiLU tiles unavailable after Down starts.
        stub=stub.replace('ready=now+73000;','ready=now+500000;')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name in ['globalmemory/globalmemory.h','tileengine/tileEngine.h']:
                p=root/'sst/elements/golem'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('#include "stub.h"\n')
            (root/'stub.h').write_text(stub);(root/'test.cc').write_text(source)
            subprocess.run(['g++','-std=c++17','-O2','-I',str(root),'-I',str(ROOT/'src'),str(root/'test.cc'),'-o',str(root/'test')],check=True)
            result=subprocess.run([str(root/'test')],capture_output=True,text=True,timeout=240,
                env=dict(os.environ,GOLEM_REUSE_WINDOW_ARRAY_GROUPS='1',GOLEM_REUSE_WINDOW_PREFETCH_SLOTS='4',
                    GOLEM_REUSE_WINDOW_EARLY_A='1',GOLEM_REUSE_WINDOW_A_PREFETCH='1',GOLEM_REUSE_WINDOW_OUTPUT_OVERLAP='1'))
            self.assertEqual(result.returncode,0,result.stderr[-4000:]+result.stdout[-4000:])
            rows=[dict(re.findall(r'(\w+)=(\d+)',line)) for line in result.stdout.splitlines() if line.startswith('[DECODER_FFN_DATAFLOW]')]
            candidate=[r for r in rows if r['enabled']=='1']
            self.assertTrue(candidate)
            for key in ['early_down_windows','published_tiles','producer_grants','down_grants']:
                self.assertGreater(sum(int(r[key]) for r in candidate),0,key)
            parks=sum(int(r['parked_c']) for r in candidate)
            if scheduled:
                self.assertEqual(parks,0)
                admissions=[dict(re.findall(r'(\w+)=(\d+)',line)) for line in result.stdout.splitlines()
                    if line.startswith('[DECODER_FFN_TU_SCHEDULE]') and 'enabled=1 ' in line]
                self.assertEqual(len(admissions),len(candidate))
                self.assertGreater(sum(int(r['early_admissions']) for r in admissions),0)
            else:self.assertGreater(parks,0)
            for line in result.stdout.splitlines():
                if line.startswith('[DECODER_BLOCK_PIPELINE]'):
                    self.assertIn('owner_at_finish=0 pending_at_finish=0',line)

if __name__=='__main__':unittest.main()
