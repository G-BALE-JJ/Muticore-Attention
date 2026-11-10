"""Single-read calendars and production packed LUT contract."""
from pathlib import Path
import subprocess,tempfile,unittest,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'test/attention_cluster_8qk_8pv'))
from sfu_fp16_v5_reference import exp_lut,silu_lut

class SinglePortLutTest(unittest.TestCase):
 def test_production_lut_and_shared_port(self):
  code=r'''
#include <sst/elements/golem/sfu/arithmetic.h>
#include <sst/elements/golem/sfu/hardware_pipeline.h>
#include <cassert>
#include <iostream>
using namespace SST::Golem;
int main(){
 TensorHardwarePipeline exp,online,silu;
 exp.configure(3,1,16); online.configure(3,1,16); silu.configure(3,1,16);
 exp.configureReplicas(4);online.configureReplicas(4);silu.configureReplicas(4);
 exp.rom=std::make_shared<TensorHardwarePipeline::RomPorts>(4);online.rom=exp.rom;
 silu.rom=std::make_shared<TensorHardwarePipeline::RomPorts>(4);
 uint64_t done;
 for(int b=0;b<4;++b){assert(exp.reserve(0,&done,16));assert(done==18);}
 assert(online.reserve(0,&done,1));assert(done==19);
 assert(silu.reserve(0,&done,1));assert(done==3);
 assert(exp.rom->reads[0]==17);
 static_assert(SFULut::expBytes+SFULut::siluBytes+SFULut::sqrtBytes+SFULut::reciprocalBytes==22528);
 SFUArithmetic a(SFUInternalPrecision::FP16,SFUNonlinearBackend::Lut);
 for(unsigned i=0;i<65536;++i){double x=golem_fp16_to_float(i);
  uint16_t out[]={SFULut::bits(a.exp(x)),SFULut::bits(a.silu(x)),SFULut::bits(a.sqrt(x)),SFULut::bits(a.rsqrt(x))};
  std::cout.write(reinterpret_cast<char*>(out),sizeof(out));
 }
}
'''
  with tempfile.TemporaryDirectory() as d:
   d=Path(d);(d/'check.cc').write_text(code)
   subprocess.run(['g++','-std=c++17','-O2','-Wall','-Wextra','-Werror','-I',str(ROOT/'src'),str(d/'check.cc'),'-o',str(d/'check')],check=True)
   raw=subprocess.run([str(d/'check')],capture_output=True,check=True).stdout
  got=np.frombuffer(raw,dtype='<u2').reshape(-1,4).view('<f2')
  x=np.arange(65536,dtype='<u2').view('<f2')
  with np.errstate(all='ignore'):
   sqrt=np.sqrt(x.astype('f8')).astype('f2')
   expected=[exp_lut(x),silu_lut(x),sqrt,(1/sqrt.astype('f8')).astype('f2')]
  for i,want in enumerate(expected):
   mask=~np.isnan(want)
   np.testing.assert_array_equal(got[mask,i].view('u2'),want[mask].view('u2'))
   self.assertTrue(np.isnan(got[~mask,i]).all())
 def test_generators(self):
  for name in ['generate_sfu_lut.py','generate_silu_lut.py']:
   subprocess.run([sys.executable,str(ROOT/'scripts'/name),'--check'],check=True)
if __name__=='__main__':unittest.main()
