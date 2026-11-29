"""Same-resource serial/overlap pairs and grant-based shared VPU arbitration."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[4]
SOURCE=r'''
#include <sst/elements/golem/sfu/row_pipeline.h>
#include <sst/elements/golem/sfu/vector_pipeline.h>
#include <cassert>
#include <iostream>
#include <set>
using namespace SST::Golem;
using R=SFURowPipeline;
struct Result {uint64_t cycles,beats,waits;size_t high,rowHigh;std::vector<double> values;};
Result run(bool overlap,unsigned width,unsigned rows,bool rope,bool tree,unsigned credits=4,unsigned ii=1,unsigned depth=16) {
 TensorHardwarePipeline v,red,root,rd,wr,divide;
 v.configure(3,ii,depth);red.configure(4,ii,depth);root.configure(8,ii,depth);
 rd.configure(2,1,depth);wr.configure(2,1,depth);divide.configure(8,ii,depth);
 R s(v,red,root,rd,wr,16,32,16,65536,262144,4,8,16*credits,SFUInternalPrecision::FP16,tree,&divide,SFUNonlinearBackend::Libm,overlap);
 std::vector<double>x(width*rows),g(width);std::vector<uint32_t>positions(rows,0);
 for(size_t i=0;i<x.size();++i)x[i]=vectorFp16Value((int((i*47+13)%997)-498)*.137);
 for(size_t i=0;i<g.size();++i)g[i]=vectorFp16Value(.125+(i%31)*.03125);
 SFUVectorRequest r;r.op=rope?SFUVectorOp::Rope:SFUVectorOp::RmsNorm;
 r.input=&x;r.coefficients=&g;r.positions=&positions;r.rowWidth=width;
 r.activeWidth=width&~1u;r.coefficientStride=width;
 std::vector<double>expected;assert(evaluateSFUVectorOp(r,&expected,SFUArithmetic{},tree));
 uint64_t id;assert(s.submit(r,0,&id));
 std::set<std::pair<std::string,uint64_t>>ports;
 std::vector<R::Completion>done;
 for(uint64_t t=0;t<200000 && s.active();++t) {
  s.step(t,[&](const auto&i){
   assert(ports.insert({i.unit,i.issueCycle}).second);
   assert(i.completionCycle>i.issueCycle);
   assert(s.beatUsed()<=credits);
  });
  auto c=s.takeCompleted();done.insert(done.end(),c.begin(),c.end());
 }
 assert(!s.active() && done.size()==1 && done[0].values==expected);
 assert(!s.beatUsed() && !s.rowUsed() && !s.stagingUsed());
 assert(s.beatHighWater<=credits && s.rowHighWater<=65536);
 return {done[0].completionCycle,s.issuedBeats,s.resourceBackpressure,s.beatHighWater,s.rowBeatHighWater,done[0].values};
}
void compare() {
 for(unsigned width:{1u,2u,17u,65u,258u,1024u,4096u,8192u})
 for(bool tree:{false,true})for(unsigned ii:{1u,2u}) {
  unsigned rows=width<=258?3:1;
  auto a=run(false,width,rows,false,tree,4,ii,2),b=run(true,width,rows,false,tree,4,ii,2);
  assert(a.values==b.values && a.beats==b.beats);
 }
 for(unsigned width:{2u,35u,258u,1024u}) {
  auto a=run(false,width,2,true,true),b=run(true,width,2,true,true);
  assert(a.values==b.values && a.beats==b.beats);
 }
 auto a=run(false,65,1,false,true,1),b=run(true,65,1,false,true,1);
 assert(a.cycles==b.cycles && b.rowHigh==1);
}
void benchmark() {
 for(bool rope:{false,true}){
  auto a=run(false,8192,1,rope,true),b=run(true,8192,1,rope,true);
  assert(a.values==b.values && a.beats==b.beats && b.rowHigh>1 && b.cycles<a.cycles);
  std::cout<<(rope?"rope":"rmsnorm")<<" "<<a.cycles<<" "<<b.cycles<<" "<<b.high<<" "<<b.rowHigh<<" "<<a.beats<<" "<<a.waits<<" "<<b.waits<<"\n";
 }
}
void arbitration() {
 for(unsigned ii:{1u,2u,3u,4u})for(bool grant:{false,true}) {
  TensorHardwarePipeline v;v.configure(3,ii,16);SFUSharedVectorArbiter a;a.grantBased=grant;
  for(uint64_t t=0;t<1000;++t) {
   auto request=[&] {if(t>=v.nextIssueCycle){uint64_t done;v.reserve(t,&done);}};
   a.step(t,v,request,request);
  }
  if(grant){assert(a.rowGrants>0 && a.vectorGrants>0);assert(a.rowGrants<=a.vectorGrants+1 && a.vectorGrants<=a.rowGrants+1);}
  if(!grant && ii==2)assert(a.rowGrants==0 && a.vectorGrants==500);
 }
 // Ready vector work completes under sustained row pressure and vice versa.
 for(unsigned ii:{2u,4u}) {
  TensorHardwarePipeline v,e,r,red,root,rd,wr,divide;
  v.configure(3,ii,4);e.configure(9,4,4);r.configure(8,4,4);red.configure(4,1,4);
  root.configure(8,1,4);rd.configure(1,1,4);wr.configure(1,1,4);divide.configure(8,1,4);
  R rows(v,red,root,rd,wr,16,32,16,65536,262144,4,8,64,SFUInternalPrecision::FP16,true,&divide);
  SFUVectorPipeline vectors(v,e,r,16,16,64,8);
  std::vector<double>x(8192,.125),g(8192,1);SFUVectorRequest q;q.input=&x;q.coefficients=&g;q.rowWidth=8192;q.op=SFUVectorOp::RmsNorm;
  uint64_t id;assert(rows.submit(q,0,&id));q.op=SFUVectorOp::SiluMultiply;assert(vectors.submit(q,0,&id));
  SFUSharedVectorArbiter a;unsigned nr=0,nv=0;
  for(uint64_t t=0;t<100000 && (rows.active()||vectors.active());++t){
   a.step(t,v,[&]{rows.step(t);},[&]{vectors.step(t);});
   for(auto& c:rows.takeCompleted()){++nr;for(auto value:c.values)assert(value==1);}
   for(auto& c:vectors.takeCompleted()){
    ++nv;std::vector<double>expected;assert(evaluateSFUVectorOp(q,&expected));assert(c.values==expected);
   }
  }
  assert(nr==1 && nv==1 && a.rowGrants && a.vectorGrants);
 }
}
int main(int argc,char**argv){assert(argc==2);std::string mode=argv[1];
 if(mode=="compare")compare();else if(mode=="benchmark")benchmark();else if(mode=="arbitration")arbitration();else assert(false);
}
'''
class SFUOverlapTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();p=Path(cls.temp.name);(p/'test.cc').write_text(SOURCE);cls.exe=p/'test'
        subprocess.run(['g++','-std=c++17','-O2','-Wall','-Wextra','-Werror','-I',str(ROOT/'src'),str(p/'test.cc'),'-o',str(cls.exe)],check=True)
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def test_fixed_hardware_numeric_order_tails_small_credits_and_queue_pressure(self):
        subprocess.run([str(self.exe),'compare'],check=True,timeout=60)
    def test_single_row_overlap_benchmark_with_fixed_pool(self):
        p=subprocess.run([str(self.exe),'benchmark'],check=True,capture_output=True,text=True,timeout=30)
        evidence={}
        for line in p.stdout.splitlines():
            name,*values=line.split();a,b,high,row_high,beats,oldwait,newwait=map(int,values)
            evidence[name]=dict(serial_cycles=a,overlap_cycles=b,beat_high_water=high,row_beat_high_water=row_high,issued_beats=beats,serial_resource_backpressure=oldwait,overlap_resource_backpressure=newwait)
        directory=os.getenv('GOLEM_SFU_OVERLAP_EVIDENCE')
        if directory:
            p=Path(directory);p.mkdir(parents=True,exist_ok=True)
            (p/'microbench.json').write_text(json.dumps(dict(status='PASS',boundary='submit to SFU completion; excludes external GM/DMA',hardware=dict(lanes=16,read_elements=32,write_elements=16,row_bytes=65536,staging_bytes=262144,beat_elements=64),cases=evidence),indent=2)+'\n')
    def test_grant_fairness_even_ii_and_real_contending_clients(self):
        subprocess.run([str(self.exe),'arbitration'],check=True,timeout=30)
if __name__=='__main__':unittest.main()
