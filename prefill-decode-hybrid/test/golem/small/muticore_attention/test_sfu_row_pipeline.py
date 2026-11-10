"""Exercise physical row credits, completion dependencies and shared VPU contention."""
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SOURCE = r'''
#include <sst/elements/golem/sfu/row_pipeline.h>
#include <sst/elements/golem/sfu/vector_pipeline.h>
#include <cassert>
#include <iostream>
#include <set>
using namespace SST::Golem;
using R=SFURowPipeline;
struct Fixture {
 TensorHardwarePipeline v,red,rsqrt,rd,wr,exp,rcp;
 Fixture() {v.configure(3,1,16);red.configure(4,1,16);rsqrt.configure(8,1,16);
 rd.configure(1,1,16);wr.configure(1,1,16);exp.configure(8,1,16);rcp.configure(8,1,16);}
};
SFUVectorRequest norm(std::vector<double>& x,std::vector<double>& g,unsigned width) {
 SFUVectorRequest r;r.op=SFUVectorOp::RmsNorm;r.input=&x;r.coefficients=&g;r.rowWidth=width;return r;
}
void numerics(bool tree) {
 for(unsigned width:{1u,17u,258u,4096u,8192u}) {
  Fixture f;R s(f.v,f.red,f.rsqrt,f.rd,f.wr,16,32,16,65536,262144,4,8,64,SFUInternalPrecision::FP16,tree);
  std::vector<double>x(width,1),g(width,1);auto r=norm(x,g,width);uint64_t id=0;
  assert(s.submit(r,0,&id));assert(s.takeCompleted().empty());
  std::vector<double> expected;assert(evaluateSFUVectorOp(r,&expected,SFUArithmetic{},tree));
  unsigned t=0;std::vector<R::Completion> done;
  for(;t<200000 && s.active();++t) {s.step(t);auto v=s.takeCompleted();done.insert(done.end(),v.begin(),v.end());}
  assert(!s.active() && done.size()==1 && done[0].values==expected);
  if(tree) for(auto value:done[0].values)assert(value==1);
  if(!tree && width==4096)assert(done[0].values[0]==vectorFp16Value(std::sqrt(2.f)));
  assert(!s.rowUsed() && !s.stagingUsed() && s.rowHighWater<=65536);
  assert(f.rd.acceptedTokens && f.wr.acceptedTokens && f.rsqrt.acceptedTokens==1);
  if(width==8192 && tree)std::cout<<"8192-element RMSNorm cycles="<<done[0].completionCycle<<"\n";
 }
}
void rope() {
 Fixture f;R s(f.v,f.red,f.rsqrt,f.rd,f.wr,16,32,16,65536,262144,4,8,64);
 std::vector<double>x(70),g(40);std::vector<uint32_t>pos{1,0};
 for(size_t i=0;i<x.size();++i)x[i]=vectorFp16Value(-1.137+(i%31)*.0217);
 for(size_t i=0;i<g.size();++i)g[i]=vectorFp16Value(.25+(i%13)*.125);
 SFUVectorRequest r;r.op=SFUVectorOp::Rope;r.input=&x;r.coefficients=&g;r.positions=&pos;
 r.rowWidth=35;r.activeWidth=18;r.coefficientStride=20;r.coefficientOffset=2;
 std::vector<double>expected;assert(evaluateSFUVectorOp(r,&expected));uint64_t id=0;
 assert(s.submit(r,0,&id));x.clear();g.clear();pos.clear();
 std::vector<R::Completion>done;
 for(unsigned t=0;t<10000 && s.active();++t) {s.step(t);auto v=s.takeCompleted();done.insert(done.end(),v.begin(),v.end());}
 assert(done.size()==1 && done[0].values==expected);
 assert(!f.red.acceptedTokens && !f.rsqrt.acceptedTokens);
}
void capacity() {
 Fixture f;R s(f.v,f.red,f.rsqrt,f.rd,f.wr,16,8,4,272,204,4,2,64);
 std::vector<double>x(34,.25),g(17,1);auto r=norm(x,g,17);uint64_t a=0,b=99;
 assert(s.submit(r,0,&a)); // 170 bytes of staging, two 136-byte row contexts.
 assert(!s.submit(r,0,&b) && b==99 && s.stagingUsed()==170);
 auto bad=r;bad.rowWidth=0;assert(!s.submit(bad,0,&b));
 bool first=true;std::vector<R::Completion>done;
 std::map<std::pair<uint64_t,int>,uint64_t>ready;
 for(unsigned t=0;t<20000 && s.active();++t) {
  s.step(t,[&](const R::Issue&i){
   assert(i.port==R::Port::Compute || i.bytes<=(i.port==R::Port::Read?16u:8u));
   auto key=std::make_pair(i.context,int(i.first));assert(i.issueCycle>=ready[key]);ready[key]=i.completionCycle;
   if(first){assert(i.port==R::Port::Write && i.phase==R::Phase::Load);first=false;}
  });auto v=s.takeCompleted();done.insert(done.end(),v.begin(),v.end());
 }
 assert(!s.active() && done.size()==1 && s.rowHighWater==272 && s.stagingHighWater==170);
 assert(s.admissionBackpressure && !s.stagingUsed() && !s.rowUsed());
 assert(s.submit(r,20000,&b)); // All credits returned.
}
uint64_t shared(bool busy) {
 Fixture f;R s(f.v,f.red,f.rsqrt,f.rd,f.wr,16,32,16,65536,262144,4,8,64);
 SFUVectorPipeline v(f.v,f.exp,f.rcp,16,16,64,8);
 std::vector<double>x(258,.25),g(258,1);auto r=norm(x,g,258);uint64_t id;
 assert(s.submit(r,0,&id));
 if(busy) {r.op=SFUVectorOp::SiluMultiply;assert(v.submit(r,0,&id));}
 SFUSharedVectorArbiter arbiter;
 std::set<uint64_t>vpu,read,write;uint64_t end=0;unsigned completed=0;
 for(unsigned t=0;t<10000 && (s.active()||v.active());++t) {
  auto rows=[&]{s.step(t,[&](const R::Issue&i){
   if(i.port==R::Port::Read)assert(read.insert(i.issueCycle).second);
   else if(i.port==R::Port::Write)assert(write.insert(i.issueCycle).second);
   else if(std::string(i.unit)=="vector")assert(vpu.insert(i.issueCycle).second);
  });};
  auto vectors=[&]{v.step(t,[&](const auto&i){if(i.stage!=SFUVectorPipeline::Exp && i.stage!=SFUVectorPipeline::Reciprocal)
    assert(vpu.insert(i.issueCycle).second);});};
  arbiter.step(t,f.v,rows,vectors);
  for(auto& c:s.takeCompleted()){end=c.completionCycle;++completed;}
  for(auto& c:v.takeCompleted()) {std::vector<double>expected;assert(evaluateSFUVectorOp(r,&expected));assert(c.values==expected);}
 }
 assert(!s.active() && !v.active() && completed==1);return end;
}
void gate() {
 for(auto precision:{SFUInternalPrecision::FP16,SFUInternalPrecision::FP32}) {
 Fixture f;SFUVectorPipeline v(f.v,f.exp,f.rcp,16,16,64,8,8192,precision);
 std::vector<double>x(8192),g(8192);for(size_t i=0;i<x.size();++i){x[i]=-12+(i%97)*.25;g[i]=.25+(i%13)*.125;}
 auto r=norm(x,g,8192);r.op=SFUVectorOp::SiluMultiply;uint64_t id;
 std::vector<double>expected,activation;
 auto separate=r;separate.op=SFUVectorOp::Silu;assert(evaluateSFUVectorOp(separate,&activation,SFUArithmetic(precision)));
 separate.op=SFUVectorOp::Multiply;separate.input=&activation;assert(evaluateSFUVectorOp(separate,&expected,SFUArithmetic(precision)));
 assert(v.submit(r,0,&id));std::vector<SFUVectorPipeline::Completion>done;
 std::vector<std::array<uint64_t,8>>ready(x.size());
 for(unsigned t=0;t<10000 && v.active();++t){v.step(t,[&](const auto&i){
  for(size_t k=i.first;k<i.first+i.elements;++k){
   if(i.stage!=SFUVectorPipeline::Negate)assert(i.issueCycle>=ready[k][i.stage==SFUVectorPipeline::GateMultiply?5:i.stage-1]);
   ready[k][i.stage]=i.completionCycle;
  }
 });auto c=v.takeCompleted();done.insert(done.end(),c.begin(),c.end());}
 assert(!v.active() && done.size()==1 && done[0].values==expected);
 assert(f.rcp.acceptedTokens==512 && f.v.acceptedTokens==2560 && v.fifoHighWater<=64);
 std::cout<<"8192-element fused SiLU*gate cycles="<<done[0].completionCycle<<"\n";
 }
}
int main(int argc,char**argv){assert(argc==2);std::string mode=argv[1];
 if(mode=="tree")numerics(true);else if(mode=="sequential")numerics(false);
 else if(mode=="rope")rope();else if(mode=="capacity")capacity();else if(mode=="gate")gate();
 else if(mode=="shared"){auto clean=shared(false),busy=shared(true);assert(busy>clean);
 std::cout<<"RMSNorm VPU contention cycles: clean="<<clean<<" busy="<<busy<<"\n";}
 else assert(false);
}
'''

class SFURowPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        p = Path(cls.temp.name)
        (p/'test.cc').write_text(SOURCE)
        cls.exe = p/'test'
        subprocess.run(['g++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                        '-I', str(ROOT/'src'), str(p/'test.cc'), '-o', str(cls.exe)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_fp16_tree_wide_and_odd_rows(self):
        subprocess.run([str(self.exe), 'tree'], check=True)

    def test_explicit_sequential_comparison(self):
        subprocess.run([str(self.exe), 'sequential'], check=True)

    def test_rope_positions_offsets_tail_and_operand_lifetime(self):
        subprocess.run([str(self.exe), 'rope'], check=True)

    def test_finite_buffers_ports_dependency_and_credit_return(self):
        subprocess.run([str(self.exe), 'capacity'], check=True)

    def test_shared_vector_arbitration(self):
        subprocess.run([str(self.exe), 'shared'], check=True)

    def test_gate_fusion_rounding_dependency_and_vector_reciprocal(self):
        subprocess.run([str(self.exe), 'gate'], check=True)

if __name__ == '__main__':
    unittest.main()
