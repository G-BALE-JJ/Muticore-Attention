#include <sst/elements/golem/tileunit/hostProjection.h>
#include <sst/elements/golem/tileunit/tileUnit.h>
#include <random>
#include <cassert>
using namespace SST::Golem;
int main(){
 if(!__builtin_cpu_supports("f16c"))return 0;
 std::mt19937 rng(11);std::uniform_int_distribution<uint32_t>d(0,0xfbff);
 float matrix[64*64],input[64],out[64];TileUnit<float> tu(64);
 for(int trial=0;trial<400;++trial){
  auto sample=[&](){GolemFp16 h;h.bits=d(rng);if((h.bits&0x7c00)==0x7c00)h.bits=0;return float(h);};
  for(auto&v:matrix)v=sample();for(auto&v:input)v=sample();
  const uint32_t k=1+trial%64;hostProjectionDots(matrix,input,out,64,64,k);
  for(int row=0;row<64;++row){GolemFp16 a(out[row]),b=tu.projectionDot(row,matrix+row*64,input,k);
   assert(a.bits==b.bits || (std::isnan(float(a)) && std::isnan(float(b))));}
 }
}
