#pragma once
#include <array>
#include <cstdint>
#include <vector>
namespace SST::Golem::Hybrid {
// Metadata only; tensor payload exists solely in timed existing LTCM SRAM.
struct ResidentTensor {
 uint64_t task=0,local=0,last=0,address=0,rows=0,cols=0,rs=0,cs=0,elem=0;
 bool covers(uint64_t a,uint64_t r,uint64_t c,uint64_t rowStride,uint64_t colStride,uint64_t e)const{
  if(e!=elem || !r || !c)return false;
  for(uint64_t i=0;i<r;++i)for(uint64_t j=0;j<c;++j){
   uint64_t x=a+i*rowStride+j*colStride;
   if(x<address)return false;uint64_t off=x-address,row=off/rs,col=(off%rs)/cs;
   if(row>=rows || col>=cols || off%cs)return false;
  }return true;
 }
 uint64_t offset(uint64_t a)const{uint64_t x=a-address;return ((x/rs)*cols+(x%rs)/cs)*elem;}
 uint64_t size()const{return rows*cols*elem;}
};
}
