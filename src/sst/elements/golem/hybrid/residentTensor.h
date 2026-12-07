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

enum class PrefillInputSource { Hbm, PackedLtcm, StridedLtcm, Mixed, HbmInRowGaps };

struct PrefillInputPlacement {
 PrefillInputSource source;
 uint64_t local = 0;
};

inline PrefillInputPlacement prefillInputPlacement(const std::vector<ResidentTensor>& live,
    uint64_t source, uint64_t rows, uint64_t stride)
{
 constexpr uint64_t rowBytes = 128;
 const auto end = source + (rows - 1) * stride + rowBytes;
 std::vector<const ResidentTensor*> overlaps;
 bool covered = false;
 for (const auto& view : live) {
  if (view.elem != 2 || end <= view.address ||
      source >= view.address + (view.rows - 1) * view.rs + (view.cols - 1) * view.cs + 2)
   continue;
  overlaps.push_back(&view);
  if (!view.covers(source, rows, 64, stride, 2, 2)) continue;
  covered = true;
  const auto offset = view.offset(source);
  bool packed = true;
  for (uint64_t row = 0; row < rows && packed; ++row)
   packed = view.offset(source + row * stride) == offset + row * rowBytes &&
            view.offset(source + row * stride + rowBytes - 2) == offset + (row + 1) * rowBytes - 2;
  if (packed) return {PrefillInputSource::PackedLtcm, view.local + offset};
 }
 if (covered) return {PrefillInputSource::StridedLtcm};
 if (overlaps.empty()) return {PrefillInputSource::Hbm};

 bool hbm = false;
 bool local = false;
 for (uint64_t row = 0; row < rows; ++row) {
  for (uint64_t byte = 0; byte < rowBytes; byte += 2) {
   const auto address = source + row * stride + byte;
   bool resident = false;
   for (const auto* view : overlaps) {
    if (view->covers(address, 1, 1, 2, 2, 2)) {
     resident = true;
     break;
    }
   }
   local |= resident;
   hbm |= !resident;
   if (local && hbm) return {PrefillInputSource::Mixed};
  }
 }
 return {local ? PrefillInputSource::StridedLtcm : PrefillInputSource::HbmInRowGaps};
}
}
