#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
namespace SST::Golem::Hybrid {
struct MatrixTransferOrder {
 size_t rows=0,cols=0,elem=0;
 bool byColumn=false;

 size_t row(size_t index) const { return byColumn?index%rows:index/cols; }
 size_t column(size_t index) const { return byColumn?index/rows:index%cols; }
 size_t logicalOffset(size_t offset) const {
  const auto index=offset/elem;
  return (row(index)*cols+column(index))*elem+offset%elem;
 }

 void unpack(const uint8_t* span, size_t offset, size_t bytes, uint8_t* logical) const {
  if (!byColumn) { std::memcpy(logical+offset,span,bytes); return; }
  for (size_t n=0;n<bytes;++n) logical[logicalOffset(offset+n)]=span[n];
 }

 void pack(const uint8_t* logical, size_t offset, size_t bytes, uint8_t* span) const {
  if (!byColumn) { std::memcpy(span,logical+offset,bytes); return; }
  for (size_t n=0;n<bytes;++n) span[n]=logical[logicalOffset(offset+n)];
 }
};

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
 // The caller has already checked that this view covers the requested elements.
 bool packedTranspose(uint64_t a, uint64_t r, uint64_t c, uint64_t rowStride, uint64_t colStride) const {
  if (r < 2 || c < 2) return false;
  const auto start = offset(a);
  for (uint64_t column = 0; column < c; ++column)
   for (uint64_t row = 0; row < r; ++row)
    if (offset(a + row * rowStride + column * colStride) != start + (column * r + row) * elem)
     return false;
  return true;
 }
 // True when each requested column is contiguous and columns can be issued in
 // ascending, disjoint tensor-offset order. Coverage is checked by the caller.
 bool contiguousColumns(uint64_t a, uint64_t r, uint64_t c, uint64_t rowStride, uint64_t colStride) const {
  if (r < 2 || c < 2 || offset(a+rowStride)!=offset(a)+elem) return false;
  uint64_t previousEnd=0;
  for (uint64_t column=0;column<c;++column) {
   const auto begin=offset(a+column*colStride);
   if (begin<previousEnd) return false;
   for (uint64_t row=1;row<r;++row)
    if (offset(a+row*rowStride+column*colStride)!=begin+row*elem) return false;
   previousEnd=begin+r*elem;
  }
  return true;
 }

 // Transfer one contiguous range within the same live allocation. LTCM
 // translation determines the physical segments when the range is submitted.
 size_t contiguousElements(const MatrixTransferOrder& order, uint64_t a,
                           uint64_t rs, uint64_t cs, size_t first, size_t limit) const {
  const auto start=offset(a+order.row(first)*rs+order.column(first)*cs);
  const auto end=std::min(order.rows*order.cols,first+limit/order.elem);
  size_t next=first+1;
  for (;next<end;++next)
   if (offset(a+order.row(next)*rs+order.column(next)*cs)!=start+(next-first)*elem) break;
  return next-first;
 }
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
