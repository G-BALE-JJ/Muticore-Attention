#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>

namespace SST::Golem::Hybrid {

// Lifecycle metadata for the one retainable FP16 A window in a worker.
class PrefillInputCache {
public:
 using Key = std::array<uint64_t, 5>; // address, rows, columns, row stride, element stride
 static constexpr unsigned tiles = 32;
 static constexpr uint64_t tileBytes = 64 * 2;

 void begin(const Key& key, bool reuse) {
  assert(key[2] == tiles * 64 && key[4] == 2 && key[3] >= key[2] * key[4]);
  key_ = key;
  started_ = valid_ = captured_ = reuse ? full : 0;
 }

 void start(unsigned tile) {
  assert(tile < tiles);
  const auto bit = uint32_t{1} << tile;
  if (started_ & bit) return;
  started_ |= bit;
  valid_ |= bit;
 }

 void capture(unsigned tile) {
  assert(tile < tiles && (started_ & (uint32_t{1} << tile)));
  captured_ |= uint32_t{1} << tile;
 }

 bool complete() const { return (valid_ & captured_) == full; }
 uint32_t invalidated() const { return started_ & ~valid_; }

 void invalidate(uint64_t address, uint64_t rows, uint64_t cols, uint64_t rs, uint64_t cs,
                 uint64_t elem) {
  if (!valid_ || !rows || !cols) return;
  const auto rowBytes = (cols - 1) * cs + elem;
  const auto end = address + (rows - 1) * rs + rowBytes;
  const auto cachedBytes = key_[2] * key_[4];
  const auto cachedEnd = key_[0] + (key_[1] - 1) * key_[3] + cachedBytes;
  if (address >= cachedEnd || key_[0] >= end) return;
  if (rows > 1 && rs < rowBytes) {
   valid_ = 0;
   return;
  }

  auto cached = key_[0];
  for (uint64_t readRow = 0, writeRow = 0;
       readRow < key_[1] && writeRow < rows && valid_;) {
   const auto writeEnd = address + rowBytes;
   const auto readEnd = cached + cachedBytes;
   if (address < readEnd && cached < writeEnd) {
    const auto first = (std::max(address, cached) - cached) / tileBytes;
    const auto last = (std::min(writeEnd, readEnd) - cached - 1) / tileBytes;
    const auto mask = ((uint64_t{1} << (last + 1)) - 1) ^ ((uint64_t{1} << first) - 1);
    valid_ &= ~uint32_t(mask);
   }
   if (readEnd <= writeEnd) {
    ++readRow;
    cached += key_[3];
   } else {
    ++writeRow;
    address += rs;
   }
  }
 }

private:
 static constexpr uint32_t full = UINT32_MAX;
 Key key_{};
 uint32_t started_ = 0, valid_ = 0, captured_ = 0;
};

} // namespace SST::Golem::Hybrid
