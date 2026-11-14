#ifndef SST_GOLEM_ATTENTION_EXP_PREDICATION_H
#define SST_GOLEM_ATTENTION_EXP_PREDICATION_H
#include <algorithm>
#include <cstddef>
#include <cstdint>
namespace SST { namespace Golem {
// Causal keys are a contiguous prefix. Masked lanes are exact exp(-inf)=0,
// injected without a ROM read; the original reduction tree is preserved.
inline size_t attentionExpActiveLanes(uint64_t row,uint64_t keyBegin,
                                     uint64_t chunk,size_t count) {
    if(keyBegin>row || chunk>row-keyBegin)return 0;
    return size_t(std::min<uint64_t>(count,row-keyBegin-chunk+1));
}
} }
#endif
