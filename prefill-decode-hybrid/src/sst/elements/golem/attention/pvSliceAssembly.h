#pragma once
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <utility>

namespace SST { namespace Golem {
// Assemble directly in the existing PV input queue. No second payload queue or
// arithmetic is introduced. Queue entries become executable only at mask=ffff.
template<class Message, class Queue>
bool assemblePvRowSlice(const Message& slice, Queue& queue, unsigned elementBytes) {
    constexpr unsigned rows=4, cols=64, panels=4;
    if (slice.expectedRows!=rows || slice.pRowOffset%rows || slice.pRowOffset>=64 ||
        slice.scales.size()!=rows ||
        (elementBytes!=2 && elementBytes!=4) ||
        (elementBytes==2 ? slice.tensorPayload.size()!=rows*cols*panels*2 || !slice.payload.empty()
                         : slice.payload.size()!=rows*cols*panels || !slice.tensorPayload.empty()))
        return false;
    auto sameWindow=[&](const Message& m) {
        return m.jobId==slice.jobId && m.tag==slice.tag && m.ownerCore==slice.ownerCore &&
            m.groupQueryRowBegin==slice.groupQueryRowBegin && m.kvTileRows==slice.kvTileRows;
    };
    auto it=std::find_if(queue.begin(),queue.end(),sameWindow);
    if(it==queue.end()) {
        Message window=slice;
        window.expectedRows=64;window.pRowOffset=0;window.pRowSliceMask=0;
        window.scales.assign(64,0);
        if(elementBytes==2)window.tensorPayload.assign(64*cols*panels*2,0);
        else window.payload.assign(64*cols*panels,0);
        queue.push_back(std::move(window));it=std::prev(queue.end());
    }
    const uint16_t bit=uint16_t(1u<<(slice.pRowOffset/rows));
    if(it->pRowSliceMask&bit || it->expectedRows!=64 || it->headDim!=slice.headDim ||
        it->kvLength!=slice.kvLength || it->workerCore!=slice.workerCore) return false;
    for(unsigned panel=0;panel<panels;++panel) {
        const unsigned src=panel*rows*cols;
        const unsigned dst=(panel*64+slice.pRowOffset)*cols;
        if(elementBytes==2)
            std::copy_n(slice.tensorPayload.begin()+src*2,rows*cols*2,it->tensorPayload.begin()+dst*2);
        else std::copy_n(slice.payload.begin()+src,rows*cols,it->payload.begin()+dst);
    }
    std::copy(slice.scales.begin(),slice.scales.end(),it->scales.begin()+slice.pRowOffset);
    it->pRowSliceMask|=bit;
    it->pReadyCycle=std::max(it->pReadyCycle,slice.pReadyCycle);
    it->pvDispatchCycle=std::max(it->pvDispatchCycle,slice.pvDispatchCycle);
    it->pvReceiveCycle=std::max(it->pvReceiveCycle,slice.pvReceiveCycle);
    return true;
}
} }
