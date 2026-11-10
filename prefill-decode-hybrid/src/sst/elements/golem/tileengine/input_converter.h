#ifndef SST_GOLEM_TE_INPUT_CONVERTER_H
#define SST_GOLEM_TE_INPUT_CONVERTER_H

#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <stdexcept>

namespace SST { namespace Golem {

// One worker-wide converter. Requests reference already-owned input/destination
// contexts, never copy payload into a new FIFO. Destination credit is reserved
// for the whole request until completion; downstream stalls retain that context.
// Waiting request metadata is bounded by the callers' existing admission limits.
class TEInputConverter {
    struct Request {
        size_t count, issued = 0, completed = 0;
        uint64_t submitted;
        std::function<bool()> valid;
        std::function<void(size_t,size_t)> convert;
        std::function<void()> done;
    };
    struct Beat { std::shared_ptr<Request> request; size_t begin, count; uint64_t ready; };
    std::deque<std::shared_ptr<Request>> waiting_;
    std::deque<Beat> flight_;
    uint64_t nextIssue_ = 0, lastStep_ = UINT64_MAX;
public:
    uint32_t lanes = 32, latency = 2, ii = 1, depth = 2;
    uint64_t elements = 0, batches = 0, laneSlots = 0, waitCycles = 0;
    uint64_t capacityStallCycles = 0, maxFlight = 0, requestHighWater = 0;
    void configure(uint32_t width, uint32_t delay, uint32_t interval, uint32_t capacity) {
        if (!width || !delay || !interval || !capacity || active())
            throw std::invalid_argument("invalid SFU input converter configuration");
        lanes=width; latency=delay; ii=interval; depth=capacity;
    }
    void submit(size_t count, uint64_t now, std::function<bool()> valid,
                std::function<void(size_t,size_t)> convert, std::function<void()> done) {
        if (!count) throw std::invalid_argument("empty SFU conversion request");
        auto r=std::make_shared<Request>(); r->count=count; r->submitted=now;
        r->valid=std::move(valid); r->convert=std::move(convert); r->done=std::move(done);
        waiting_.push_back(r);
        requestHighWater=std::max<uint64_t>(requestHighWater,waiting_.size());
    }
    bool active() const { return !waiting_.empty() || !flight_.empty(); }
    size_t pendingBeats() const { return flight_.size(); }
    // Called once per accelerator cycle. Retire first, then issue at most one
    // beat; round robin rotates after each successful beat, including tails.
    void step(uint64_t now) {
        if (lastStep_==now) return;
        lastStep_=now;
        while (!flight_.empty() && flight_.front().ready<=now) {
            auto b=std::move(flight_.front()); flight_.pop_front();
            auto r=b.request;
            if (!r->valid()) continue;
            r->convert(b.begin,b.count); r->completed+=b.count;
            if (r->completed==r->count) r->done();
        }
        while (!waiting_.empty() && !waiting_.front()->valid()) waiting_.pop_front();
        if (waiting_.empty()) return;
        if (flight_.size()>=depth) { ++capacityStallCycles; return; }
        if (now<nextIssue_) return;
        auto r=waiting_.front(); waiting_.pop_front();
        const size_t n=std::min<size_t>(lanes,r->count-r->issued), begin=r->issued;
        r->issued+=n; flight_.push_back({r,begin,n,now+latency});
        if (r->issued<r->count) waiting_.push_back(r);
        nextIssue_=now+ii; elements+=n; ++batches; laneSlots+=lanes;
        waitCycles+=now-r->submitted; r->submitted=now;
        maxFlight=std::max<uint64_t>(maxFlight,flight_.size());
    }
};

} }
#endif
