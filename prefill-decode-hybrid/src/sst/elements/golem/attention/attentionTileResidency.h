#ifndef SST_GOLEM_ATTENTION_TILE_RESIDENCY_H
#define SST_GOLEM_ATTENTION_TILE_RESIDENCY_H
#include <sst/elements/golem/attention/attentionCluster.h>

namespace SST { namespace Golem {
// Ownership/ACK metadata only. Score payload lives exclusively in existing LTCM.
// A cancelled lease remains occupied until accepted local writes have ACKed.
class AttentionTileResidency {
public:
    static constexpr uint32_t kSlots=16;
    static constexpr size_t kElementsPerSlot=16*64;
    static constexpr uint64_t kBytes=kSlots*kElementsPerSlot*sizeof(float);
    bool configure(uint64_t base) {
        for(const auto& s:slots_)if(s.valid)return false;
        base_=base;configured_=true;return true;
    }
    bool reserve(uint32_t slot,const AttentionClusterTag& tag,size_t n) {
        if(!configured_ || slot>=kSlots || !tag.generation || !n ||
           n>kElementsPerSlot || slots_[slot].valid)return false;
        auto& s=slots_[slot];s.valid=true;s.tag=tag;s.state.assign(n,0);return true;
    }
    bool reserved(uint32_t slot,const AttentionClusterTag& tag) const {
        return matches(slot,tag) && !slots_[slot].cancelled;
    }
    bool ready(uint32_t slot,const AttentionClusterTag& tag) const {
        return reserved(slot,tag) && slots_[slot].complete==slots_[slot].state.size();
    }
    uint64_t address(uint32_t slot,size_t offset=0) const {
        return base_+(uint64_t(slot)*kElementsPerSlot+offset)*sizeof(float);
    }
    bool occupied(uint32_t slot) const {return slot<kSlots && slots_[slot].valid;}
    bool canRead(uint32_t slot,const AttentionClusterTag& tag,size_t off,size_t n) const {
        if(!reserved(slot,tag) || !range(slots_[slot],off,n))return false;
        const auto& s=slots_[slot];
        return std::all_of(s.state.begin()+off,s.state.begin()+off+n,[](uint8_t v){return v==2;});
    }
    bool reserveRead(uint32_t slot,const AttentionClusterTag& tag,size_t off,size_t n) {
        if(!canRead(slot,tag,off,n))return false;
        ++slots_[slot].reads;return true;
    }
    bool finishRead(uint32_t slot,const AttentionClusterTag& tag) {
        if(!matches(slot,tag) || !slots_[slot].reads)return false;
        auto& s=slots_[slot];--s.reads;bool visible=!s.cancelled;
        if(s.cancelled && !s.pending && !s.reads)s={};
        return visible;
    }
    bool reserveWrite(uint32_t slot,const AttentionClusterTag& tag,size_t off,size_t n) {
        if(!reserved(slot,tag) || !range(slots_[slot],off,n))return false;
        auto& s=slots_[slot];
        for(size_t i=off;i<off+n;++i)if(s.state[i])return false;
        std::fill(s.state.begin()+off,s.state.begin()+off+n,1);s.pending+=n;return true;
    }
    bool finishWrite(uint32_t slot,const AttentionClusterTag& tag,size_t off,size_t n,bool ok) {
        if(!matches(slot,tag) || !range(slots_[slot],off,n))return false;
        auto& s=slots_[slot];
        for(size_t i=off;i<off+n;++i)if(s.state[i]!=1)return false;
        std::fill(s.state.begin()+off,s.state.begin()+off+n,ok?2:0);
        s.pending-=n;if(ok)s.complete+=n;
        const bool visible=ok && !s.cancelled;
        if(s.cancelled && !s.pending && !s.reads)s={};
        return visible;
    }
    bool release(uint32_t slot,const AttentionClusterTag& tag) {
        if(!reserved(slot,tag) || slots_[slot].pending || slots_[slot].reads)return false;
        slots_[slot]={};return true;
    }
    void cancelGeneration(uint64_t generation) {
        for(auto& s:slots_)if(s.valid && s.tag.generation==generation) {
            if(s.pending || s.reads)s.cancelled=true;else s={};
        }
    }
private:
    struct Slot {
        bool valid=false,cancelled=false;AttentionClusterTag tag{};
        std::vector<uint8_t> state;size_t pending=0,complete=0,reads=0;
    };
    bool matches(uint32_t slot,const AttentionClusterTag& tag) const {
        return slot<kSlots && slots_[slot].valid && slots_[slot].tag==tag;
    }
    static bool range(const Slot& s,size_t off,size_t n) {
        return n && off<=s.state.size() && n<=s.state.size()-off;
    }
    uint64_t base_=0;bool configured_=false;std::array<Slot,kSlots> slots_{};
};
} }
#endif
