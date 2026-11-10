#pragma once
#include <array>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
namespace SST { namespace Golem {
// Metadata only. Payload remains in the existing tile-major Gate GM panel.
// The caller publishes disjoint ranges only after their timed write ACKs.
class FfnTileReadiness {
public:
    void reset(size_t rows, unsigned tiles) {
        if (!rows || rows>64 || !tiles || tiles>16)
            throw std::invalid_argument("FFN readiness shape");
        tileElements_=rows*64;tiles_=tiles;acked_.fill(0);mask_=0;
    }
    uint16_t acknowledge(size_t offset,size_t count) {
        if (!tileElements_ || offset>tileElements_*tiles_ ||
            count>tileElements_*tiles_-offset)
            throw std::out_of_range("FFN write ACK range");
        const uint16_t before=mask_;
        while(count) {
            const unsigned tile=offset/tileElements_;
            const size_t n=std::min(count,tileElements_-offset%tileElements_);
            if(acked_[tile]+n>tileElements_)throw std::logic_error("FFN repeated write ACK");
            acked_[tile]+=n;
            if(acked_[tile]==tileElements_)mask_|=uint16_t(1u<<tile);
            offset+=n;count-=n;
        }
        return mask_ & ~before;
    }
    bool ready(unsigned tile) const {return tile<tiles_ && (mask_&(1u<<tile));}
    bool complete() const {return tiles_ && mask_==uint16_t((1u<<tiles_)-1);}
    uint16_t mask() const {return mask_;}
private:
    size_t tileElements_=0;unsigned tiles_=0;
    std::array<size_t,16> acked_{};uint16_t mask_=0;
};
} }
