#ifndef SST_GOLEM_ATTENTION_ROW_DRAIN_H
#define SST_GOLEM_ATTENTION_ROW_DRAIN_H
#include <array>
#include <algorithm>
#include <cstddef>
#include <stdexcept>
namespace SST { namespace Golem {
// Metadata only over the existing tile payload. One write in flight; a row
// cannot be reused or published until its own write ACK. Bands may drain out of order.
class AttentionRowDrain {
    std::array<unsigned char,64> state{};
    size_t rows_=0,band_=0,first_=0,count_=0,acked_=0;
public:
    void configure(size_t rows,size_t band) {
        if(!rows||rows>64||!band||band>64)throw std::invalid_argument("row drain capacity");
        state.fill(0);rows_=rows;band_=band;first_=count_=acked_=0;
    }
    void ready(size_t row) {if(row>=rows_||state[row])throw std::logic_error("duplicate row ready");state[row]=1;}
    bool reserve(size_t& first,size_t& count) {
        if(count_)return false;
        for(size_t i=0;i<rows_;i+=band_) {
            const size_t n=std::min(band_,rows_-i);
            if(!std::all_of(state.begin()+i,state.begin()+i+n,[](auto x){return x==1;}))continue;
            std::fill(state.begin()+i,state.begin()+i+n,2);first=first_=i;count=count_=n;return true;
        }
        return false;
    }
    void cancel() {if(!count_)throw std::logic_error("no row write");std::fill(state.begin()+first_,state.begin()+first_+count_,1);count_=0;}
    void complete(size_t first,size_t count) {
        if(!count_||first!=first_||count!=count_)throw std::logic_error("wrong row write ACK");
        std::fill(state.begin()+first_,state.begin()+first_+count_,3);acked_+=count_;count_=0;
    }
    bool done()const{return rows_&&acked_==rows_&&!count_;}
};
} }
#endif
