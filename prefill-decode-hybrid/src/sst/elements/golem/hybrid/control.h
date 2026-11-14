#ifndef GOLEM_HYBRID_CONTROL_H
#define GOLEM_HYBRID_CONTROL_H
#include <cstdint>
#include <stdexcept>
#include <vector>
namespace SST { namespace Golem { namespace Hybrid {
enum class Mode : uint64_t { Prefill=0, Decode=1 };
// Software state only. One manager owns four existing workers; no new MACs.
class Managers {
public:
 explicit Managers(uint32_t count):mode_(count,Mode::Prefill),busy_(count*4,false) {
  if(!count || count>16)throw std::invalid_argument("manager count must be 1..16");
 }
 uint32_t workers()const{return busy_.size();}
 uint32_t owner(uint32_t w)const{check(w);return w/4;}
 Mode mode(uint32_t w)const{return mode_.at(owner(w));}
 uint64_t generation()const{return generation_;}
 bool drained()const{for(uint32_t b:busy_)if(b)return false;return true;}
 void begin(uint32_t w,Mode requested,uint64_t generation,bool overlap=false){check(w);
  if(mode(w)!=requested || generation!=generation_ || (busy_[w]&&!overlap))throw std::logic_error("worker mode/generation/admission mismatch");++busy_[w];
 }
 void complete(uint32_t w,uint64_t generation){check(w);
  if(!busy_[w] || generation!=generation_)throw std::logic_error("stale/duplicate completion");--busy_[w];
 }
 // A manager may select a mode for its four workers. First version uses a
 // conservative global barrier even for an individual manager update.
 void switchManager(uint32_t manager,Mode requested,bool dmaDrained){
  if(manager>=mode_.size())throw std::out_of_range("manager");
  if(!drained() || !dmaDrained)throw std::logic_error("manager switch requires global drain");
  if(mode_[manager]==requested)throw std::logic_error("mode already selected");
  mode_[manager]=requested;++generation_;
 }
 // dmaDrained covers both reads and acknowledged writes, not just TU completion.
 void switchAll(Mode requested,bool dmaDrained){
  if(!drained() || !dmaDrained)throw std::logic_error("mode switch requires compute/SFU/DMA drain");
  bool allPrefill=true;for(auto m:mode_)allPrefill &= m==Mode::Prefill;
  if(requested!=Mode::Decode || !allPrefill)throw std::logic_error("single-request transition must be Prefill -> Decode");
  for(auto& m:mode_)m=requested;++generation_;
 }
private:
 void check(uint32_t w)const{if(w>=busy_.size())throw std::out_of_range("worker");}
 std::vector<Mode> mode_;std::vector<uint32_t>busy_;uint64_t generation_=0;
};
struct KVLayout {
 uint64_t kBase,vBase;uint32_t layers,heads,capacity,dim;
 uint64_t bytes()const{return uint64_t(layers)*heads*capacity*dim*2;}
 void validate()const{
  if(!layers||!heads||!capacity||!dim||dim%2)throw std::invalid_argument("KV shape");
  const uint64_t n=bytes();if(kBase+n<kBase||vBase+n<vBase||(kBase<vBase+n&&vBase<kBase+n))throw std::invalid_argument("KV region overlap/overflow");
 }
 uint64_t address(bool value,uint32_t layer,uint32_t head,uint32_t position)const{
  if(layer>=layers||head>=heads||position>=capacity)throw std::out_of_range("KV capacity/head/layer");
  return (value?vBase:kBase)+((uint64_t(layer)*heads+head)*capacity+position)*dim*2;
 }
};
}}}
#endif
