#pragma once
#include <sst/elements/golem/tileengine/tileEngine.h>
#include <array>
#include <algorithm>
#include <functional>
#include <stdexcept>
#include <vector>

namespace SST::Golem::Hybrid {

// Software mapping only: TU j owns output columns [64*j,64*j+64).
// Four B slots reuse the existing GM allocation. Each distinct B matrix
// crosses the existing programming port; inputs use the existing scatter.
// One operand bank and output context per TU remain live across K tiles.
class ParallelNGemv {
public:
    using Values=std::vector<double>;
    using Loaded=std::function<void(const Values&)>;
    using Input=std::function<void(uint32_t,Loaded)>;
    using Weight=std::function<void(uint32_t,uint32_t,uint32_t,Loaded)>;
    using Output=std::function<void(const Values&,std::function<void()>)>;
    explicit ParallelNGemv(TileEngineAPI* te):te_(te) {}
    bool active()const{return active_;}
    uint64_t launches()const{return launches_;} // logical N-tile x K-tile launches
    uint64_t groups()const{return groups_;}
    uint64_t launchMask()const{return launchMask_;}
    uint64_t completionMask()const{return completionMask_;}
    uint32_t maxTus()const{return ids_.size();}
    uint32_t slotHighWater()const{return highWater_;}
    void start(uint32_t tiles,uint32_t kTiles,Input input,Weight weight,Output output,
               std::function<void()> done,bool enablePrefetch=true) {
        if(active_ || !tiles || tiles>64 || !kTiles)throw std::runtime_error("invalid parallel N GEMV");
        ids_.resize(tiles);for(uint32_t j=0;j<tiles;++j)ids_[j]=j;
        kTiles_=kTiles;input_=std::move(input);weight_=std::move(weight);
        output_=std::move(output);done_=std::move(done);
        launches_=groups_=launchMask_=completionMask_=0;highWater_=0;active_=true;kt_=0;prefetchWeights_.clear();
        prefetchReady_=prefetchInputReady_=false;enablePrefetch_=enablePrefetch;beginK();
    }
    void tick(uint64_t cycle) {
        cycle_=cycle;if(!active_)return;
        if(stage_==Load) {
            if(!inputIssued_) {
                inputIssued_=true;input_(kt_,[this](const Values& a){
                    if(a.size()!=64)throw std::runtime_error("invalid parallel GEMV input");
                    inputValues_=a;inputReady_=true;
                });
            }
            for(uint32_t slot=0;slot<slots_.size();++slot) {
                auto& s=slots_[slot];
                if(!s.busy && next_<ids_.size()) {
                    s.busy=true;s.tile=next_++;const uint32_t tile=s.tile;
                    uint32_t live=0;for(auto& other:slots_)live+=other.busy;
                    highWater_=std::max(highWater_,live);
                    if(usePrefetch_){
                        if(!prefetchWeightReady_[tile])throw std::runtime_error("incomplete GEMV weight prefetch");
                        s.values=std::move(prefetchWeights_[tile]);s.ready=true;
                    }else weight_(tile,kt_,slot,[this,slot](const Values& b){
                        if(b.size()!=4096)throw std::runtime_error("invalid parallel GEMV weight");
                        slots_[slot].values=b;slots_[slot].ready=true;
                    });
                }
                if(s.ready && !s.pending) {
                    s.pending=true;
                    if(!te_->programGemmMatrixGroupClassBankAsync({s.tile},0,s.values,2,
                        AttentionClusterTrafficClass::ProjectionWeights,++tag_,cycle_,
                        [this,slot](bool ok,uint64_t){
                            check(ok);slots_[slot]=Slot{};++programmed_;
                        }))s.pending=false;
                }
            }
            if(inputReady_ && programmed_==ids_.size()){stage_=Scatter;usePrefetch_=false;}
        } else if(stage_==Scatter && !pending_) {
            Values inputs;inputs.reserve(ids_.size()*64);
            for(auto id:ids_){(void)id;inputs.insert(inputs.end(),inputValues_.begin(),inputValues_.end());}
            pending_=true;
            if(!te_->programGemmInputScatterBankAsync(ids_,0,inputs,2,
                AttentionClusterTrafficClass::ProjectionInputScatter,++tag_,cycle_,
                [this](bool ok,uint64_t){check(ok);pending_=false;stage_=Launch;}))pending_=false;
        } else if(stage_==Launch) {
            remaining_=ids_.size();
            if(te_->launchGemmArrayGroupActiveBank(ids_,0,kt_?1:0,64,cycle_,
                [this](uint32_t tu,uint64_t){
                    if(tu>=64)throw std::runtime_error("invalid TU completion ID");
                    completionMask_|=uint64_t(1)<<tu;
                    if(!--remaining_) {
                        if(kt_+1<kTiles_){if(enablePrefetch_)stage_=WaitPrefetch;else{++kt_;beginK();}}
                        else stage_=Drain;
                    }
                })) {
                for(auto tu:ids_)launchMask_|=uint64_t(1)<<tu;
                launches_+=ids_.size();++groups_;stage_=Computing;
                if(enablePrefetch_ && kt_+1<kTiles_)startPrefetch(kt_+1);
            } else remaining_=0;
        } else if(stage_==WaitPrefetch && prefetchReady_) {
            ++kt_;beginK();
        } else if(stage_==Drain && !pending_) {
            pending_=true;
            if(!te_->readGemmOutputGroupClassAsync(ids_,2,AttentionClusterTrafficClass::ProjectionOutput,
                ++tag_,cycle_,[this](bool ok,uint64_t,const Values& values){
                    check(ok);pending_=false;stage_=Writing;
                    output_(values,[this]{active_=false;done_();});
                }))pending_=false;
        }
    }
private:
    enum Stage {Load,Scatter,Launch,Computing,WaitPrefetch,Drain,Writing};
    struct Slot {bool busy=false,ready=false,pending=false;uint32_t tile=0;Values values;};
    static void check(bool ok){if(!ok)throw std::runtime_error("parallel GEMV TE command failed");}
    void beginK(){
        stage_=Load;inputIssued_=pending_=false;next_=programmed_=0;inputValues_.clear();
        if(prefetchReady_ && prefetchK_==kt_){
            inputValues_=std::move(prefetchInput_);inputIssued_=inputReady_=true;usePrefetch_=true;
            prefetchReady_=prefetchInputReady_=false;
        }else{inputReady_=false;usePrefetch_=false;}
    }
    void startPrefetch(uint32_t k){
        prefetchK_=k;prefetchNext_=prefetchCompleted_=prefetchInFlight_=0;
        prefetchSlotBusy_.fill(false);
        prefetchWeights_.assign(ids_.size(),Values{});prefetchWeightReady_.assign(ids_.size(),false);
        prefetchInputReady_=prefetchReady_=false;
        input_(k,[this](const Values& a){
            if(a.size()!=64)throw std::runtime_error("invalid prefetched GEMV input");
            prefetchInput_=a;prefetchInputReady_=true;checkPrefetchDone();
        });
        issuePrefetchWeights();
    }
    void issuePrefetchWeights(){
        for(uint32_t slot=0;slot<prefetchSlotBusy_.size() && prefetchNext_<ids_.size();++slot){
            if(prefetchSlotBusy_[slot])continue;
            prefetchSlotBusy_[slot]=true;const uint32_t tile=prefetchNext_++;
            ++prefetchInFlight_;
            weight_(tile,prefetchK_,slot,[this,slot,tile](const Values& b){
                if(b.size()!=4096)throw std::runtime_error("invalid prefetched GEMV weight");
                prefetchWeights_[tile]=b;prefetchWeightReady_[tile]=true;
                prefetchSlotBusy_[slot]=false;--prefetchInFlight_;++prefetchCompleted_;
                issuePrefetchWeights();checkPrefetchDone();
            });
        }
    }
    void checkPrefetchDone(){
        if(prefetchInputReady_ && prefetchCompleted_==ids_.size() && prefetchInFlight_==0)
            prefetchReady_=true;
    }
    TileEngineAPI*te_;
    std::array<Slot,4>slots_{};std::vector<uint32_t>ids_;Values inputValues_;
    Stage stage_=Load;bool active_=false,inputIssued_=false,inputReady_=false,pending_=false;
    uint32_t kt_=0,kTiles_=0,next_=0,programmed_=0,remaining_=0,highWater_=0;
    std::array<bool,4>prefetchSlotBusy_{};
    std::vector<Values>prefetchWeights_;
    std::vector<bool>prefetchWeightReady_;
    uint32_t prefetchK_=0,prefetchNext_=0,prefetchCompleted_=0,prefetchInFlight_=0;
    bool prefetchInputReady_=false,prefetchReady_=false,usePrefetch_=false;
    bool enablePrefetch_=true;
    Values prefetchInput_;
    uint64_t cycle_=0,tag_=0,launches_=0,groups_=0,launchMask_=0,completionMask_=0;
    Input input_;Weight weight_;Output output_;std::function<void()>done_;
};
}
