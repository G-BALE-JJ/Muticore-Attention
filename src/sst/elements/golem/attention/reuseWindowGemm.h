#ifndef SST_GOLEM_REUSE_WINDOW_GEMM_H
#define SST_GOLEM_REUSE_WINDOW_GEMM_H
#include <sst/elements/golem/globalmemory/globalmemory.h>
#include <sst/elements/golem/tileengine/tileEngine.h>
#include <sst/elements/golem/fp16.h>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <vector>
namespace SST { namespace Golem {
// Four N tiles share an explicitly allocated GM input window. Each output
// remains in the arrays for an entire K chunk. Only chunk boundaries spill C,
// through timed GM ports. DMA/weight reads run independently of array compute.
// Transfer snapshots are bounded by their GM slots, not an extra hardware cache.
class ReuseWindowGemm {
public:
    static constexpr size_t privatePartialCapacity = 64 * 1024;
    enum class Semantics { Projection, AttentionQk, AttentionPv };
    using Values=std::vector<double>;
    using Loaded=std::function<void(bool,const Values&)>;
    using Input=std::function<void(uint32_t,Loaded)>;
    using Initial=std::function<void(uint32_t,Loaded)>;
    using Output=std::function<void(uint32_t,const Values&)>;
    using Acquire=std::function<bool()>;
    using Release=std::function<void()>;
    using InputReady=std::function<bool(uint32_t)>;
    using InputCaptured=std::function<void(uint32_t,bool)>;
    struct OperandTiming {
        uint32_t nt, kt;
        uint64_t demand, previousMacDone, aRead, bIssue, bWrite, bRead, launch;
    };
    using OperandTrace=std::function<void(const OperandTiming&)>;
    using Admission=std::function<bool(uint32_t,uint32_t)>;
    using Fetch=std::function<void(uint64_t,uint64_t,std::function<void(bool)>)>;
    using StageInput=std::function<bool(uint32_t,uint64_t,bool,std::function<bool()>,std::function<bool()>,
                                       std::function<void(uint64_t)>)>;
    ReuseWindowGemm(GlobalMemoryAPI* gm,TileEngineAPI* te):gm_(gm),te_(te) {}
    bool active() const {return active_;}
    uint32_t kWindow() const {return kWindow_;}
    uint64_t localReadBytes() const{return localRead_;}
    uint64_t localWriteBytes() const{return localWrite_;}
    uint64_t hbmReadBytes() const{return hbmRead_;}
    uint64_t windows() const{return windows_;}
    uint64_t launches() const{return launches_;}
    uint64_t firstLaunchCycle() const {return firstLaunchCycle_;}
    uint64_t inputReadyWait() const {return inputReadyWait_;}
    uint64_t stagedInputTiles() const {return stagedInputTiles_;}
    uint64_t legacyInputTiles() const {return legacyInputTiles_;}
    uint64_t prefetchRequests() const{return prefetchRequests_;}
    uint64_t prefetchHits() const{return prefetchHits_;}
    uint64_t cReadBytes() const{return cRead_;}
    uint64_t cWriteBytes() const{return cWrite_;}
    uint64_t drains() const{return drains_;}
    uint64_t restores() const{return restores_;}
    uint64_t groupLaunches() const{return groupLaunches_;}
    uint64_t groupOverlapCycles() const{return groupOverlap_;}
    uint64_t groupProgramCycles() const{return groupProgram_;}
    uint64_t groupComputeArrayCycles() const{return groupCompute_;}
    uint64_t transferOverlapCycles() const{return transferOverlap_;}
    bool computing() const {return remaining_[0] || remaining_[1];}
    bool transferring() const {for(const auto& s:slots_)if(s.valid && (s.dma || s.reading || s.pending))return true;
        for(const auto& s:inputSlots_)if(s.valid && !s.ready)return true;return inputReading_ || inputPending_;}
    uint64_t leaseWaitCycles() const {return leaseWait_;}
    uint64_t inputParks() const {return inputParks_;}
    uint64_t inputReadyWaitCycles() const {return inputReadyWait_;}
    bool dispatchReady() const {
        if(!active_ || pending_ || cycle_<cReadyCycle_)return false;
        if(inputAvailable_ && !inputAvailable_(kBase_+k_))return false;
        const auto& b=slots_[currentSequence()%slotCount_];
        if(!b.ready || b.seq!=currentSequence())return false;
        if(!(inputPrefetch_?inputSlots_[preparedSeq_%2].ready:inputReady_))return false;
        return !admission_ || admission_(kBase_,kCount_);
    }
    void trace(uint32_t core,uint32_t epoch,uint32_t stage,const char* name) const {
        if(waitDiagnosis_){
            std::printf("[GEMM_WAIT_DIAG] core=%u task=%u stage=%u acquire_dma_or_forward=%llu acquire_local_ack=%llu acquire_local_not_inflight=%llu acquire_slot_mismatch=%llu acquire_ready_transition=%llu matrix_ack=%llu matrix_array_busy=%llu matrix_lease_or_preparation=%llu matrix_retry_or_transition=%llu\n",
                core,epoch,stage,(unsigned long long)acquireReasons_[0],(unsigned long long)acquireReasons_[1],
                (unsigned long long)acquireReasons_[2],(unsigned long long)acquireReasons_[3],(unsigned long long)acquireReasons_[4],
                (unsigned long long)matrixReasons_[0],(unsigned long long)matrixReasons_[1],
                (unsigned long long)matrixReasons_[2],(unsigned long long)matrixReasons_[3]);
        }
        std::printf("[GEMM_TU_SCHEDULE] core=%u epoch=%u stage=%u operator=%s enabled=%u preparation_wait=%llu admission_wait=%llu held_idle=%llu retained_input_wait=%llu parks=%llu\n",
            core,epoch,stage,name,boundaryLease_?1u:0u,(unsigned long long)preparationWait_,
            (unsigned long long)admissionWait_,(unsigned long long)heldIdle_,
            (unsigned long long)retainedInputWait_,(unsigned long long)inputParks_);
        if(operandTrace_){
            std::printf("[PREFILL_DOWN_C] worker=%u task=%u private_read=%llu private_write=%llu\n",
                core,epoch,(unsigned long long)privateCRead_,(unsigned long long)privateCWrite_);
        }
        uint32_t inputLive=0;for(const auto& s:inputSlots_)if(s.valid)++inputLive;
        uint32_t weightLive=0;for(const auto& s:slots_)if(s.valid)++weightLive;
        std::printf("[GEMM_WINDOW_BRIDGE] core=%u epoch=%u stage=%u operator=%s enabled=%u slots=%u seam_prefetches=%llu live_at_finish=%u capacity_added=0\n",
            core,epoch,stage,name,bridgeWeights_?1u:0u,slotCount_,(unsigned long long)bridgePrefetches_,weightLive);
        std::printf("[GEMM_A_PIPELINE] core=%u epoch=%u stage=%u operator=%s enabled=%u entries=2 high_water=%llu ready_hits=%llu live_at_finish=%u\n",
            core,epoch,stage,name,inputPrefetch_?1u:0u,(unsigned long long)inputHighWater_,
            (unsigned long long)inputHits_,inputLive);
        std::printf("[GEMM_A_PINNED_WINDOW] core=%u epoch=%u stage=%u operator=%s enabled=%u pinned_bytes=%llu reuse_windows=%llu saved_input_bytes=%llu capacity_added=0\n",
            core,epoch,stage,name,pinFirstA_?1u:0u,
            (unsigned long long)(pinFirstA_?aWindowBytes_:0),
            (unsigned long long)pinnedAReuses_,(unsigned long long)(pinnedAReuses_*aWindowBytes_));
        std::printf("[GEMM_WINDOW_FLOW] core=%u epoch=%u stage=%u operator=%s groups=%u early_a=%u output_overlap=%u gm_lookahead=%u a_first=%u demand_order=%u b_head_bypass_admissions=%llu b_head_bypass_cycles=%llu b_gm_deferred=%llu active_cycles=%llu wait_b_dma=%llu wait_b_gm=%llu wait_a=%llu wait_array=%llu wait_output=%llu output_pending=%llu output_compute_overlap=%llu phase_load=%llu phase_restore=%llu phase_acquire=%llu phase_matrix=%llu phase_scatter=%llu phase_launch=%llu phase_drain=%llu phase_output=%llu phase_finish=%llu\n",
            core,epoch,stage,name,groups_,earlyA_?1:0,detachOutput_?1:0,gmLookahead_,aFirst_?1:0,
            demandOrder_?1u:0u,(unsigned long long)headBypassAdmissions_,(unsigned long long)headBypassCycles_,
            (unsigned long long)gmDeferred_,
            (unsigned long long)activeCycles_,(unsigned long long)waitDma_,(unsigned long long)waitGm_,
            (unsigned long long)waitA_,(unsigned long long)waitArray_,(unsigned long long)waitOutput_,
            (unsigned long long)outputPendingCycles_,(unsigned long long)outputComputeOverlap_,
            (unsigned long long)phases_[0],(unsigned long long)phases_[1],(unsigned long long)phases_[2],
            (unsigned long long)phases_[3],(unsigned long long)phases_[4],(unsigned long long)phases_[5],
            (unsigned long long)phases_[6],(unsigned long long)phases_[7],(unsigned long long)phases_[8]);
    }
    void start(uint32_t rows,uint32_t kTiles,std::vector<uint32_t> tiles,
               uint64_t aScratch,uint64_t bScratch,uint64_t cScratch,
               Input input,std::function<uint64_t(uint32_t,uint32_t)> weight,
               Output output,std::function<void(bool)> done,Initial initial={},
               std::function<uint64_t(uint32_t)> inputAddress={},bool independentOutput=false,Fetch fetch={},
               Acquire acquire={},Release release={},uint32_t gmLookaheadOverride=0,bool demandOrder=false,
               InputReady inputReady={},bool boundaryLease=false,Admission admission={},Semantics semantics=Semantics::Projection,uint32_t finalBytes=2,
               bool mappedScratch=false,InputCaptured inputCaptured={},bool streamScratch=false,
               StageInput stageInput={},Release releaseInput={},bool consumeKWindow=false,
               OperandTrace operandTrace={},bool privatePartialC=false,size_t reservedPrivateTiles=0) {
        if(finalBytes!=2&&finalBytes!=4)throw std::invalid_argument("GEMM final width");finalBytes_=finalBytes;
        semantics_=semantics;
        rows_=rows;kTiles_=kTiles;tiles_=std::move(tiles);aBase_=aScratch;bBase_=bScratch;cBase_=cScratch;
        input_=std::move(input);weight_=std::move(weight);output_=std::move(output);
        done_=std::move(done);initial_=std::move(initial);
        inputAddress_=std::move(inputAddress);
        fetch_=std::move(fetch);acquire_=std::move(acquire);release_=std::move(release);leaseHeld_=false;leaseWait_=0;
        inputAvailable_=std::move(inputReady);inputCaptured_=std::move(inputCaptured);
        streamScratch_=streamScratch && !inputAddress_;
        stageInput_=std::move(stageInput);
        releaseInput_=std::move(releaseInput);
        consumeKWindow_=consumeKWindow;
        operandTrace_=std::move(operandTrace);
        operandDemand_=previousMacDone_=inputReadCycle_=0;
        stagedInputTiles_=legacyInputTiles_=0;
        fillingA_=writingA_=false;
        fillA_.clear();
        parkedC_=false;inputParks_=inputReadyWait_=firstLaunchCycle_=0;
        boundaryLease_=boundaryLease;admission_=std::move(admission);
        preparationWait_=admissionWait_=heldIdle_=retainedInputWait_=0;
        kWindow_=option("GOLEM_REUSE_WINDOW_K_TILES",32,1,32);
        bridgeWeights_=kTiles_<=kWindow_ && option("GOLEM_REUSE_WINDOW_B_WINDOW_BRIDGE",0,0,1);
        slotCount_=option("GOLEM_REUSE_WINDOW_PREFETCH_SLOTS",4,1,4);
        gmLookahead_=std::min(slotCount_,gmLookaheadOverride?gmLookaheadOverride:option("GOLEM_REUSE_WINDOW_GM_LOOKAHEAD",4,1,4));
        aFirst_=option("GOLEM_REUSE_WINDOW_A_FIRST",0,0,1);
        inputPrefetch_=option("GOLEM_REUSE_WINDOW_A_PREFETCH",0,0,1);
        // The complete A window already occupies its explicitly allocated GM
        // scratch for the entire task. Reuse it across N windows only when K
        // fits in that window; no snapshot, capacity or operand bank is added.
        retainA_=!inputAddress_ && kTiles_<=kWindow_ && option("GOLEM_REUSE_WINDOW_RETAIN_A",0,0,1);
        aWindowBytes_=uint64_t(std::min(kWindow_,kTiles_))*rows_*128;
        // Keep the first K window in the original A region. Other K windows
        // stream through the otherwise unused gap before B. Both allocations
        // use existing LTCM and must fit without touching B/C or residency.
        pinFirstA_=semantics_==Semantics::Projection && !inputAddress_ && !consumeKWindow_ &&
            kTiles_>kWindow_ && tiles_.size()>4 &&
            (mappedScratch || (bBase_>=aBase_ && aWindowBytes_<=(bBase_-aBase_)/2)) &&
            option("GOLEM_REUSE_WINDOW_PIN_FIRST_A_WINDOW",0,0,1);
        firstAReady_=false;pinnedAReuses_=0;
        aWindowLoaded_=false;
        inputSlots_={};inputHighWater_=inputHits_=0;
        gmDeferred_=0;
        demandOrder_=demandOrder;
        headBypassAdmissions_=headBypassCycles_=0;
        // Experimental software-only scheduling, restricted to the accepted
        // full-K FFN producer/Down shapes. Other projections retain defaults.
        const bool ffnSchedule=semantics_==Semantics::Projection && rows==64 &&
            ((kTiles==32 && tiles_.size()==8) || (kTiles==128 && tiles_.size()==32));
        scatterDelay_=0;secondGroupReady_=0;
        if(ffnSchedule){
            if(option("GOLEM_FFN_A_FIRST",0,0,1))aFirst_=true;
            if(option("GOLEM_FFN_DEMAND_B",0,0,1)){demandOrder_=true;gmLookahead_=1;}
            scatterDelay_=option("GOLEM_FFN_SECOND_GROUP_DELAY",0,0,64);
        }
        groups_=rows_>32?option("GOLEM_REUSE_WINDOW_ARRAY_GROUPS",2,1,2):1;
        scatterWave_=rows_>32 && option("GOLEM_REUSE_WINDOW_SCATTER_WAVE",0,0,1);
        if(scatterWave_)groups_=2;
        earlyA_=option("GOLEM_REUSE_WINDOW_EARLY_A",0,0,1);
        lateLease_=option("GOLEM_REUSE_WINDOW_LATE_LEASE",0,0,1);
        if(boundaryLease_){lateLease_=true;earlyA_=true;}
        // A detached consumer owns its output snapshot. Initial-C callbacks
        // may share the parent's writer state, so those remain synchronized.
        detachOutput_=independentOutput && !initial_ && option("GOLEM_REUSE_WINDOW_OUTPUT_OVERLAP",0,0,1);
        arrays_.resize(rows);for(uint32_t i=0;i<rows;++i)arrays_[i]=i;
        const uint64_t aBytes=aWindowBytes_*(pinFirstA_?2:1);
        const uint64_t bBytes=slotCount_*8192;
        const auto cTiles=consumeKWindow_?tiles_.size():std::min<size_t>(4,tiles_.size());
        if(reservedPrivateTiles && (reservedPrivateTiles>=cTiles ||
                                   reservedPrivateTiles*rows_*256>privatePartialCapacity))
            throw std::invalid_argument("Invalid reserved private C size");
        const uint64_t cBytes=(cTiles-reservedPrivateTiles)*rows_*256;
        auto fits=[this,mappedScratch](uint64_t addr,uint64_t bytes){
            if (mappedScratch) return gm_->localRangeValid(addr, bytes);
            return gm_->getSize() >= 64 && addr >= gm_->getBaseAddr() &&
                addr-gm_->getBaseAddr()<=gm_->getSize()-64 &&
                bytes<=gm_->getSize()-64-(addr-gm_->getBaseAddr());
        };
        auto overlaps=[](uint64_t a,uint64_t x,uint64_t b,uint64_t y){return a<b+y && b<a+x;};
        if(!rows || rows>64 || !kTiles || tiles_.empty() || !fits(aBase_,aBytes) || !fits(bBase_,bBytes) ||
           !fits(cBase_,cBytes) || overlaps(aBase_,aBytes,bBase_,bBytes) || overlaps(aBase_,aBytes,cBase_,cBytes) ||
           overlaps(bBase_,bBytes,cBase_,cBytes)) {done_(false);return;}
        preferPrivateC_=privatePartialC && !reservedPrivateTiles;
        privateCTiles_=reservedPrivateTiles;
        compactPrivateC_=reservedPrivateTiles!=0;
        privateCRead_=privateCWrite_=continuationReadyCycle_=0;
        active_=true;pending_=false;outputWaiting_=false;nBase_=kBase_=n_=k_=0;cReadyCycle_=0;
        localRead_=localWrite_=hbmRead_=windows_=launches_=0;
        prefetchRequests_=prefetchHits_=cRead_=cWrite_=drains_=restores_=0;
        bridgePrefetches_=0;
        groupLaunches_=groupOverlap_=transferOverlap_=groupProgram_=groupCompute_=0;remaining_.fill(0);
        activeCycles_=waitDma_=waitGm_=waitA_=waitArray_=waitOutput_=0;
        outputPendingCycles_=outputComputeOverlap_=0;phases_.fill(0);phase_=0;outputAdvanced_=false;
        waitDiagnosis_=option("GOLEM_GEMM_WAIT_DIAG",0,0,1)!=0;
        acquireReasons_.fill(0);matrixReasons_.fill(0);
        inputReading_=inputPending_=inputReady_=false;
        schedule([this]{beginWindow();});
    }
    void tick(uint64_t cycle) {
        cycle_=cycle;if(!active_)return;
        ++activeCycles_;++phases_[phase_];
        // Observe state at the same boundary as phase accounting. No callback,
        // queue mutation, request submission or scheduling change is permitted.
        if(waitDiagnosis_ && phase_==2){
            const auto& s=slots_[currentSequence()%slotCount_];
            const size_t reason=(!s.valid || s.seq!=currentSequence())?3:
                s.ready?4:s.dma?0:s.pending?1:2;
            ++acquireReasons_[reason];
        }
        if(waitDiagnosis_ && phase_==3){
            const size_t reason=pending_?0:
                ((acquire_ && !leaseHeld_)?2:
                 ((remaining_[group_] || (scatterWave_ && remaining_[1]))?1:3));
            ++matrixReasons_[reason];
        }
        if(leaseHeld_ && !computing())++heldIdle_;
        if(outputWaiting_){++outputPendingCycles_;if(remaining_[0] || remaining_[1])++outputComputeOverlap_;}
        if(remaining_[0] && remaining_[1])++groupOverlap_;
        bool transfer=false;
        if(aFirst_)pumpInput();
        if(!active_)return;
        bool bypass=false;
        const uint32_t current=currentSequence();
        for(uint32_t order=0;order<slotCount_ && active_;++order){
            // Keep the same slots, reads and port capacity. Submit the oldest
            // consuming sequence first instead of privileging low slot IDs.
            const uint32_t i=demandOrder_?(current+order)%slotCount_:order;
            auto& s=slots_[i];if(s.valid && (s.dma || s.reading || s.pending))transfer=true;
            // HBM prefetch retains all its existing slots. Only the local GM
            // snapshot reads are bounded by distance from the consuming tile,
            // so speculative B traffic cannot monopolize the single GM port.
            if(s.valid && s.reading && s.seq>=current+gmLookahead_){++gmDeferred_;continue;}
            const auto& head=slots_[current%slotCount_];
            const bool headNeedsRead=head.valid && head.seq==current && head.reading && !head.pending;
            const bool admitted=pumpWeight(i);
            if(admitted && headNeedsRead && i!=current%slotCount_){++headBypassAdmissions_;bypass=true;}
            // A rejected demand request must not be bypassed by speculation.
            if(demandOrder_ && i==current%slotCount_ && headNeedsRead && !admitted)break;
        }
        if(bypass)++headBypassCycles_;
        if(!active_)return;
        if(fillingA_){
            if(stageInput_)pumpStagedInput();
            else pumpScratchA();
        }
        if(!aFirst_)pumpInput();
        if(!active_)return;
        if((remaining_[0] || remaining_[1]) && transfer)++transferOverlap_;
        if(next_ && !pending_ && cycle_>=continuationReadyCycle_){
            continuationReadyCycle_=0;
            auto f=std::move(next_);next_={};f();
        }
    }
    void resumeOutput(){
        if(!outputWaiting_)return;outputWaiting_=false;
        // Detached output released its snapshot before advancing. result_ can
        // now hold the next tile's restored C; its ACK must not clear that C.
        if(!outputAdvanced_){result_.clear();advanceN();}
    }
    void delayUntil(uint64_t cycle){cReadyCycle_=std::max(cReadyCycle_,cycle);}
private:
    struct WeightSlot {
        bool valid=false,dma=false,reading=false,pending=false,ready=false;
        uint32_t seq=0;
        size_t offset=0;
        uint64_t issueCycle=0,writeCycle=0,readCycle=0;
        std::vector<uint8_t> bytes;
    };
    struct InputSlot {bool valid=false,pending=false,ready=false;uint32_t seq=0;size_t offset=0;
        uint64_t address=0,readCycle=0;std::vector<uint8_t> bytes;Values values;};
    static uint32_t option(const char* name,uint32_t fallback,uint32_t lo,uint32_t hi){
        const char* s=std::getenv(name);if(!s)return fallback;char* end=nullptr;auto v=std::strtoul(s,&end,10);
        if(!*s || *end || v<lo || v>hi)throw std::invalid_argument(name);return v;
    }
    void schedule(std::function<void()> f){next_=std::move(f);}
    void finish(bool ok){
        // More than one timed request may already be in flight when one ACK
        // fails. Complete the owner once and ignore subsequent failure ACKs.
        if(!active_)return;
        if(privateCTiles_){
            te_->endProjectionPartialBuffer();
            privateCTiles_=0;
        }
        active_=false;next_={};pending_=false;auto f=std::move(done_);if(f)f(ok);
    }
    static std::vector<uint8_t> pack(const Values& values,uint32_t bytes){
        std::vector<uint8_t> raw(values.size()*bytes);for(size_t i=0;i<values.size();++i){
            if(bytes==2){uint16_t h=golem_float_to_fp16(static_cast<float>(values[i]));std::memcpy(raw.data()+i*2,&h,2);}
            else{float v=values[i];std::memcpy(raw.data()+i*4,&v,4);}}return raw;
    }
    static Values unpack(const std::vector<uint8_t>& raw,uint32_t bytes){
        Values v(raw.size()/bytes);for(size_t i=0;i<v.size();++i){if(bytes==2){uint16_t h;std::memcpy(&h,raw.data()+i*2,2);v[i]=golem_fp16_to_float(h);}
            else{float f;std::memcpy(&f,raw.data()+i*4,4);v[i]=f;}}return v;
    }
    void readPartialC(std::function<void(const std::vector<uint8_t>&)> cb){
        const size_t bytes=size_t(rows_)*256;
        const uint64_t offset=uint64_t(n_)*bytes;
        cRead_+=bytes;
        if(n_<privateCTiles_){
            if(!te_->readProjectionPartial(offset,bytes,cycle_,io_,continuationReadyCycle_)){
                finish(false);
                return;
            }
            privateCRead_+=bytes;
            schedule([this,cb=std::move(cb)]{auto data=std::move(io_);cb(data);});
            return;
        }
        ioAddr_=cBase_+offset-(compactPrivateC_?privateCTiles_*bytes:0);io_.assign(bytes,0);offset_=0;
        readDone_=std::move(cb);schedule([this]{readChunk();});
    }
    void readChunk(){
        size_t len=std::min(gm_->localMaxRequestBytes(),io_.size()-offset_);pending_=true;
        const uint64_t tag=++tag_ | (operandTrace_?GlobalMemoryAPI::DownPartialReadTrace:0);
        if(!gm_->localReadAsync(ioAddr_+offset_,len,LocalMemoryClient::RoCC,tag,
            [this,len](bool ok,uint64_t,const std::vector<uint8_t>& b){pending_=false;
                if(!ok || b.size()!=len){finish(false);return;}std::copy(b.begin(),b.end(),io_.begin()+offset_);
                offset_+=len;localRead_+=len;if(offset_<io_.size())schedule([this]{readChunk();});
                else{auto cb=std::move(readDone_);auto b=std::move(io_);cb(b);}})){
            pending_=false;schedule([this]{readChunk();});}
    }
    void writePartialC(std::vector<uint8_t> bytes,std::function<void()> cb){
        if(preferPrivateC_){
            // Make the claim after the drain callback has exited. If the
            // existing SRAM is in use, leave all C tiles in LTCM.
            preferPrivateC_=false;
            schedule([this,bytes=std::move(bytes),cb=std::move(cb)]() mutable {
                const auto tiles=std::min<size_t>(nCount_,privatePartialCapacity/bytes.size());
                if(tiles && te_->beginProjectionPartialBuffer(tiles*bytes.size()))
                    privateCTiles_=tiles;
                writePartialC(std::move(bytes),std::move(cb));
            });
            return;
        }
        const uint64_t offset=uint64_t(n_)*bytes.size();
        cWrite_+=bytes.size();
        if(n_<privateCTiles_){
            if(!te_->writeProjectionPartial(offset,bytes,cycle_,continuationReadyCycle_)){
                finish(false);
                return;
            }
            privateCWrite_+=bytes.size();
            schedule(std::move(cb));
            return;
        }
        const auto sharedOffset=offset-(compactPrivateC_?privateCTiles_*bytes.size():0);
        write(cBase_+sharedOffset,std::move(bytes),std::move(cb));
    }
    void write(uint64_t addr,std::vector<uint8_t> bytes,std::function<void()> cb){
        ioAddr_=addr;io_=std::move(bytes);offset_=0;writeDone_=std::move(cb);schedule([this]{writeChunk();});
    }
    void writeChunk(){
        size_t len=std::min(gm_->localMaxRequestBytes(),io_.size()-offset_);
        std::vector<uint8_t> b(io_.begin()+offset_,io_.begin()+offset_+len);pending_=true;
        if(!gm_->localWriteAsync(ioAddr_+offset_,b,LocalMemoryClient::RoCC,++tag_,[this,len](bool ok,uint64_t){
            pending_=false;if(!ok){finish(false);return;}offset_+=len;localWrite_+=len;
            if(offset_<io_.size())schedule([this]{writeChunk();});else{io_.clear();auto cb=std::move(writeDone_);cb();}})){
            pending_=false;schedule([this]{writeChunk();});}
    }
    void beginWindow(){
        if(outputWaiting_){phase_=7;++waitOutput_;schedule([this]{beginWindow();});return;}
        phase_=0;
        ++windows_;
        nCount_=consumeKWindow_?tiles_.size():std::min<size_t>(4,tiles_.size()-nBase_);
        kCount_=std::min(kWindow_,kTiles_-kBase_);
        n_=k_=loadedA_=0;preparedSeq_=~uint32_t(0);
        if(!bridgeWeights_ || !nBase_){nextPrefetch_=0;for(auto& slot:slots_)slot=WeightSlot{};}
        const bool pinnedReady=pinFirstA_ && kBase_==0 && firstAReady_;
        if(pinnedReady)++pinnedAReuses_;
        const bool existingA=inputAddress_ || (retainA_ && aWindowLoaded_) || pinnedReady;
        fillingA_=streamScratch_ && !existingA;
        if(fillingA_){
            fillAOffset_=0;
            submittedA_=0;
            legacyA_=false;
            if(stageInput_)stagedAddresses().fill(0);
        }
        fillPrefetch();schedule((existingA || fillingA_)?
            std::function<void()>([this]{restoreC();}):std::function<void()>([this]{loadA();}));
    }
    void fillPrefetch(){
        while(nextPrefetch_<sequenceLimit()){uint32_t index=nextPrefetch_%slotCount_;auto& s=slots_[index];if(s.valid)return;
            s=WeightSlot{};s.valid=true;s.dma=true;s.seq=nextPrefetch_++;s.bytes.resize(8192);
            if(bridgeWeights_ && s.seq>=(nBase_+nCount_)*kCount_)++bridgePrefetches_;
            uint32_t n=s.seq/kCount_,k=s.seq%kCount_;if(!fetch_)hbmRead_+=8192;++prefetchRequests_;
            const uint64_t source=weight_(tiles_[bridgeWeights_?n:nBase_+n],kBase_+k),destination=bBase_+uint64_t(index)*8192;
            if(operandTrace_)s.issueCycle=cycle_;
            const auto done=[this,index](bool ok){
                if(!ok){finish(false);return;}
                auto& slot=slots_[index];
                slot.dma=false;
                slot.reading=true;
                if(operandTrace_)slot.writeCycle=cycle_;
            };
            if(fetch_)fetch_(source,destination,done);
            else gm_->dma_read_from_host_to_globalmem(source,8192,destination,done);
        }
    }
    bool pumpWeight(uint32_t index){auto& s=slots_[index];if(!s.valid || !s.reading || s.pending)return false;
        const size_t len=std::min(gm_->localMaxRequestBytes(),8192-s.offset);s.pending=true;
        const uint64_t tag=++tag_ | (operandTrace_?GlobalMemoryAPI::DownWeightReadTrace:0);
        const bool accepted=gm_->localReadAsync(bBase_+uint64_t(index)*8192+s.offset,len,LocalMemoryClient::RoCC,tag,
            [this,index,len](bool ok,uint64_t,const std::vector<uint8_t>& b){auto& s=slots_[index];s.pending=false;
                if(!ok || b.size()!=len){finish(false);return;}std::copy(b.begin(),b.end(),s.bytes.begin()+s.offset);
                s.offset+=len;localRead_+=len;
                if(s.offset==8192){
                    s.reading=false;s.ready=true;
                    if(operandTrace_)s.readCycle=cycle_;
                }});
        if(!accepted)s.pending=false;
        return accepted;
    }
    void loadA(){phase_=0;pending_=true;input_(kBase_+loadedA_,[this](bool ok,const Values& a){pending_=false;
        if(!ok || a.size()!=rows_*64){finish(false);return;}
        write(aStorageBase()+uint64_t(loadedA_)*rows_*128,pack(a,2),[this]{
            if(++loadedA_<kCount_)schedule([this]{loadA();});else{
                aWindowLoaded_=true;if(pinFirstA_ && kBase_==0)firstAReady_=true;
                schedule([this]{restoreC();});}});});
    }
    bool inputTileReady(uint32_t k) const {
        return (!fillingA_ || k<loadedA_) && (!inputAvailable_ || inputAvailable_(kBase_+k));
    }
    void completeStagedInput(uint32_t tile,uint64_t address){
        stagedAddresses()[tile]=address;
        while(loadedA_<kCount_ && stagedAddresses()[loadedA_])++loadedA_;
        if(loadedA_==kCount_)finishScratchA();
    }
    void pumpStagedInput(){
        if(legacyA_){pumpScratchA();return;}
        while(submittedA_<std::min(kCount_,k_+2)){
            const uint32_t tile=submittedA_;
            if(inputAvailable_ && !inputAvailable_(kBase_+tile))return;
            const auto destination=aStorageBase()+uint64_t(tile)*rows_*128;
            ++submittedA_;
            if(stageInput_(kBase_+tile,destination,tile==loadedA_,[this,tile]{return tile<=k_;},
                [this,tile]{return tile && !stagedAddresses()[tile-1];},
                [this,tile](uint64_t address){completeStagedInput(tile,address);})){
                ++stagedInputTiles_;
                continue;
            }
            --submittedA_;
            if(tile!=loadedA_)return;
            legacyA_=true;
            ++legacyInputTiles_;
            pumpScratchA();
            return;
        }
    }
    void finishScratchA(){
        fillingA_=false;
        aWindowLoaded_=true;
        if(pinFirstA_ && kBase_==0)firstAReady_=true;
    }
    void pumpScratchA() {
        if(writingA_)return;
        if(fillA_.empty()){
            if(loadedA_>k_+1 || (inputAvailable_ && !inputAvailable_(kBase_+loadedA_)))return;
            writingA_=true;
            input_(kBase_+loadedA_,[this](bool ok,const Values& values){
                writingA_=false;
                if(!ok || values.size()!=rows_*64){finish(false);return;}
                fillA_=pack(values,2);
            });
            return;
        }
        const size_t len=std::min(gm_->localMaxRequestBytes(),fillA_.size()-fillAOffset_);
        const auto address=aStorageBase()+uint64_t(loadedA_)*rows_*128+fillAOffset_;
        std::vector<uint8_t> bytes(fillA_.begin()+fillAOffset_,fillA_.begin()+fillAOffset_+len);
        writingA_=gm_->localWriteAsync(address,bytes,LocalMemoryClient::RoCC,++tag_,
            [this,len](bool ok,uint64_t){
                writingA_=false;
                if(!ok){finish(false);return;}
                fillAOffset_+=len;
                localWrite_+=len;
                if(fillAOffset_!=fillA_.size())return;
                fillA_.clear();
                fillAOffset_=0;
                if(stageInput_){
                    const uint32_t tile=submittedA_++;
                    legacyA_=false;
                    completeStagedInput(tile,aStorageBase()+uint64_t(tile)*rows_*128);
                }else if(++loadedA_==kCount_)finishScratchA();
            });
    }
    bool acquireArrays(){
        // Do not reserve the physical C context while the producer's GM
        // write is unacknowledged. All input snapshots obey the same gate.
        if(!inputTileReady(k_)){++inputReadyWait_;return false;}
        if(acquire_ && !leaseHeld_){
            if(earlyA_)prepareInput(n_*kCount_+k_);
            if(boundaryLease_){
                const auto& b=slots_[currentSequence()%slotCount_];
                const bool aReady=inputPrefetch_?inputSlots_[preparedSeq_%2].ready:inputReady_;
                if(!b.ready || b.seq!=currentSequence() || !aReady || cycle_<cReadyCycle_){
                    ++preparationWait_;return false;
                }
                if(admission_ && !admission_(kBase_,kCount_)){++admissionWait_;return false;}
            }
            if(!acquire_()){++leaseWait_;return false;}
            leaseHeld_=true;
        }
        return true;
    }
    void restoreC(){
        phase_=1;
        // C/A/B reads do not touch the physical array context. Do them before
        // leasing it; programC/programB are the first destructive operations.
        if(lateLease_ && acquire_ && earlyA_)prepareInput(n_*kCount_+k_);
        if(!lateLease_ && !acquireArrays()){schedule([this]{restoreC();});return;}
        if(remaining_[0] || remaining_[1]){++waitArray_;schedule([this]{restoreC();});return;}
        if(kBase_ || parkedC_){parkedC_=false;readPartialC(
            [this](const std::vector<uint8_t>& b){result_=unpack(b,4);schedule([this]{programC();});});}
        else if(initial_){pending_=true;initial_(tiles_[nBase_+n_],[this](bool ok,const Values& v){pending_=false;
            if(!ok || v.size()!=rows_*64){finish(false);return;}result_=v;schedule([this]{programC();});});}
        else schedule([this]{acquireTile();});
    }
    void programC(){
        phase_=1;
        if(cycle_<cReadyCycle_ || !acquireArrays()){schedule([this]{programC();});return;}pending_=true;
        if(!te_->writeGemmOutputGroupClassAsync(arrays_,result_,4,AttentionClusterTrafficClass::ProjectionOutput,++tag_,cycle_,
            [this](bool ok,uint64_t){pending_=false;if(!ok){finish(false);return;}++restores_;result_.clear();schedule([this]{acquireTile();});})){
            pending_=false;schedule([this]{programC();});}
    }
    void acquireTile(){
        phase_=2;
        if(operandTrace_ && !operandDemand_)operandDemand_=cycle_;
        if((boundaryLease_ || !acquire_) && !inputTileReady(k_)){
            ++inputReadyWait_;if(leaseHeld_)++retainedInputWait_;
            schedule([this]{acquireTile();});return;
        }
        const uint32_t seq=currentSequence();auto& slot=slots_[seq%slotCount_];
        if(earlyA_)prepareInput(seq);
        if(!slot.ready || slot.seq!=seq){if(slot.dma)++waitDma_;else ++waitGm_;schedule([this]{acquireTile();});return;}
        ++prefetchHits_;matrix_=unpack(slot.bytes,2);group_=0;
        prepareInput(seq);
        schedule([this]{programB();});
    }
    void prepareInput(uint32_t seq){
        if(!inputTileReady(seq%kCount_))return;
        if(preparedSeq_==seq)return;preparedSeq_=seq;
        if(inputPrefetch_){
            auto& current=inputSlots_[seq%2];
            if(current.valid && current.seq==seq && current.ready)++inputHits_;
            for(uint32_t next=seq;next<std::min(seq+2,sequenceLimit());++next){
                if(!prepareInputSlot(next))return;
            }
            return;
        }
        inputOffset_=0;inputPending_=inputReady_=false;inputReading_=true;inputBytes_.assign(rows_*128,0);
        inputReadAddress_=inputTileAddress(k_);
    }
    bool prepareInputSlot(uint32_t sequence){
        const auto k=sequence%kCount_;
        if(!inputTileReady(k))return true;
        auto& slot=inputSlots_[sequence%2];
        if(slot.valid){
            if(slot.seq==sequence)return true;
            finish(false);
            return false;
        }
        slot=InputSlot{};
        slot.valid=true;
        slot.seq=sequence;
        slot.address=inputTileAddress(k);
        slot.bytes.resize(rows_*128);
        const uint64_t live=inputSlots_[0].valid+inputSlots_[1].valid;
        inputHighWater_=std::max(inputHighWater_,live);
        return true;
    }
    void pumpInput(){
        if(inputPrefetch_){
            // Two bounded snapshots, each backed by an existing immutable GM
            // input tile. All bytes still cross the timed local port. Neither
            // snapshot programs an array before its preceding MAC completes.
            for(uint32_t i=0;i<2 && active_;++i)pumpInputSlot((preparedSeq_+i)%2);
            return;
        }
        if(!inputReading_ || inputPending_)return;
        const size_t len=std::min(gm_->localMaxRequestBytes(),inputBytes_.size()-inputOffset_);inputPending_=true;
        if(!gm_->localReadAsync(inputReadAddress_+inputOffset_,len,LocalMemoryClient::RoCC,++tag_,
            [this,len](bool ok,uint64_t,const std::vector<uint8_t>& b){inputPending_=false;
                if(!ok || b.size()!=len){finish(false);return;}std::copy(b.begin(),b.end(),inputBytes_.begin()+inputOffset_);
                inputOffset_+=len;localRead_+=len;if(inputOffset_==inputBytes_.size()){
                    inputReading_=false;inputReady_=true;inputValues_=unpack(inputBytes_,2);inputBytes_.clear();
                    if(operandTrace_)inputReadCycle_=cycle_;
                    reportInputCapture(k_,nBase_+n_);}}))inputPending_=false;
    }
    void pumpInputSlot(uint32_t index){
        auto& s=inputSlots_[index];if(!s.valid || s.ready || s.pending)return;
        const size_t len=std::min(gm_->localMaxRequestBytes(),s.bytes.size()-s.offset);s.pending=true;
        if(!gm_->localReadAsync(s.address+s.offset,len,LocalMemoryClient::RoCC,++tag_,
            [this,index,len](bool ok,uint64_t,const std::vector<uint8_t>& b){auto& s=inputSlots_[index];s.pending=false;
                if(!ok || b.size()!=len){finish(false);return;}
                std::copy(b.begin(),b.end(),s.bytes.begin()+s.offset);s.offset+=len;localRead_+=len;
                if(s.offset==s.bytes.size()){s.ready=true;s.values=unpack(s.bytes,2);s.bytes.clear();
                    if(operandTrace_)s.readCycle=cycle_;
                    reportInputCapture(s.seq%kCount_,(bridgeWeights_?0:nBase_)+s.seq/kCount_);}
            }))s.pending=false;
    }
    void reportInputCapture(uint32_t k,uint32_t n) {
        if(inputCaptured_)inputCaptured_(kBase_+k,n+1==tiles_.size());
    }
    std::vector<uint32_t> groupArrays() const {
        uint32_t begin=groups_==2?group_*32:0,end=groups_==2?std::min(begin+32,rows_):rows_;
        return std::vector<uint32_t>(arrays_.begin()+begin,arrays_.begin()+end);
    }
    void programB(){
        phase_=3;
        if(!acquireArrays()){schedule([this]{programB();});return;}
        if(remaining_[group_] || (scatterWave_ && remaining_[1])){++waitArray_;schedule([this]{programB();});return;}pending_=true;
        const uint64_t submitted=cycle_;
        // One broadcast to the existing 64 arrays, followed by two scatter/MAC
        // waves. No second matrix programming pass or operand context.
        if(!te_->programGemmMatrixGroupClassBankAsync(scatterWave_?arrays_:groupArrays(),0,matrix_,2,semantics_==Semantics::Projection?AttentionClusterTrafficClass::ProjectionWeights:
            (semantics_==Semantics::AttentionQk?AttentionClusterTrafficClass::QkKMatrix:AttentionClusterTrafficClass::PvVMatrix),++tag_,cycle_,
            [this,submitted](bool ok,uint64_t){pending_=false;if(!ok){finish(false);return;}groupProgram_+=cycle_-submitted;schedule([this]{programA();});})){
            pending_=false;schedule([this]{programB();});}
    }
    void programA(){
        phase_=4;
        if(scatterWave_ && group_==1 && cycle_<secondGroupReady_){schedule([this]{programA();});return;}
        if(!(inputPrefetch_?inputSlots_[preparedSeq_%2].ready:inputReady_)){++waitA_;schedule([this]{programA();});return;}
        uint32_t begin=groups_==2?group_*32:0,end=groups_==2?std::min(begin+32,rows_):rows_;
        const auto& input=inputPrefetch_?inputSlots_[preparedSeq_%2].values:inputValues_;
        Values a(input.begin()+begin*64,input.begin()+end*64);pending_=true;
        if(!te_->programGemmInputScatterBankAsync(groupArrays(),0,a,2,semantics_==Semantics::Projection?AttentionClusterTrafficClass::ProjectionInputScatter:
            (semantics_==Semantics::AttentionQk?AttentionClusterTrafficClass::SequentialQkInputScatter:AttentionClusterTrafficClass::SequentialPvInputScatter),++tag_,cycle_,
            [this](bool ok,uint64_t){pending_=false;if(!ok){finish(false);return;}schedule([this]{launch();});})){
            pending_=false;schedule([this]{programA();});}
    }
    void launch(){
        phase_=5;
        auto ids=groupArrays();uint32_t group=group_,rows=ids.size();remaining_[group]=rows;const uint64_t launched=cycle_;
        if(!te_->launchGemmArrayGroupActiveBank(ids,0,(kBase_+k_ || initial_)?1:0,64,cycle_,
            [this,group,rows,launched](uint32_t,uint64_t){
                if(!--remaining_[group]){
                    groupCompute_+=(cycle_-launched)*rows;
                    if(operandTrace_ && !computing())previousMacDone_=cycle_;
                }
            })){
            remaining_[group]=0;schedule([this]{launch();});return;}
        if(operandTrace_ && group==0){
            const auto& b=slots_[currentSequence()%slotCount_];
            const auto aRead=inputPrefetch_?inputSlots_[preparedSeq_%2].readCycle:inputReadCycle_;
            operandTrace_({tiles_[nBase_+n_],kBase_+k_,operandDemand_,previousMacDone_,aRead,
                           b.issueCycle,b.writeCycle,b.readCycle,cycle_});
        }
        if(!groupLaunches_)firstLaunchCycle_=cycle_;
        ++groupLaunches_;
        if(scatterWave_ && group==0)secondGroupReady_=cycle_+scatterDelay_;
        if(++group_<groups_){schedule([this]{if(scatterWave_)programA();else programB();});return;}
        ++launches_;matrix_.clear();inputValues_.clear();operandDemand_=0;
        if(releaseInput_ && nBase_+n_+1==tiles_.size() && kBase_+k_+1==kTiles_){
            auto release=std::move(releaseInput_);
            release();
        }
        if(inputPrefetch_)inputSlots_[preparedSeq_%2]=InputSlot{};
        slots_[currentSequence()%slotCount_]=WeightSlot{};fillPrefetch();
        if(++k_<kCount_){
            if(!boundaryLease_ && acquire_ && inputAvailable_ && !inputAvailable_(kBase_+k_))schedule([this]{parkForInput();});
            else schedule([this]{acquireTile();});
        }else schedule([this]{drain();});
    }
    void parkForInput(){
        if(remaining_[0] || remaining_[1]){schedule([this]{parkForInput();});return;}
        pending_=true;
        // Preserve the live accumulator as FP32 in the already allocated C
        // scratch, then lend the arrays to Gate/Up. No FP16 boundary is added.
        if(!te_->readGemmOutputGroupClassAsync(arrays_,4,AttentionClusterTrafficClass::ProjectionOutput,++tag_,cycle_,
            [this](bool ok,uint64_t,const Values& v){pending_=false;
                if(!ok || v.size()!=rows_*64){finish(false);return;}
                ++drains_;++inputParks_;
                if(leaseHeld_){leaseHeld_=false;release_();}
                writePartialC(pack(v,4),[this]{
                    parkedC_=true;schedule([this]{restoreC();});});
            })){pending_=false;schedule([this]{parkForInput();});}
    }
    void drain(){
        phase_=6;
        if(remaining_[0] || remaining_[1]){++waitArray_;schedule([this]{drain();});return;}
        if(outputWaiting_){++waitOutput_;schedule([this]{drain();});return;}
        pending_=true;
        const uint32_t bytes=(kBase_+kCount_<kTiles_ || semantics_!=Semantics::Projection)?4:finalBytes_;
        if(!te_->readGemmOutputGroupClassAsync(arrays_,bytes,AttentionClusterTrafficClass::ProjectionOutput,++tag_,cycle_,
            [this](bool ok,uint64_t,const Values& v){pending_=false;if(!ok || v.size()!=rows_*64){finish(false);return;}++drains_;
                // C is now in the acknowledged read snapshot; no array state
                // remains live until restoreC acquires the next tile lease.
                if(leaseHeld_){leaseHeld_=false;release_();}
                if(kBase_+kCount_<kTiles_){
                    writePartialC(pack(v,4),[this]{advanceN();});}
                else{result_=v;outputWaiting_=true;outputAdvanced_=detachOutput_;phase_=7;
                    output_(tiles_[nBase_+n_],result_);
                    if(detachOutput_){result_.clear();advanceN();}}})){
            pending_=false;schedule([this]{drain();});}
    }
    void advanceN(){
        k_=0;if(++n_<nCount_){schedule([this]{restoreC();});return;}
        kBase_+=kCount_;
        if(kBase_>=kTiles_){nBase_+=nCount_;kBase_=0;if(nBase_>=tiles_.size()){waitFinish();return;}}
        schedule([this]{beginWindow();});
    }
    void waitFinish(){phase_=8;if(outputWaiting_){++waitOutput_;schedule([this]{waitFinish();});return;}finish(true);}
    uint32_t finalBytes_=2;Semantics semantics_=Semantics::Projection;
    uint64_t aStorageBase()const{return aBase_+(pinFirstA_ && kBase_!=0?aWindowBytes_:0);}
    std::array<uint64_t,32>& stagedAddresses(){return stagedA_[pinFirstA_ && kBase_!=0];}
    uint64_t inputTileAddress(uint32_t tile){
        if(inputAddress_)return inputAddress_(kBase_+tile);
        if(stageInput_)return stagedAddresses()[tile];
        return aStorageBase()+uint64_t(tile)*rows_*128;
    }
    bool pinFirstA_=false,firstAReady_=false;
    uint64_t aWindowBytes_=0,pinnedAReuses_=0;
    GlobalMemoryAPI* gm_;TileEngineAPI* te_;
    bool active_=false,pending_=false,outputWaiting_=false;
    bool earlyA_=false,lateLease_=false,detachOutput_=false,outputAdvanced_=false,aFirst_=false;
    uint32_t gmLookahead_=4;uint64_t gmDeferred_=0;
    bool demandOrder_=false;uint64_t headBypassAdmissions_=0,headBypassCycles_=0;
    uint32_t scatterDelay_=0;uint64_t secondGroupReady_=0;
    uint32_t currentSequence() const {return (bridgeWeights_?nBase_*kCount_:0)+n_*kCount_+k_;}
    uint32_t sequenceLimit() const {return (bridgeWeights_?uint32_t(tiles_.size()):nCount_)*kCount_;}
    bool inputPrefetch_=false,scatterWave_=false,bridgeWeights_=false,retainA_=false,aWindowLoaded_=false;std::array<InputSlot,2> inputSlots_{};
    uint64_t inputHighWater_=0,inputHits_=0;
    uint32_t preparedSeq_=~uint32_t(0),phase_=0;
    std::array<uint64_t,9> phases_{};
    bool waitDiagnosis_=false;
    std::array<uint64_t,5> acquireReasons_{};
    std::array<uint64_t,4> matrixReasons_{};
    uint64_t activeCycles_=0,waitDma_=0,waitGm_=0,waitA_=0,waitArray_=0,waitOutput_=0;
    uint64_t outputPendingCycles_=0,outputComputeOverlap_=0;
    uint32_t rows_=0,kTiles_=0,nBase_=0,kBase_=0,n_=0,k_=0,nCount_=0,kCount_=0,loadedA_=0;
    uint32_t kWindow_=32,slotCount_=4,nextPrefetch_=0,groups_=1,group_=0;
    std::array<uint32_t,2> remaining_{};std::array<WeightSlot,4> slots_{};
    uint64_t cycle_=0,tag_=0,aBase_=0,bBase_=0,cBase_=0,cReadyCycle_=0,ioAddr_=0;
    uint64_t localRead_=0,localWrite_=0,hbmRead_=0,windows_=0,launches_=0;
    uint64_t prefetchRequests_=0,prefetchHits_=0,cRead_=0,cWrite_=0,drains_=0,restores_=0,bridgePrefetches_=0;
    uint64_t groupLaunches_=0,groupOverlap_=0,transferOverlap_=0,groupProgram_=0,groupCompute_=0;
    size_t offset_=0;std::vector<uint32_t> arrays_,tiles_;std::vector<uint8_t> io_;
    Values matrix_,inputValues_,result_;
    Input input_;Initial initial_;Output output_;std::function<uint64_t(uint32_t,uint32_t)> weight_;
    std::function<uint64_t(uint32_t)> inputAddress_;
    Fetch fetch_;Acquire acquire_;Release release_;bool leaseHeld_=false;uint64_t leaseWait_=0;
    InputReady inputAvailable_;
    InputCaptured inputCaptured_;
    StageInput stageInput_;
    Release releaseInput_;
    std::array<std::array<uint64_t,32>,2> stagedA_{};
    uint32_t submittedA_=0;
    uint64_t stagedInputTiles_=0,legacyInputTiles_=0;
    bool legacyA_=false;
    bool streamScratch_=false,fillingA_=false,writingA_=false;
    bool consumeKWindow_=false;
    OperandTrace operandTrace_;
    uint64_t operandDemand_=0,previousMacDone_=0,inputReadCycle_=0;
    size_t fillAOffset_=0;
    std::vector<uint8_t> fillA_;
    bool parkedC_=false,preferPrivateC_=false;
    bool compactPrivateC_=false;
    size_t privateCTiles_=0;
    uint64_t privateCRead_=0,privateCWrite_=0,continuationReadyCycle_=0;
    uint64_t inputParks_=0,inputReadyWait_=0,firstLaunchCycle_=0;
    bool boundaryLease_=false;Admission admission_;
    uint64_t preparationWait_=0,admissionWait_=0,heldIdle_=0,retainedInputWait_=0;
    bool inputReading_=false,inputPending_=false,inputReady_=false;
    uint64_t inputReadAddress_=0;size_t inputOffset_=0;std::vector<uint8_t> inputBytes_;
    std::function<void(bool)> done_;std::function<void()> next_,writeDone_;
    std::function<void(const std::vector<uint8_t>&)> readDone_;
};
}}
#endif
