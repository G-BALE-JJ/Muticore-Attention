#include <sst/core/component.h>
#include <sst/elements/golem/ltcm/ltcm.h>
#include <stdexcept>

namespace SST::Golem {

class FragmentationTest final : public Component {
public:
    SST_ELI_REGISTER_COMPONENT(FragmentationTest, "ltcmtest", "Fragmentation",
        SST_ELI_ELEMENT_VERSION(1,0,0), "LTCM fragmented read/write test", COMPONENT_CATEGORY_UNCATEGORIZED)
    SST_ELI_DOCUMENT_PARAMS(
        {"dma_credit", "Check DMA entry credits and workspace progress", "0"},
        {"dma_landing", "Exercise DMA return credits with a congested LTCM write port", "0"})
    SST_ELI_DOCUMENT_SUBCOMPONENT_SLOTS(
        {"allocator", "Frame allocator", "SST::Golem::LTCMManager"},
        {"memory", "Data endpoint", "SST::Golem::GlobalMemoryAPI"})

    FragmentationTest(ComponentId_t id, Params& params)
        : Component(id), dmaCredit_(params.find<bool>("dma_credit",false)),
          dmaLanding_(params.find<bool>("dma_landing",false))
    {
        allocator_ = loadUserSubComponent<LTCMManager>("allocator", ComponentInfo::SHARE_NONE);
        memory_ = dynamic_cast<LTCM*>(loadUserSubComponent<GlobalMemoryAPI>("memory", ComponentInfo::SHARE_NONE));
        check(allocator_ && memory_, "Missing test memory");
        if (!dmaLanding_) memory_->bindManager(allocator_);
        registerClock("1GHz", new Clock::Handler2<FragmentationTest, &FragmentationTest::tick>(this));
        registerAsPrimaryComponent();
        primaryComponentDoNotEndSim();
    }

    void init(unsigned phase) override { memory_->init(phase); }
    void setup() override { memory_->setup(); }
    void complete(unsigned phase) override { memory_->complete(phase); }
    void finish() override { memory_->finish(); }

private:
    static constexpr size_t block = LTCMManager::capacity / 4;
    using Use = LTCMManager::Use;

    static void check(bool valid, const char* message) {
        if (!valid) throw std::runtime_error(message);
    }

    bool tick(Cycle_t cycle)
    {
        check(cycle < 4096, "Fragmentation test timed out");
        allocator_->tick(cycle);
        memory_->tickTranslations(cycle);
        if (dmaLanding_) return tickDmaLanding();
        if (!stage_) {
            check(allocator_->reserve({{block,Use::DMA},{block,Use::Score},
                                      {block,Use::Weight},{block,Use::KV}},0, handles_, grant_),
                  "Could not fill 512 frames");
            ++stage_;
        } else if (stage_ == 1 && cycle >= grant_) {
            allocator_->close(handles_[0]);
            allocator_->close(handles_[2]);
            ++stage_;
        } else if (stage_ == 2 && cycle == grant_ + 256) {
            std::vector<uint64_t> result;
            uint64_t grant = 0;
            check(!allocator_->reserve({{block * 2,Use::Output,1}},0,result,grant),
                  "Contiguous request unexpectedly fit");
            check(!allocator_->valid(handles_[0],1), "Old handle still valid");
            ++stage_;
        } else if (stage_ == 3 && allocator_->canReserve()) {
            std::vector<uint64_t> result;
            check(allocator_->reserve({{block * 2,Use::Output,2}},0,result,grant_),
                  "Segmented request failed with enough free frames");
            handle_ = result.front();
            ++stage_;
        } else if (stage_ == 4 && cycle >= grant_) {
            const auto address = handle_ + block - 2048;
            payload_.assign(4096, 0x4f);
            std::fill(payload_.begin() + 2048, payload_.end(), 0xf4);
            check(memory_->localWriteAsync(address,payload_,LocalMemoryClient::Control,0,
                [this,address](bool ok,uint64_t){
                    check(ok,"Write failed");
                    check(memory_->localReadAsync(address,payload_.size(),LocalMemoryClient::Control,0,
                        [this](bool accepted,uint64_t,const std::vector<uint8_t>& actual){
                            check(accepted && actual==payload_,"Split read differs from split write");
                            allocator_->close(handle_);
                            allocator_->close(handles_[1]);
                            allocator_->close(handles_[3]);
                            stage_=6;
                        }),"Read could not submit");
                }),"Write could not submit");
            ++stage_;
        } else if (stage_ == 6 && allocator_->empty()) {
            std::printf("Fragmentation test PASS at cycle %llu\n", (unsigned long long)cycle);
            if (!dmaCredit_) {
                primaryComponentOKToEndSim();
                return true;
            }
            std::vector<LTCMManager::Request> requests(16,{4096,Use::DMA});
            requests.resize(43,{4096,Use::Output});
            check(allocator_->reserve(requests,0,handles_,grant_),"Could not set up DMA credit case");
            ++stage_;
        } else if (stage_ == 7 && cycle >= grant_) {
            using Result = LTCMManager::ReserveResult;
            const std::vector<LTCMManager::Request> outputs(5,{4096,Use::Output});
            check(allocator_->liveDmaEntries()==16,"Missing live DMA credits");
            check(allocator_->reserveDetailed(outputs,160,24,extra_,grant_)==Result::Directory,
                  "Fixed headroom granted unexpected outputs");
            check(allocator_->reserveDetailed(outputs,160,24-allocator_->liveDmaEntries(),extra_,grant_)==Result::Granted,
                  "Adjusted headroom denied outputs");
            ++stage_;
        } else if (stage_ == 8 && cycle >= grant_) {
            using Result = LTCMManager::ReserveResult;
            check(allocator_->reserveDetailed({{4096,Use::Weight}},16,16,workspace_,grant_)==Result::Directory,
                  "Expected the workspace to wait for a directory entry");
            for (size_t i=0;i<16;++i) allocator_->close(handles_[i]);
            check(allocator_->liveDmaEntries()==0,"Closed DMA entries still count as credit");
            check(allocator_->reserveDetailed({{4096,Use::Weight}},16,16,workspace_,grant_)==Result::Directory,
                  "Closed entries were treated as already free");
            ++stage_;
        } else if (stage_ == 9) {
            check(allocator_->reserve({{4096,Use::Weight}},16,workspace_,grant_),
                  "Workspace did not acquire the next released entry");
            ++stage_;
        } else if (stage_ == 10 && cycle >= grant_) {
            for (size_t i=16;i<handles_.size();++i) allocator_->close(handles_[i]);
            for (auto handle:extra_) allocator_->close(handle);
            for (auto handle:workspace_) allocator_->close(handle);
            ++stage_;
        } else if (stage_ == 11 && allocator_->empty()) {
            std::printf("DMA credit and workspace test PASS at cycle %llu\n", (unsigned long long)cycle);
            primaryComponentOKToEndSim();
            return true;
        }
        return false;
    }

    bool tickDmaLanding()
    {
        constexpr uint64_t target = 0x10000;
        constexpr size_t burst = 4096;
        if (stage_ == 0) {
            const std::vector<uint8_t> initial(3 * burst, 0xff);
            memory_->wr_to_globalmem(target, initial.size(), initial);
            const std::vector<uint8_t> blocker(burst, 0x5a);
            check(memory_->localWriteAsync(target + 3 * burst, blocker,
                LocalMemoryClient::Control, 0, [](bool ok, uint64_t) {
                    check(ok, "LTCM blocker write failed");
                }), "Could not fill the LTCM write queue");
            memory_->dma_read_from_host_to_globalmem(0, 3 * burst, target,
                [this, target, burst](bool ok) {
                    std::vector<uint8_t> actual;
                    memory_->rd_from_globalmem(target, 3 * burst, actual);
                    check(ok && actual == std::vector<uint8_t>(3 * burst, 0),
                          "DMA completed before all data was committed to LTCM");
                    stage_ = 2;
                }, DmaRequestKind::Unknown, {});
            stage_ = 1;
        } else if (stage_ == 2) {
            std::puts("DMA landing data test PASS");
            primaryComponentOKToEndSim();
            return true;
        }
        return false;
    }

    LTCMManager* allocator_;
    LTCM* memory_;
    std::vector<uint64_t> handles_;
    std::vector<uint64_t> extra_, workspace_;
    std::vector<uint8_t> payload_;
    uint64_t grant_ = 0, handle_ = 0;
    unsigned stage_ = 0;
    bool dmaCredit_;
    bool dmaLanding_;
};

}
