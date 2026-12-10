#include <sst/core/component.h>
#include <sst/elements/golem/hybrid/networkMemory.h>
#include <sst/elements/golem/ltcm/ltcm.h>
#include <sstream>
#include <stdexcept>

namespace SST::Golem {

class FragmentationTest final : public Component {
public:
    SST_ELI_REGISTER_COMPONENT(FragmentationTest, "ltcmtest", "Fragmentation",
        SST_ELI_ELEMENT_VERSION(1,0,0), "LTCM fragmented read/write test", COMPONENT_CATEGORY_UNCATEGORIZED)
    SST_ELI_DOCUMENT_PARAMS(
        {"dma_credit", "Check DMA entry credits and workspace progress", "0"},
        {"dma_landing", "Exercise DMA return credits with a congested LTCM write port", "0"},
        {"geometry_segments", "Test configured geometry with the given segment limit", "0"},
        {"rtl_events", "Timestamped Verilator controller transactions", ""},
        {"rtl_free_trace", "Physical page lifetime trace for RTL comparison", ""})
    SST_ELI_DOCUMENT_SUBCOMPONENT_SLOTS(
        {"allocator", "Frame allocator", "SST::Golem::LTCMManager"},
        {"memory", "Data endpoint", "SST::Golem::GlobalMemoryAPI"})

    FragmentationTest(ComponentId_t id, Params& params)
        : Component(id), dmaCredit_(params.find<bool>("dma_credit",false)),
          dmaLanding_(params.find<bool>("dma_landing",false)),
          geometrySegments_(params.find<unsigned>("geometry_segments",0))
    {
        allocator_ = loadUserSubComponent<LTCMManager>("allocator", ComponentInfo::SHARE_NONE);
        memory_ = dynamic_cast<LTCM*>(loadUserSubComponent<GlobalMemoryAPI>("memory", ComponentInfo::SHARE_NONE));
        check(allocator_ && memory_, "Missing test memory");
        const auto rtlEvents = params.find<std::string>("rtl_events", "");
        if (!rtlEvents.empty()) {
            rtlEvents_.open(rtlEvents);
            check(rtlEvents_.good(), "Could not open RTL event trace");
            allocator_->enableTrace(params.find<std::string>("rtl_free_trace", ""));
        }
        if (dmaLanding_) {
            Hybrid::HBM::data.resize(1 << 20); // Same logical bounds as the simpleMem test backend.
            network_ = std::make_unique<Hybrid::NetworkMemory>(memory_);
        }
        else memory_->bindManager(allocator_);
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
        if (rtlEvents_.is_open()) {
            replayRtl(cycle);
            primaryComponentOKToEndSim();
            return true;
        }
        if (geometrySegments_) {
            testGeometry(cycle);
            primaryComponentOKToEndSim();
            return true;
        }
        check(cycle < (dmaLanding_ ? 8192u : 4096u), "Fragmentation test timed out");
        allocator_->tick(cycle);
        memory_->tickTranslations(cycle);
        if (dmaLanding_) return tickDmaLanding(cycle);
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
            check(memory_->localWriteAsync(address,payload_,LocalMemoryClient::TE,0,
                [this,address](bool ok,uint64_t){
                    check(ok,"Write failed");
                    check(memory_->localReadAsync(address,payload_.size(),LocalMemoryClient::SFU,0,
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

    void replayRtl(uint64_t cycle)
    {
        std::string line;
        uint64_t expectedReleases = 0;
        uint64_t events = 0;
        while (std::getline(rtlEvents_, line)) {
            std::istringstream row(line);
            uint64_t eventCycle;
            std::string event;
            row >> eventCycle >> event;
            if (eventCycle < cycle) throw std::runtime_error("RTL replay trace is out of order");
            while (cycle < eventCycle) allocator_->tick(++cycle);

            bool matches = true;
            if (event == "reserve") {
                unsigned status, mode, pageHeadroom, dirHeadroom, requestCount, progressCount;
                uint64_t grant;
                row >> status >> grant >> mode >> pageHeadroom >> dirHeadroom >> requestCount >> progressCount;
                std::vector<LTCMManager::Request> requests(requestCount), progress(progressCount);
                for (auto* list : {&requests, &progress}) {
                    for (auto& request : *list) {
                        unsigned use;
                        row >> request.bytes >> use >> request.segments >> request.extendHandle;
                        request.use = static_cast<Use>(use & 7);
                        request.borrow = (use & 8) != 0;
                    }
                }
                std::vector<uint64_t> handles;
                uint64_t grantCycle;
                const auto actual = allocator_->reserveDetailed(requests, pageHeadroom, dirHeadroom,
                    handles, grantCycle, progress, static_cast<LTCMManager::Progress>(mode));
                matches = unsigned(actual) == status;
                if (actual == LTCMManager::ReserveResult::Granted) {
                    matches &= grantCycle == grant && handles.size() == requestCount;
                    for (auto handle : handles) {
                        uint64_t expected;
                        row >> expected;
                        matches &= handle == expected;
                    }
                }
                if (!matches) std::cerr << "SST status=" << unsigned(actual) << " grant=" << grantCycle << '\n';
            } else if (event == "pin") {
                uint64_t handle, expectedReady;
                size_t bytes, expectedCount;
                bool valid;
                row >> handle >> bytes >> valid >> expectedReady >> expectedCount;
                matches = allocator_->valid(handle, bytes) == valid;
                if (valid && matches) {
                    std::array<LTCMManager::Span, 8> spans{};
                    uint64_t ready = 0;
                    const auto count = allocator_->pin(handle, bytes, spans, ready);
                    matches = count == expectedCount && ready == expectedReady;
                    for (size_t i = 0; i < expectedCount; ++i) {
                        size_t physical, size;
                        row >> physical >> size;
                        matches &= spans[i].physical == physical && spans[i].bytes == size;
                    }
                }
            } else if (event == "close" || event == "unpin") {
                uint64_t handle;
                row >> handle;
                if (event == "close") allocator_->close(handle);
                else allocator_->unpin(handle);
            } else if (event == "free") {
                matches = allocator_->reclaimedFrames() == ++expectedReleases;
            } else if (event == "empty") {
                matches = allocator_->empty() && allocator_->reclaimedFrames() == expectedReleases;
            } else if (event == "reserve_blocked") {
                matches = !allocator_->canReserve();
            } else if (event == "available") {
                size_t pages, entries;
                bool pending;
                row >> pages >> entries >> pending;
                const auto actual = allocator_->available();
                matches = actual.pages == pages && actual.entries == entries &&
                    actual.progressPending == pending;
                if (!row.eof()) {
                    size_t borrowable;
                    row >> borrowable;
                    matches &= row && actual.borrowablePages == borrowable;
                }
            } else {
                throw std::runtime_error("Unrecognized RTL replay event " + event);
            }
            if (!matches || !row) throw std::runtime_error("RTL/SST mismatch at " + line);
            ++events;
        }
        check(events != 0 && allocator_->empty(), "RTL replay ended without draining");
        std::printf("RTL/SST replay PASS (%llu events, %llu releases)\n",
                    (unsigned long long)events, (unsigned long long)expectedReleases);
    }

    void testGeometry(uint64_t cycle)
    {
        using Result = LTCMManager::ReserveResult;
        using Request = LTCMManager::Request;
        using Progress = LTCMManager::Progress;
        auto& allocator = *allocator_;
        const size_t page = allocator.allocationPageBytes();
        const size_t capacity = LTCMManager::capacity;
        const size_t entries = allocator.directoryEntries();
        auto advance = [&](uint64_t target) {
            while (cycle < target) allocator.tick(++cycle);
        };
        auto drain = [&] {
            for (size_t i = 0; !allocator.empty() && i < capacity / page; ++i)
                advance(cycle + 1);
            check(allocator.empty(), "LTCM frames leaked");
        };
        allocator.tick(cycle);

        const std::vector<Request> fillDirectory(entries, {page - 1, Use::Output});
        check(allocator.reserve(fillDirectory, 0, handles_, grant_), "Directory fill failed");
        advance(grant_);
        const auto old = handles_.back();
        check(allocator.valid(old + page - 2, 1) && !allocator.valid(old + page - 2, 2) &&
              !allocator.valid(old, 0), "Invalid tail bounds");
        check(allocator.reserveDetailed({{1, Use::DMA}}, 0, 0, extra_, grant_) == Result::Directory,
              "Directory accepted an extra entry");
        std::array<LTCMManager::Span, 8> spans{};
        check(allocator.pin(old + page - 2, 1, spans, grant_) == 1 && spans[0].bytes == 1,
              "Last valid byte failed translation");
        allocator.close(old);
        advance(grant_ + 1);
        check(!allocator.valid(old, 1) && allocator.allocated(old), "Close ignored in-flight pin");
        allocator.unpin(old);
        advance(cycle + 1);
        check(!allocator.allocated(old), "Unpinned directory entry was not reclaimed");
        check(allocator.reserve({{1, Use::DMA}}, 0, extra_, grant_) && extra_[0] != old,
              "Directory reuse did not advance the generation");
        advance(grant_);
        for (size_t i = 0; i + 1 < handles_.size(); ++i) allocator.close(handles_[i]);
        allocator.close(extra_[0]);
        drain();

        check(allocator.reserveDetailed({{capacity - 4095, Use::Output}}, 1, 0, handles_, grant_) ==
              Result::Pages, "Headroom smaller than 4 KiB");
        advance(cycle + 1);
        check(allocator.reserveDetailed({{capacity - 4096, Use::Output}}, 0, 0, handles_, grant_,
              {{4096, Use::Weight}}, Progress::Protect) == Result::Granted, "Protect failed");
        advance(grant_);
        check(allocator.reserveDetailed({{4096, Use::Weight}}, 0, 0, extra_, grant_, {}, Progress::Claim) ==
              Result::Granted, "Claim failed");
        advance(grant_);
        check(allocator.pin(extra_[0]+4095, 1, spans, grant_) == 1 && spans[0].physical == capacity-1,
              "Claim mapped outside the physical page range");
        allocator.unpin(extra_[0]);
        allocator.close(extra_[0]);
        allocator.close(handles_[0]);
        drain();

        const size_t holes = geometrySegments_ + 1;
        std::vector<Request> fill(holes * 2, {page, Use::Output});
        fill.back().bytes += capacity - fill.size() * page;
        check(allocator.reserve(fill, 0, handles_, grant_), "Fragmentation setup failed");
        advance(grant_);
        for (size_t index = 0; index < fill.size(); index += 2) allocator.close(handles_[index]);
        advance(cycle + holes);
        const size_t segments = geometrySegments_;
        check(allocator.reserveDetailed({{holes * page, Use::Weight}}, 0, 0, extra_, grant_) ==
              Result::Segments && extra_.empty(), "Segment limit or rollback failed");
        while (!allocator.canReserve()) advance(cycle + 1);
        const auto bytes = segments * page - 7;
        check(allocator.reserve({{bytes, Use::Weight}}, 0, extra_, grant_), "Segmented allocation failed");
        advance(grant_);
        check(allocator.pin(extra_[0], bytes, spans, grant_) == segments, "Wrong span count");
        for (size_t i = 0; i < segments; ++i) {
            check(spans[i].physical == i * 2 * page &&
                  spans[i].bytes == page - (i + 1 == segments ? 7 : 0), "Wrong physical span");
        }
        allocator.unpin(extra_[0]);
        check(!allocator.valid(extra_[0] + bytes, 1), "Accepted access to tail padding");
        allocator.close(extra_[0]);
        for (size_t i = 1; i < handles_.size(); i += 2) allocator.close(handles_[i]);
        drain();

        check(allocator.reserve({{page, Use::Output}}, 0, handles_, grant_), "Extension setup failed");
        advance(grant_);
        const auto output = handles_[0];
        check(allocator.pin(output, 1, spans, grant_) == 1, "Initial cached translation failed");
        allocator.unpin(output);
        check(allocator.reserve({{page, Use::Output, 8, output}}, 0, extra_, grant_) &&
              extra_[0] == output + page, "Contiguous tail extension failed");
        uint64_t ready = 0;
        check(allocator.pin(output + page - 1, 2, spans, ready) == 0, "Extension visible before grant");
        advance(grant_);
        check(allocator.pin(output + page - 1, 2, spans, ready) == 1 && spans[0].bytes == 2 &&
              !allocator.valid(output + 2 * page, 1), "Extended bounds or cached span incorrect");
        allocator.unpin(output);
        allocator.close(output);
        drain();

        check(allocator.reserve({{page, Use::Output}, {page, Use::Weight}}, 0, handles_, grant_),
              "Noncontiguous extension setup failed");
        advance(grant_);
        const auto base = handles_[0];
        const auto result = allocator.reserveDetailed({{page, Use::Output, 8, base}}, 0, 0, extra_, grant_);
        if (segments == 1) {
            check(result == Result::Segments && !allocator.valid(base + page, 1),
                  "Single-segment directory accepted a noncontiguous extension");
        } else {
            check(result == Result::Granted && extra_[0] == base + page, "Noncontiguous extension failed");
            advance(grant_);
            check(allocator.pin(base + page - 1, 2, spans, ready) == 2 &&
                  spans[0].physical == page - 1 && spans[1].physical == 2 * page,
                  "Noncontiguous extension translated incorrectly");
            allocator.unpin(base);
        }
        for (auto handle : handles_) allocator.close(handle);
        drain();

        std::printf("LTCM geometry PASS (page=%zu, entries=%zu, segments=%u)\n", page, entries, geometrySegments_);
    }

    bool tickDmaLanding(uint64_t cycle)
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
            testTransposedDma();
            stage_ = 3;
        } else if (stage_ == 4) {
            std::puts("Transposed matrix DMA test PASS");
            primaryComponentOKToEndSim();
            return true;
        }
        network_->tick(cycle);
        return false;
    }

    void testTransposedDma()
    {
        constexpr uint64_t address = 512;
        const Hybrid::Memory::Bytes matrix{1,0,2,0,3,0,4,0,5,0,6,0,7,0,8,0,9,0,10,0,11,0,12,0};
        const Hybrid::Memory::Bytes physical{
            1,0,5,0,9,0,0,0,0,0,2,0,6,0,10,0,0,0,0,0,
            3,0,7,0,11,0,0,0,0,0,4,0,8,0,12,0};
        network_->writeMatrix(address,3,4,2,10,2,matrix,[this,matrix,physical] {
            network_->readMatrix(address,1,physical.size()/2,physical.size(),2,2,
                [this,matrix,physical](const auto& actual) {
                    check(actual==physical, "Transposed DMA overwrote gaps or used the wrong HBM offsets");
                    network_->readMatrix(address,3,4,2,10,2,[this,matrix](const auto& read) {
                        check(read==matrix, "Transposed DMA returned an incorrectly ordered tile");
                        stage_ = 4;
                    });
                });
        });
    }

    LTCMManager* allocator_;
    LTCM* memory_;
    std::unique_ptr<Hybrid::NetworkMemory> network_;
    std::vector<uint64_t> handles_;
    std::vector<uint64_t> extra_, workspace_;
    std::vector<uint8_t> payload_;
    uint64_t grant_ = 0, handle_ = 0;
    unsigned stage_ = 0;
    bool dmaCredit_;
    bool dmaLanding_;
    unsigned geometrySegments_;
    std::ifstream rtlEvents_;
};

}
