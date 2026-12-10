#ifndef GOLEM_LTCM_H
#define GOLEM_LTCM_H

#include <sst/elements/golem/globalmemory/globalmemory.h>
#include <sst/elements/golem/ltcm/ltcmManager.h>
#include <list>

namespace SST::Golem {

using LTCMAPI = GlobalMemoryAPI;

class LTCM : public GlobalMemoryImplement {
    using Bytes = std::vector<uint8_t>;
public:
    SST_ELI_REGISTER_SUBCOMPONENT(LTCM, "golem", "LTCM",
        SST_ELI_ELEMENT_VERSION(1,0,0), "Worker LTCM with existing DMA/NoC endpoint",
        SST::Golem::GlobalMemoryAPI)
    LTCM(ComponentId_t id, Params& params) : GlobalMemoryImplement(id, params) {}

    void bindManager(LTCMManager* manager) {
        manager_ = manager;
        useSeparateDmaRegisters();
    }
    void wr_to_globalmem(uint64_t address, size_t bytes, const Bytes& data) override;
    void rd_from_globalmem(uint64_t address, size_t bytes, Bytes& data) override;
    void wr_to_network(uint64_t address, size_t bytes, Bytes& data) override;
    void rd_to_network(uint64_t address, size_t bytes, uint64_t target) override;
    bool localRangeValid(uint64_t address, size_t bytes) const override;
    bool localReadAsync(uint64_t address, size_t bytes, LocalMemoryClient client,
                        uint64_t tag, LocalReadCallback callback) override;
    bool localWriteAsync(uint64_t address, const Bytes& bytes, LocalMemoryClient client,
                         uint64_t tag, LocalWriteCallback callback) override;
    void dma_read_from_host_to_globalmem(uint64_t source, size_t bytes, uint64_t target,
        DmaCallback callback, DmaRequestKind kind, const DmaConsumerMetadata& consumer) override;
    void dma_write_from_globalmem_to_host(uint64_t source, uint64_t target, size_t bytes,
        DmaCallback callback, DmaRequestKind kind) override;
    void tickTranslations(uint64_t cycle);
    bool translationsIdle() const { return pending_.empty() && waitingDma_.empty(); }

private:
    using Ack = std::function<void(bool)>;
    using Issue = std::function<bool(uint64_t, size_t, size_t, Ack)>;
    struct Transfer {
        uint64_t handle;
        uint64_t ready;
        std::array<LTCMManager::Span, 8> spans;
        size_t count;
        Issue issue;
        Ack done;
        size_t next = 0;
        size_t offset = 0;
        bool issued = false;
        bool finished = false;
    };
    struct DmaTranslation {
        uint64_t address;
        size_t bytes;
        Issue issue;
        Ack done;
    };

    bool submit(uint64_t address, size_t bytes, Issue issue, Ack done);
    void submitDma(uint64_t address, size_t bytes, Issue issue, Ack done);
    LTCMManager* manager_ = nullptr;
    std::list<Transfer> pending_;
    // These are the already issued NetworkMemory descriptors awaiting translation.
    std::deque<DmaTranslation> waitingDma_;
};

}
#endif
