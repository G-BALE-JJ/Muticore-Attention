#include <sst/elements/golem/ltcm/ltcm.h>

#include <stdexcept>

namespace SST::Golem {

void LTCM::wr_to_globalmem(uint64_t address, size_t bytes, const Bytes& data)
{
    if (manager_) throw std::logic_error("Untimed write to managed LTCM");
    GlobalMemoryImplement::wr_to_globalmem(address, bytes, data);
}

void LTCM::rd_from_globalmem(uint64_t address, size_t bytes, Bytes& data)
{
    if (manager_) throw std::logic_error("Untimed read from managed LTCM");
    GlobalMemoryImplement::rd_from_globalmem(address, bytes, data);
}

void LTCM::wr_to_network(uint64_t address, size_t bytes, Bytes& data)
{
    if (manager_) throw std::logic_error("Raw remote write from managed LTCM");
    GlobalMemoryImplement::wr_to_network(address, bytes, data);
}

void LTCM::rd_to_network(uint64_t address, size_t bytes, uint64_t target)
{
    if (manager_) throw std::logic_error("Raw remote read into managed LTCM");
    GlobalMemoryImplement::rd_to_network(address, bytes, target);
}

bool LTCM::localRangeValid(uint64_t address, size_t bytes) const
{
    return manager_ ? manager_->valid(address, bytes) :
                      GlobalMemoryImplement::localRangeValid(address, bytes);
}

bool LTCM::submit(uint64_t address, size_t bytes, Issue issue, Ack done)
{
    std::array<LTCMManager::Span, 8> spans{};
    uint64_t ready = 0;
    const auto count = manager_->pin(address, bytes, spans, ready);
    if (!count) return false;
    pending_.push_back({address, ready, spans, count, std::move(issue), std::move(done)});
    return true;
}

void LTCM::submitDma(uint64_t address, size_t bytes, Issue issue, Ack done)
{
    if (waitingDma_.empty() && submit(address, bytes, issue, done)) return;
    // A descriptor retains its pre-existing DMA issue credit until completion.
    if (waitingDma_.size() == 16) throw std::logic_error("LTCM DMA issue credits exceeded");
    waitingDma_.push_back({address, bytes, std::move(issue), std::move(done)});
}

void LTCM::tickTranslations(uint64_t cycle)
{
    while (!waitingDma_.empty()) {
        const auto& dma = waitingDma_.front();
        if (!submit(dma.address, dma.bytes, dma.issue, dma.done)) break;
        waitingDma_.pop_front();
    }
    for (auto it = pending_.begin(); it != pending_.end();) {
        auto& transfer = *it;
        if (transfer.finished) {
            it = pending_.erase(it);
            continue;
        }
        ++it;
        if (transfer.issued || transfer.ready > cycle) continue;
        const auto span = transfer.spans[transfer.next];
        transfer.issued = true;
        if (!transfer.issue(getBaseAddr() + span.physical, span.bytes, transfer.offset,
            [this, &transfer, span](bool ok) {
                transfer.issued = false;
                transfer.offset += span.bytes;
                if (++transfer.next == transfer.count || !ok) {
                    transfer.finished = true;
                    manager_->unpin(transfer.handle);
                    transfer.done(ok);
                }
            })) transfer.issued = false;
    }
}

bool LTCM::localReadAsync(uint64_t address, size_t bytes, LocalMemoryClient client,
                          uint64_t tag, LocalReadCallback callback)
{
    if (!manager_) return GlobalMemoryImplement::localReadAsync(address, bytes, client, tag, std::move(callback));
    if (bytes > localMaxRequestBytes()) return false;
    auto result = std::make_shared<Bytes>(bytes);
    return submit(address, bytes, [=](uint64_t physical, size_t length, size_t offset, Ack ack) {
        return GlobalMemoryImplement::localReadAsync(physical, length, client, tag,
            [=](bool ok, uint64_t, const Bytes& data) {
                if (ok) std::copy(data.begin(), data.end(), result->begin() + offset);
                ack(ok);
            });
    }, [=](bool ok) { callback(ok, tag, *result); });
}

bool LTCM::localWriteAsync(uint64_t address, const Bytes& bytes, LocalMemoryClient client,
                           uint64_t tag, LocalWriteCallback callback)
{
    if (!manager_) return GlobalMemoryImplement::localWriteAsync(address, bytes, client, tag, std::move(callback));
    if (bytes.size() > localMaxRequestBytes()) return false;
    return submit(address, bytes.size(), [=](uint64_t physical, size_t length, size_t offset, Ack ack) {
        const Bytes fragment(bytes.begin() + offset, bytes.begin() + offset + length);
        return GlobalMemoryImplement::localWriteAsync(physical, fragment, client, tag,
            [ack](bool ok, uint64_t) { ack(ok); });
    }, [=](bool ok) { callback(ok, tag); });
}

void LTCM::dma_read_from_host_to_globalmem(uint64_t source, size_t bytes, uint64_t target,
    DmaCallback callback, DmaRequestKind kind, const DmaConsumerMetadata& consumer)
{
    if (!manager_) {
        GlobalMemoryImplement::dma_read_from_host_to_globalmem(source, bytes, target, std::move(callback), kind, consumer);
        return;
    }
    submitDma(target, bytes, [=](uint64_t physical, size_t length, size_t offset, Ack ack) {
        GlobalMemoryImplement::dma_read_from_host_to_globalmem(source + offset, length, physical,
            std::move(ack), kind, consumer);
        return true;
    }, std::move(callback));
}

void LTCM::dma_write_from_globalmem_to_host(uint64_t source, uint64_t target, size_t bytes,
    DmaCallback callback, DmaRequestKind kind)
{
    if (!manager_) {
        GlobalMemoryImplement::dma_write_from_globalmem_to_host(source, target, bytes, std::move(callback), kind);
        return;
    }
    submitDma(source, bytes, [=](uint64_t physical, size_t length, size_t offset, Ack ack) {
        GlobalMemoryImplement::dma_write_from_globalmem_to_host(physical, target + offset, length,
            std::move(ack), kind);
        return true;
    }, std::move(callback));
}

}
