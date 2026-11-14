#ifndef SST_GOLEM_HARDWARE_PIPELINE_H
#define SST_GOLEM_HARDWARE_PIPELINE_H

#include <algorithm>
#include <cstdint>
#include <deque>
#include <vector>
#include <stdexcept>
#include <memory>

namespace SST { namespace Golem {

// Architectural pipeline model, at the same abstraction level as an MVM array:
// accepted tokens occupy finite hardware state and become visible only when the
// completion event fires. Functional arithmetic is evaluated by the host then.
struct TensorHardwarePipeline {
    // One independent single-read ROM per function per special bank. Multiple
    // clients (notably vector and online EXP) bind the same port calendar.
    struct RomPorts {
        std::vector<uint64_t> nextRead;
        std::vector<uint64_t> reads;
        explicit RomPorts(size_t banks): nextRead(banks,0), reads(banks,0) {}
    };
    std::shared_ptr<RomPorts> rom;
    size_t defaultRomReads = 1;
    uint64_t latency = 1;
    uint64_t initiationInterval = 1;
    uint32_t queueDepth = 1;
    uint64_t nextIssueCycle = 0;
    std::deque<uint64_t> completionCycles;
    uint64_t acceptedTokens = 0;
    uint64_t issueWaitCycles = 0;
    uint64_t backpressureEvents = 0;
    uint64_t maxOccupancy = 0;
    // Optional pooled identical physical pipelines. Each bank retains its own
    // finite token queue and II; latency and per-token lane width do not change.
    struct Replica {
        uint64_t nextIssue = 0, accepted = 0;
        std::deque<uint64_t> completions;
    };
    std::vector<Replica> replicas;
    size_t lastReplica = 0;
    uint64_t lastReservationIssue = 0; // observation only, never used for scheduling
    void configureReplicas(size_t count) {
        if (!count || acceptedTokens) throw std::invalid_argument("invalid live pipeline replication");
        replicas.clear();
        if (count > 1) replicas.resize(count);
    }
    size_t replicaCount() const { return replicas.empty() ? 1 : replicas.size(); }

    void configure(uint64_t configuredLatency, uint64_t configuredII,
                   uint32_t configuredQueueDepth) {
        latency = std::max<uint64_t>(1, configuredLatency);
        initiationInterval = std::max<uint64_t>(1, configuredII);
        queueDepth = std::max<uint32_t>(1, configuredQueueDepth);
    }

    void retire(uint64_t now) {
        while (!completionCycles.empty() && completionCycles.front() <= now) {
            completionCycles.pop_front();
        }
        for (auto& bank : replicas)
            while (!bank.completions.empty() && bank.completions.front() <= now)
                bank.completions.pop_front();
        if (!replicas.empty()) {
            nextIssueCycle = UINT64_MAX;
            for (const auto& bank : replicas)
                if (bank.completions.size() < queueDepth)
                    nextIssueCycle = std::min(nextIssueCycle, bank.nextIssue);
        }
    }

    bool reserve(uint64_t now, uint64_t* completionCycle, size_t reads = 0) {
        retire(now);
        const size_t count=reads ? reads : defaultRomReads;
        const auto issueAt=[&](uint64_t next,size_t bank) {
            return std::max(std::max(now,next),rom ? rom->nextRead.at(bank) : uint64_t{0});
        };
        const auto consume=[&](uint64_t issue,size_t bank) {
            if(rom){rom->nextRead.at(bank)=issue+count;rom->reads.at(bank)+=count;}
            return issue+latency+(rom ? count-1 : 0);
        };
        if (!replicas.empty()) {
            auto chosen = replicas.end();
            for (auto it = replicas.begin(); it != replicas.end(); ++it)
                if (it->completions.size() < queueDepth &&
                    (chosen == replicas.end() || issueAt(it->nextIssue,size_t(it-replicas.begin())) < issueAt(chosen->nextIssue,size_t(chosen-replicas.begin())))) chosen = it;
            if (!completionCycle || chosen == replicas.end()) { ++backpressureEvents; return false; }
            const auto bank=size_t(chosen-replicas.begin());
            const auto issue = issueAt(chosen->nextIssue,bank);
            lastReservationIssue = issue;
            *completionCycle = consume(issue,bank);
            chosen->nextIssue = issue + std::max(initiationInterval,rom ? uint64_t(count) : uint64_t{1});
            chosen->completions.push_back(*completionCycle); ++chosen->accepted;
            lastReplica = size_t(chosen - replicas.begin());
            nextIssueCycle = UINT64_MAX;
            for (const auto& bank : replicas)
                if (bank.completions.size() < queueDepth)
                    nextIssueCycle = std::min(nextIssueCycle, bank.nextIssue);
            completionCycles.insert(std::upper_bound(completionCycles.begin(), completionCycles.end(), *completionCycle), *completionCycle);
            ++acceptedTokens; issueWaitCycles += issue - now;
            maxOccupancy = std::max<uint64_t>(maxOccupancy, completionCycles.size());
            return true;
        }
        if (completionCycle == nullptr || completionCycles.size() >= queueDepth) {
            ++backpressureEvents;
            return false;
        }
        const uint64_t issue = issueAt(nextIssueCycle,0);
        lastReservationIssue = issue;
        *completionCycle = consume(issue,0);
        nextIssueCycle = issue + std::max(initiationInterval,rom ? uint64_t(count) : uint64_t{1});
        completionCycles.push_back(*completionCycle);
        ++acceptedTokens;
        issueWaitCycles += issue - now;
        maxOccupancy = std::max<uint64_t>(
            maxOccupancy, completionCycles.size());
        return true;
    }

    uint64_t retryDelay(uint64_t now) {
        retire(now);
        if (!replicas.empty()) {
            uint64_t earliest = UINT64_MAX;
            for (const auto& bank : replicas) {
                if (bank.completions.size() < queueDepth) return 1;
                earliest = std::min(earliest, bank.completions.front());
            }
            return std::max<uint64_t>(1, earliest - now + 1);
        }
        if (completionCycles.size() < queueDepth) return 1;
        return std::max<uint64_t>(1, completionCycles.front() - now + 1);
    }
};

// Arbitration follows successful VPU grants, not wall-clock parity. With II=2,
// a parity policy otherwise gives the same client every eligible issue slot.
// A client with no ready work does not consume its turn or block the other one.
struct SFUSharedVectorArbiter {
    bool grantBased=true, preferRows=true;
    uint64_t rowGrants=0, vectorGrants=0;
    template<class Rows,class Vectors>
    void step(uint64_t now,TensorHardwarePipeline& resource,Rows rows,Vectors vectors) {
        const auto runRows=[&] {
            const auto before=resource.acceptedTokens; rows();
            if(resource.acceptedTokens!=before){rowGrants+=resource.acceptedTokens-before;preferRows=false;}
        };
        const auto runVectors=[&] {
            const auto before=resource.acceptedTokens; vectors();
            if(resource.acceptedTokens!=before){vectorGrants+=resource.acceptedTokens-before;preferRows=true;}
        };
        const bool first=grantBased ? preferRows : bool(now&1);
        if(first){runRows();runVectors();}else{runVectors();runRows();}
    }
};

} }
#endif
