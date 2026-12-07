#include <sst/elements/golem/ltcm/ltcmManager.h>

#include <ostream>
#include <stdexcept>

namespace SST::Golem {

LTCMPageManager::LTCMPageManager(ComponentId_t id, Params& params)
    : LTCMManager(id, params), maxSegments_(params.find<unsigned>("max_segments", 8)),
      fastSingleFrame_(params.find<int>("fast_single_frame", 1) != 0),
      ports_(params.find<unsigned>("ports", 64))
{
    if (!maxSegments_ || maxSegments_ > 8 || !ports_)
        throw std::invalid_argument("Invalid LTCM manager parameters");
}

LTCMManager::ReserveResult LTCMPageManager::reserveDetailed(
    const std::vector<Request>& requests, size_t pageHeadroom, size_t directoryHeadroom,
    std::vector<uint64_t>& handles, uint64_t& grantCycle,
    const std::vector<Request>& progress, Progress mode)
{
    const bool claimProgress = mode == Progress::Claim;
    handles.clear();
    grantCycle = cycle_;
    if (requests.empty()) return ReserveResult::Granted;
    if (cycle_ < allocationAvailable_) { ++allocationBackpressure_; return ReserveResult::Busy; }
    const auto requestCount = requests.size() + progress.size();
    std::bitset<slots> extending;
    for (const auto& request : requests) {
        if (!request.extendHandle) continue;
        const auto* existing = lookup(request.extendHandle);
        const auto directory = slot(request.extendHandle);
        if (!existing || (request.extendHandle & offsetMask) || existing->closing ||
                extending.test(directory) || mode != Progress::Check || request.use != Use::Output ||
                existing->use != Use::Output || existing->bytes % pageBytes ||
                request.bytes % pageBytes || request.bytes > capacity - existing->bytes)
            throw std::invalid_argument("Invalid LTCM output extension");
        extending.set(directory);
    }
    const size_t newEntries = requests.size() - extending.count();
    if (requestCount > slots || (mode == Progress::Protect && (progressEntries_ || progress.empty())) ||
        (claimProgress && (!progressEntries_ || !progress.empty() || requests.size() != progressEntries_))) {
        throw std::invalid_argument("Invalid LTCM progress transaction");
    }
    const auto protectedEntries = claimProgress ? 0 : progressEntries_;
    if (protectedEntries && requests.front().use != Use::DMA) {
        pageHeadroom = std::max<size_t>(1, pageHeadroom);
        directoryHeadroom = std::max<size_t>(1, directoryHeadroom);
    }

    const auto usedSlots = std::count_if(objects_.begin(), objects_.end(),
        [](const Object& object) { return object.bytes != 0; });
    // Headroom prevents opportunistic objects from consuming the directory
    // entries required for already admitted work and DMA progress.
    if (usedSlots + newEntries + progress.size() + protectedEntries + directoryHeadroom > slots) {
        if (usedSlots + newEntries > slots) directoryLimit_ = DirectoryLimit::Physical;
        else if (usedSlots + newEntries + progress.size() + protectedEntries > slots) directoryLimit_ = DirectoryLimit::Workspace;
        else directoryLimit_ = DirectoryLimit::Headroom;
        ++directoryMisses_;
        return ReserveResult::Directory;
    }
    auto trial = claimProgress ? ~progressFrames_ : busy_ | progressFrames_;
    auto candidate = trial;
    std::array<Object, slots> grants{};
    std::array<unsigned, slots> directories{};
    unsigned next = 0;
    // Each scan visits the 8 bitmap words and examines one free run per cycle.
    uint64_t cost = 0;
    auto reject = [&](ReserveResult result) {
        allocatorBusyCycles_ += std::max<uint64_t>(1, cost);
        allocationAvailable_ = cycle_ + std::max<uint64_t>(1, cost);
        return result;
    };

    std::bitset<slots> mergedTails;
    for (size_t index = 0; index < requestCount; ++index) {
        const bool trialOnly = index >= requests.size();
        if (index == requests.size()) candidate = trial;
        const auto& request = trialOnly ? progress[index - requests.size()] : requests[index];
        const auto* extended = !trialOnly && request.extendHandle ? lookup(request.extendHandle) : nullptr;
        if (!request.bytes || request.bytes > capacity || !request.segments ||
                (request.extendHandle && !extended))
            throw std::invalid_argument("Invalid LTCM allocation request");
        if (extended) {
            directories[index] = slot(request.extendHandle);
        } else {
            while (next < slots && objects_[next].bytes) ++next;
            if (next == slots) {
                directoryLimit_ = DirectoryLimit::Physical;
                ++directoryMisses_;
                return reject(ReserveResult::Directory);
            }
            directories[index] = next++;
        }
        unsigned pending = (request.bytes + pageBytes - 1) / pageBytes;
        if (trial.count() + pending + (claimProgress ? 0 : pageHeadroom) > frames) {
            ++capacityMisses_;
            return reject(ReserveResult::Pages);
        }
        std::array<Run, 8> largest{};
        Run contiguous;
        const bool fast = fastSingleFrame_ && pending == 1;
        // Fast path uses a nonfull-word summary and a priority encoder within
        // the selected word. Both encoder stages and table writes are timed.
        if (fast) cost += 1;
        else { cost += frames / 64; scans_ += frames / 64; }
        if (extended) {
            const auto tail = extended->runs[extended->count - 1];
            const auto first = tail.first + tail.count;
            const auto end = first + pending;
            ++cost;
            if (end <= frames) {
                unsigned frame = first;
                while (frame < end && !trial.test(frame)) ++frame;
                if (frame == end) {
                    contiguous = {first, pending};
                    mergedTails.set(index);
                }
            }
        }
        for (unsigned frame = 0; frame < frames && !contiguous.count;) {
            if (fast && !trial.test(frame)) {
                contiguous = {frame, 1};
                ++cost;
                break;
            }
            if (trial.test(frame)) { ++frame; continue; }
            const auto first = frame;
            do { ++frame; } while (frame < frames && !trial.test(frame));
            const Run run{first, frame - first};
            ++cost;
            if (run.count >= pending) { contiguous = run; break; }
            auto place = std::find_if(largest.begin(), largest.end(),
                [&](const Run& current) { return run.count > current.count; });
            if (place != largest.end()) {
                std::move_backward(place, largest.end() - 1, largest.end());
                *place = run;
            }
        }
        auto& grant = grants[index];
        grant.bytes = request.bytes;
        grant.requestedRemaining = request.bytes;
        grant.use = request.use;
        if (contiguous.count) largest[0] = contiguous;
        else ++contiguousMisses_;
        const auto limit = extended ? (mergedTails.test(index) ? 1 : maxSegments_ - extended->count)
                                     : std::min(request.segments, maxSegments_);
        for (unsigned i = 0; pending && i < limit && largest[i].count; ++i) {
            const auto count = std::min(pending, largest[i].count);
            grant.runs[grant.count++] = {largest[i].first, count};
            for (unsigned frame = largest[i].first; frame < largest[i].first + count; ++frame)
                trial.set(frame);
            pending -= count;
        }
        if (pending) {
            ++segmentMisses_;
            return reject(ReserveResult::Segments);
        }
        if (!trialOnly) cost += grant.count + (request.bytes + pageBytes - 1) / pageBytes;
    }

    allocationAvailable_ = grantCycle = cycle_ + cost;
    allocatorBusyCycles_ += cost;
    grantCycles_ += cost;
    maxGrantCycles_ = std::max(maxGrantCycles_, cost);
    for (size_t i = 0; i < requests.size(); ++i) {
        const auto directory = directories[i];
        auto& object = objects_[directory];
        const auto extendHandle = requests[i].extendHandle;
        if (extendHandle) {
            const auto& added = grants[i];
            const auto offset = object.bytes;
            const bool wasMultiRun = object.count > 1;
            if (mergedTails.test(i)) {
                object.runs[object.count - 1].count += added.runs[0].count;
                for (auto& entry : cache_)
                    if (entry.handle == extendHandle) entry = {};
            } else {
                for (unsigned segment = 0; segment < added.count; ++segment)
                    object.runs[object.count++] = added.runs[segment];
            }
            object.bytes += added.bytes;
            object.requestedRemaining += added.bytes;
            object.extensionVisible = grantCycle;
            object.extensionOffset = offset;
            handles.push_back(extendHandle + offset);
            liveBytes_ += added.bytes;
            roleFrames_[static_cast<size_t>(object.use)] += added.bytes / pageBytes;
            multiRunObjects_ += !wasMultiRun && object.count > 1;
            if (trace_) for (unsigned segment = 0; segment < added.count; ++segment) {
                const auto run = added.runs[segment];
                trace_ << cycle_ << ",extend," << extendHandle << ',' << static_cast<unsigned>(object.use)
                       << ',' << run.first << ',' << run.count << ',' << added.bytes << ',' << grantCycle << '\n';
            }
            continue;
        }
        const auto generation = object.generation + 1;
        if (generation >= (uint64_t{1} << (63 - offsetBits - 6)))
            throw std::overflow_error("LTCM generation exhausted");
        object = grants[i];
        object.generation = generation;
        object.visible = grantCycle;
        handles.push_back(handleBit | ((generation * slots + directory) << offsetBits));
        liveBytes_ += object.bytes;
        roleFrames_[static_cast<size_t>(object.use)] += (object.bytes + pageBytes - 1) / pageBytes;
        if (object.use == Use::DMA) ++liveDmaEntries_;
        ++allocations_;
        multiRunObjects_ += object.count > 1;
        if (trace_) for (unsigned segment = 0; segment < object.count; ++segment) {
            const auto run = object.runs[segment];
            trace_ << cycle_ << ",reserve," << handles.back() << ',' << static_cast<unsigned>(object.use)
                   << ',' << run.first << ',' << run.count << ',' << object.bytes << ',' << grantCycle << '\n';
        }
    }
    if (mode == Progress::Protect) {
        progressFrames_ = trial & ~candidate;
        progressEntries_ = progress.size();
        busy_ = candidate;
    } else if (claimProgress) {
        busy_ |= trial & progressFrames_;
        progressFrames_.reset();
        progressEntries_ = 0;
    } else {
        busy_ = (progress.empty() ? trial : candidate) & ~progressFrames_;
    }
    occupied_ = busy_.count();
    peak_ = std::max(peak_, occupied_);
    peakDirectoryEntries_ = std::max(peakDirectoryEntries_, usedSlots + newEntries);
    return ReserveResult::Granted;
}

bool LTCMPageManager::hasReclaimableObject() const
{
    return std::any_of(objects_.begin(), objects_.end(),
        [](const Object& object) { return object.closing && !object.pins; });
}

const LTCMPageManager::Object* LTCMPageManager::lookup(uint64_t handle) const
{
    if (!(handle & handleBit)) return nullptr;
    const auto& object = objects_[slot(handle)];
    const auto generation = (handle & ~handleBit) >> (offsetBits + 6);
    return object.bytes && generation == object.generation ? &object : nullptr;
}

LTCMPageManager::Object& LTCMPageManager::checked(uint64_t handle)
{
    if (!lookup(handle)) throw std::logic_error("Stale or unmapped LTCM handle");
    return objects_[slot(handle)];
}

bool LTCMPageManager::valid(uint64_t handle, size_t bytes) const
{
    const auto* object = lookup(handle);
    const auto offset = handle & offsetMask;
    return object && !object->closing && bytes && offset < object->bytes &&
           bytes <= object->bytes - offset;
}

bool LTCMPageManager::ready(uint64_t handle) const
{
    const auto* object = lookup(handle);
    return object && object->visible <= cycle_ && !object->closing &&
           ((handle & offsetMask) < object->extensionOffset || object->extensionVisible <= cycle_);
}

size_t LTCMPageManager::pin(uint64_t handle, size_t bytes, std::array<Span, 8>& spans,
                            uint64_t& readyCycle)
{
    if (!valid(handle, bytes)) throw std::logic_error("Invalid LTCM access");
    auto& object = checked(handle);
    const size_t offsetEnd = (handle & offsetMask) + bytes;
    if (!ready(handle) || (offsetEnd > object.extensionOffset && object.extensionVisible > cycle_) ||
        inFlight_ >= ports_) {
        ++translationBackpressure_;
        return 0;
    }
    size_t offset = handle & offsetMask;
    const uint64_t key = handle & ~offsetMask;
    size_t count = 0;
    uint64_t lookups = 0;
    while (bytes) {
        auto it = std::find_if(cache_.begin(), cache_.end(), [&](const CacheEntry& entry) {
            return entry.handle == key && offset >= entry.logical &&
                   offset - entry.logical < entry.span.bytes;
        });
        if (it != cache_.end()) ++cacheHits_;
        else {
            size_t logical = 0;
            for (unsigned index = 0; index < object.count; ++index) {
                const auto run = object.runs[index];
                const auto length = run.count * pageBytes;
                ++lookups;
                if (offset - logical < length) {
                    auto& entry = cache_[replace_++ % cache_.size()];
                    entry = {key, logical, {run.first * pageBytes, length}};
                    it = cache_.begin() + (&entry - cache_.data());
                    break;
                }
                logical += length;
            }
        }
        if (it == cache_.end()) throw std::logic_error("Missing LTCM mapping");
        const auto skip = offset - it->logical;
        const auto length = std::min(bytes, it->span.bytes - skip);
        spans[count++] = {it->span.physical + skip, length};
        bytes -= length;
        offset += length;
    }
    lookupAvailable_ = std::max(cycle_, lookupAvailable_) + std::max<uint64_t>(1, lookups);
    // Do not expose a cache fill before the lookup queue reaches it.
    readyCycle = lookupAvailable_;
    ++translated_;
    ++object.pins;
    ++inFlight_;
    return count;
}

void LTCMPageManager::unpin(uint64_t handle)
{
    auto& object = checked(handle);
    if (!object.pins) throw std::logic_error("Unbalanced LTCM pin");
    --object.pins;
    --inFlight_;
}

void LTCMPageManager::close(uint64_t handle)
{
    auto& object = checked(handle);
    if (object.closing || (handle & offsetMask)) throw std::logic_error("Duplicate LTCM close");
    object.closing = true;
    if (object.use == Use::DMA) --liveDmaEntries_;
    ++closes_;
}

void LTCMPageManager::tick(uint64_t cycle)
{
    occupiedArea_ += (cycle - cycle_) * occupied_ * pageBytes;
    payloadArea_ += (cycle - cycle_) * liveBytes_;
    for (size_t i = 0; i < roleFrames_.size(); ++i)
        roleArea_[i] += (cycle - cycle_) * roleFrames_[i] * pageBytes;
    cycle_ = cycle;
    size_t budget = 1;
    for (auto& object : objects_) {
        if (!object.closing || object.pins || !budget) continue;
        auto& run = object.runs[object.count - 1];
        const auto frame = run.first + --run.count;
        busy_.reset(frame);
        if (trace_) {
            const auto directory = &object - objects_.data();
            const auto handle = handleBit | ((object.generation * slots + directory) << offsetBits);
            trace_ << cycle_ << ",free," << handle << ',' << static_cast<unsigned>(object.use)
                   << ',' << frame << ",1,0," << cycle_ << '\n';
        }
        --occupied_;
        ++reclaimedFrames_;
        --roleFrames_[static_cast<size_t>(object.use)];
        const size_t payload = (object.requestedRemaining - 1) % pageBytes + 1;
        object.requestedRemaining -= payload;
        liveBytes_ -= payload;
        --budget;
        if (!run.count) --object.count;
        if (!object.count) {
            object.bytes = 0;
            object.closing = false;
        }
    }
}

void LTCMPageManager::report(std::ostream& out, unsigned worker) const
{
    out << worker << ',' << cycle_ << ',' << occupied_ << ',' << peak_ << ','
        << occupiedArea_ << ',' << payloadArea_ << ',' << allocations_ << ',' << closes_
        << ',' << capacityMisses_ << ',' << directoryMisses_ << ',' << contiguousMisses_
        << ',' << segmentMisses_ << ',' << scans_ << ',' << translated_ << ','
        << cacheHits_ << ',' << translationBackpressure_
        << ',' << allocatorBusyCycles_ << ',' << allocationBackpressure_;
    for (auto area : roleArea_) out << ',' << area;
    out << ',' << grantCycles_ << ',' << maxGrantCycles_ << ',' << multiRunObjects_
        << ',' << peakDirectoryEntries_;
    out << '\n';
}

void LTCMPageManager::enableTrace(const std::string& path)
{
    trace_.open(path);
    if (!trace_) throw std::runtime_error("Unable to open LTCM ownership trace");
    trace_ << "cycle,event,handle,use,physical_first_frame,frames,requested_bytes,grant_cycle\n";
}

void LTCMPageManager::directorySnapshot(std::ostream& out) const
{
    std::array<unsigned, 8> entriesByUse{};
    unsigned closing = 0, reclaimable = 0, pagesBeforeNextEntry = 0;
    for (const auto& object : objects_) {
        if (!object.bytes) continue;
        ++entriesByUse[static_cast<size_t>(object.use)];
        if (!object.closing) continue;
        ++closing;
        if (object.pins) continue;
        if (!reclaimable)
            for (unsigned index = 0; index < object.count; ++index)
                pagesBeforeNextEntry += object.runs[index].count;
        ++reclaimable;
    }
    out << occupied_ << ',' << closing << ',' << reclaimable << ',' << pagesBeforeNextEntry;
    for (auto count : entriesByUse) out << ',' << count;
    out << ',';
    const char* separator = "";
    for (size_t index = 0; index < objects_.size(); ++index) {
        const auto& object = objects_[index];
        if (!object.closing) continue;
        out << separator << (handleBit | ((object.generation * slots + index) << offsetBits));
        separator = "|";
    }
}

void LTCMPageManager::frameSnapshot(std::ostream& out) const
{
    for (const auto frames : roleFrames_) out << ',' << frames;
}

}
