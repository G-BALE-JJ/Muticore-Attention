#include <sst/elements/golem/ltcm/ltcmManager.h>

#include <ostream>
#include <stdexcept>

namespace SST::Golem {

LTCMPageManager::LTCMPageManager(ComponentId_t id, Params& params)
    : LTCMManager(id, params), pageBytes_(params.find<size_t>("page_bytes", pageBytes)),
      maxSegments_(params.find<unsigned>("max_segments", 8)),
      fastSingleFrame_(params.find<int>("fast_single_frame", 1) != 0),
      rtlTiming_(params.find<bool>("rtl_timing", false)),
      ports_(params.find<unsigned>("ports", 64))
{
    const auto entries = params.find<size_t>("directory_entries", slots);
    const auto encoding = params.find<std::string>("length_encoding", "bytes");
    if (!maxSegments_ || maxSegments_ > 8 || !ports_ || !entries || entries > maxSlots ||
        (pageBytes_ != 1024 && pageBytes_ != 2048 && pageBytes_ != 4096) ||
        (encoding != "bytes" && encoding != "tail"))
        throw std::invalid_argument("Invalid LTCM manager parameters");
    if (rtlTiming_ && (entries != slots || pageBytes_ != pageBytes || encoding != "bytes" ||
                      (maxSegments_ != 4 && maxSegments_ != 8) || !fastSingleFrame_ || ports_ != 64))
        throw std::invalid_argument("RTL timing requires 4 KiB, 64 entries, 4 or 8 segments, and exact bounds");
    frames_ = capacity / pageBytes_;
    for (size_t frame = 0; frame < frames_; ++frame) usableFrames_.set(frame);
    for (size_t value = entries - 1; value; value >>= 1) ++slotBits_;
    slotMask_ = (1u << slotBits_) - 1;
    tailLength_ = encoding == "tail";
    objects_.resize(entries);
}

uint64_t LTCMPageManager::makeHandle(size_t directory, uint64_t generation) const
{
    return handleBit | (((generation << slotBits_) | directory) << offsetBits);
}

size_t LTCMPageManager::logicalBytes(const Object& object) const
{
    if (!tailLength_) return object.length;
    size_t pages = 0;
    for (unsigned i = 0; i < object.count; ++i) pages += object.runs[i].count;
    return pages * pageBytes_ - object.length;
}

void LTCMPageManager::setLength(Object& object, size_t bytes) const
{
    object.length = tailLength_ ? (pageBytes_ - bytes % pageBytes_) % pageBytes_ : bytes;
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
    if (!canReserve()) { ++allocationBackpressure_; return ReserveResult::Busy; }
    const auto slots = objects_.size();
    const auto requestCount = requests.size() + progress.size();
    if (rtlTiming_ && requestCount > 16)
        throw std::invalid_argument("LTCM RTL descriptor transaction exceeds 16 requests");
    std::bitset<maxSlots> extending;
    for (const auto& request : requests) {
        if (!request.extendHandle) continue;
        const auto* existing = lookup(request.extendHandle);
        const auto directory = slot(request.extendHandle);
        if (!existing || (request.extendHandle & offsetMask) || existing->closing ||
                extending.test(directory) || mode != Progress::Check || request.use != Use::Output ||
                existing->use != Use::Output || logicalBytes(*existing) % pageBytes_ ||
                request.bytes % pageBytes_ || request.bytes > capacity - logicalBytes(*existing))
            throw std::invalid_argument("Invalid LTCM output extension");
        extending.set(directory);
    }
    const size_t newEntries = requests.size() - extending.count();
    if (requestCount > slots || (mode == Progress::Protect && (progressEntries_ || progress.empty())) ||
        (claimProgress && (!progressEntries_ || !progress.empty() || requests.size() != progressEntries_))) {
        throw std::invalid_argument("Invalid LTCM progress transaction");
    }
    const auto protectedEntries = claimProgress ? 0 : progressEntries_;
    if (claimProgress && borrowedFrames_) {
        if (rtlTiming_) allocationAvailable_ = cycle_ + 1;
        ++capacityMisses_;
        return ReserveResult::Pages;
    }
    if (protectedEntries && requests.front().use != Use::DMA) {
        pageHeadroom = std::max<size_t>(1, pageHeadroom);
        directoryHeadroom = std::max<size_t>(1, directoryHeadroom);
    }
    pageHeadroom = std::min(pageHeadroom, capacity / pageBytes) * (pageBytes / pageBytes_);

    const auto usedSlots = std::count_if(objects_.begin(), objects_.end(),
        [](const Object& object) { return object.count != 0; });
    // Headroom prevents opportunistic objects from consuming the directory
    // entries required for already admitted work and DMA progress.
    if (usedSlots + newEntries + progress.size() + protectedEntries + directoryHeadroom > slots) {
        if (rtlTiming_) allocationAvailable_ = cycle_ + 1;
        if (usedSlots + newEntries > slots) directoryLimit_ = DirectoryLimit::Physical;
        else if (usedSlots + newEntries + progress.size() + protectedEntries > slots) directoryLimit_ = DirectoryLimit::Workspace;
        else directoryLimit_ = DirectoryLimit::Headroom;
        ++directoryMisses_;
        return ReserveResult::Directory;
    }
    auto trial = claimProgress ? usableFrames_ & ~progressFrames_ : busy_ | progressFrames_;
    auto candidate = trial;
    auto loans = busy_ & progressFrames_;
    std::array<Object, maxSlots> grants{};
    std::array<unsigned, maxSlots> directories{};
    unsigned next = 0;
    // Each scan visits the bitmap words and examines one free run per cycle.
    uint64_t cost = 0;
    auto reject = [&](ReserveResult result) {
        allocatorBusyCycles_ += std::max<uint64_t>(1, cost);
        allocationAvailable_ = cycle_ + (rtlTiming_ ? cost + 1 : std::max<uint64_t>(1, cost));
        return result;
    };

    std::bitset<maxSlots> mergedTails;
    for (size_t index = 0; index < requestCount; ++index) {
        if (rtlTiming_) ++cost; // Descriptor handshake and capacity check.
        const bool trialOnly = index >= requests.size();
        if (index == requests.size()) candidate = trial;
        const auto& request = trialOnly ? progress[index - requests.size()] : requests[index];
        const auto* extended = !trialOnly && request.extendHandle ? lookup(request.extendHandle) : nullptr;
        if (!request.bytes || request.bytes > capacity || !request.segments ||
                (request.extendHandle && !extended) ||
                (request.borrow && (trialOnly || mode != Progress::Check || extended || !protectedEntries)))
            throw std::invalid_argument("Invalid LTCM allocation request");
        if (extended) {
            directories[index] = slot(request.extendHandle);
        } else {
            while (next < slots && objects_[next].count) ++next;
            if (next == slots) {
                directoryLimit_ = DirectoryLimit::Physical;
                ++directoryMisses_;
                return reject(ReserveResult::Directory);
            }
            directories[index] = next++;
        }
        const auto requestedFrames = (request.bytes + pageBytes_ - 1) / pageBytes_;
        unsigned pending = requestedFrames;
        if ((request.borrow && pending > progressFrames_.count() - loans.count()) ||
                trial.count() + (request.borrow ? 0 : pending) + (claimProgress ? 0 : pageHeadroom) > frames_) {
            ++capacityMisses_;
            return reject(ReserveResult::Pages);
        }
        std::array<Run, 8> largest{};
        Run contiguous;
        const auto allocationMask = request.borrow ? loans | ~progressFrames_ : trial;
        const bool fast = fastSingleFrame_ && pending == 1;
        // Fast path uses a nonfull-word summary and a priority encoder within
        // the selected word. Both encoder stages and table writes are timed.
        if (rtlTiming_ || fast) ++cost;
        else { cost += frames_ / 64; scans_ += frames_ / 64; }
        if (extended) {
            const auto tail = extended->runs[extended->count - 1];
            const auto first = tail.first + tail.count;
            const auto end = first + pending;
            if (!rtlTiming_) ++cost; // RTL handles the adjacent-tail check in PREPARE.
            if (end <= frames_) {
                unsigned frame = first;
                while (frame < end && !trial.test(frame)) ++frame;
                if (frame == end) {
                    contiguous = {first, pending};
                    mergedTails.set(index);
                }
            }
        }
        for (unsigned frame = 0; frame < frames_ && !contiguous.count;) {
            if (fast && !allocationMask.test(frame)) {
                contiguous = {frame, 1};
                ++cost;
                break;
            }
            if (allocationMask.test(frame)) { ++frame; continue; }
            const auto first = frame;
            do { ++frame; } while (frame < frames_ && !allocationMask.test(frame));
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
        setLength(grant, request.bytes);
        grant.use = request.use;
        if (contiguous.count) largest[0] = contiguous;
        else {
            ++contiguousMisses_;
            if (rtlTiming_) ++cost; // Empty run ends the scan.
        }
        const auto limit = extended ? (mergedTails.test(index) ? 1 : maxSegments_ - extended->count)
                                     : std::min(request.segments, maxSegments_);
        for (unsigned i = 0; pending && i < limit && largest[i].count; ++i) {
            const auto count = std::min(pending, largest[i].count);
            grant.runs[grant.count++] = {largest[i].first, count};
            for (unsigned frame = largest[i].first; frame < largest[i].first + count; ++frame)
                (request.borrow ? loans : trial).set(frame);
            pending -= count;
            if (rtlTiming_) ++cost; // Apply one selected run to the trial bitmap.
        }
        if (pending) {
            ++segmentMisses_;
            if (rtlTiming_) ++cost; // PICK detects the exhausted segment budget.
            return reject(ReserveResult::Segments);
        }
        if (rtlTiming_) ++cost; // Stage the descriptor result.
        else if (!trialOnly) cost += grant.count + requestedFrames;
    }

    if (rtlTiming_) cost += requests.size() + 1; // Directory commits and publication.
    grantCycle = cycle_ + cost;
    allocationAvailable_ = grantCycle + rtlTiming_;
    allocatorBusyCycles_ += cost;
    grantCycles_ += cost;
    maxGrantCycles_ = std::max(maxGrantCycles_, cost);
    for (size_t i = 0; i < requests.size(); ++i) {
        const auto directory = directories[i];
        auto& object = objects_[directory];
        const auto& request = requests[i];
        const auto extendHandle = request.extendHandle;
        if (extendHandle) {
            const auto& added = grants[i];
            const auto offset = logicalBytes(object);
            const bool wasMultiRun = object.count > 1;
            if (mergedTails.test(i)) {
                object.runs[object.count - 1].count += added.runs[0].count;
                for (auto& entry : cache_)
                    if (entry.handle == extendHandle) entry = {};
            } else {
                for (unsigned segment = 0; segment < added.count; ++segment)
                    object.runs[object.count++] = added.runs[segment];
            }
            setLength(object, offset + request.bytes);
            object.extensionVisible = grantCycle;
            object.extensionOffset = offset;
            handles.push_back(extendHandle + offset);
            liveBytes_ += request.bytes;
            roleFrames_[static_cast<size_t>(object.use)] += request.bytes / pageBytes_;
            multiRunObjects_ += !wasMultiRun && object.count > 1;
            if (trace_) for (unsigned segment = 0; segment < added.count; ++segment) {
                const auto run = added.runs[segment];
                trace_ << cycle_ << ",extend," << extendHandle << ',' << static_cast<unsigned>(object.use)
                       << ',' << run.first << ',' << run.count << ',' << request.bytes << ',' << grantCycle << '\n';
            }
            continue;
        }
        const auto generation = object.generation + 1;
        if (generation >= (uint64_t{1} << (63 - offsetBits - slotBits_)))
            throw std::overflow_error("LTCM generation exhausted");
        object = grants[i];
        object.generation = generation;
        object.visible = grantCycle;
        handles.push_back(makeHandle(directory, generation));
        liveBytes_ += request.bytes;
        roleFrames_[static_cast<size_t>(object.use)] += (request.bytes + pageBytes_ - 1) / pageBytes_;
        if (object.use == Use::DMA) ++liveDmaEntries_;
        ++allocations_;
        multiRunObjects_ += object.count > 1;
        if (trace_) for (unsigned segment = 0; segment < object.count; ++segment) {
            const auto run = object.runs[segment];
            trace_ << cycle_ << ",reserve," << handles.back() << ',' << static_cast<unsigned>(object.use)
                   << ',' << run.first << ',' << run.count << ',' << request.bytes << ',' << grantCycle << '\n';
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
        busy_ = ((progress.empty() ? trial : candidate) & ~progressFrames_) | loans;
    }
    borrowedFrames_ = loans.count();
    occupied_ = busy_.count();
    peak_ = std::max(peak_, occupied_);
    peakDirectoryEntries_ = std::max(peakDirectoryEntries_, usedSlots + newEntries);
    return ReserveResult::Granted;
}

LTCMManager::Available LTCMPageManager::available() const
{
    const auto used = std::count_if(objects_.begin(), objects_.end(),
        [](const Object& object) { return object.count != 0; });
    const auto borrowable = progressFrames_.count() - borrowedFrames_;
    return {frames_ - occupied_ - borrowable,
            objects_.size() - used - progressEntries_, progressEntries_ != 0, borrowable};
}

bool LTCMPageManager::hasReclaimableObject() const
{
    return std::any_of(objects_.begin(), objects_.end(),
        [](const Object& object) { return object.closing && !object.pins; });
}

const LTCMPageManager::Object* LTCMPageManager::lookup(uint64_t handle) const
{
    const auto directory = slot(handle);
    if (!(handle & handleBit) || directory >= objects_.size()) return nullptr;
    const auto& object = objects_[directory];
    const auto generation = (handle & ~handleBit) >> (offsetBits + slotBits_);
    return object.count && generation == object.generation ? &object : nullptr;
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
    if (!object || object->closing || !bytes) return false;
    const auto end = logicalBytes(*object);
    return offset < end && bytes <= end - offset;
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
        inFlight_ >= ports_ || (rtlTiming_ && lookupAvailable_ >= cycle_ && lookupAvailable_ != 0)) {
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
        if (it != cache_.end()) {
            ++cacheHits_;
            if (rtlTiming_) ++lookups;
        }
        else {
            size_t logical = 0;
            for (unsigned index = 0; index < object.count; ++index) {
                const auto run = object.runs[index];
                const auto length = run.count * pageBytes_;
                ++lookups;
                if (offset - logical < length) {
                    auto& entry = cache_[replace_++ % cache_.size()];
                    entry = {key, logical, {run.first * pageBytes_, length}};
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
    occupiedArea_ += (cycle - cycle_) * occupied_ * pageBytes_;
    borrowedArea_ += (cycle - cycle_) * borrowedFrames_ * pageBytes_;
    payloadArea_ += (cycle - cycle_) * liveBytes_;
    for (size_t i = 0; i < roleFrames_.size(); ++i)
        roleArea_[i] += (cycle - cycle_) * roleFrames_[i] * pageBytes_;
    cycle_ = cycle;
    reclaimedThisCycle_ = false;
    if (rtlTiming_ && cycle_ < allocationAvailable_) return;
    size_t budget = 1;
    for (auto& object : objects_) {
        if (!object.closing || object.pins || !budget) continue;
        auto& run = object.runs[object.count - 1];
        const auto frame = run.first + --run.count;
        busy_.reset(frame);
        if (progressFrames_.test(frame)) --borrowedFrames_;
        if (trace_) {
            const auto directory = &object - objects_.data();
            const auto handle = makeHandle(directory, object.generation);
            trace_ << cycle_ << ",free," << handle << ',' << static_cast<unsigned>(object.use)
                   << ',' << frame << ",1,0," << cycle_ << '\n';
        }
        --occupied_;
        ++reclaimedFrames_;
        reclaimedThisCycle_ = true;
        --roleFrames_[static_cast<size_t>(object.use)];
        const size_t payload = tailLength_ ? pageBytes_ - object.length
                                           : (object.length - 1) % pageBytes_ + 1;
        object.length = tailLength_ ? 0 : object.length - payload;
        liveBytes_ -= payload;
        --budget;
        if (!run.count) --object.count;
        if (!object.count) object.closing = false;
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
        << ',' << peakDirectoryEntries_ << ',' << borrowedArea_;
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
        if (!object.count) continue;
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
        out << separator << makeHandle(index, object.generation);
        separator = "|";
    }
}

void LTCMPageManager::frameSnapshot(std::ostream& out) const
{
    for (const auto frames : roleFrames_) out << ',' << frames;
}

}
