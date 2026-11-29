#ifndef SST_GOLEM_RESOURCE_TRACE_H
#define SST_GOLEM_RESOURCE_TRACE_H

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>
#include <sstream>
#include <utility>
#include <algorithm>
#include <stdexcept>

namespace SST { namespace Golem {

// One completed interval, in SST core ticks, at the resource that actually
// schedules it. IDs are scoped by (core, domain, resource). No model timing,
// request IDs, callback order, or payload storage is changed by tracing.
inline bool resourceTraceEnabled() {
    static const bool enabled = []() {
        const char* value = std::getenv("GOLEM_CRITICAL_PATH_TRACE");
        return value != nullptr && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

// Output-only filters. Window endpoints are accelerator cycles; the default
// tick conversion matches the canonical 1-ps / 1-GHz hybrid configuration.
inline bool resourceTraceLocationSelected(int64_t core,uint64_t submit,uint64_t done) {
    static const std::vector<int64_t> cores=[] {
        std::vector<int64_t> out;const char* env=std::getenv("GOLEM_RESOURCE_TRACE_CORES");
        std::stringstream s(env?env:"");std::string item;
        while(std::getline(s,item,','))if(!item.empty())out.push_back(std::stoll(item));
        return out;
    }();
    if(!cores.empty()&&std::find(cores.begin(),cores.end(),core)==cores.end())return false;
    static const uint64_t tpc=[] {const char* s=std::getenv("GOLEM_RESOURCE_TRACE_TICKS_PER_CYCLE");return s?std::stoull(s):1000ull;}();
    static const std::vector<std::pair<uint64_t,uint64_t>> windows=[] {
        std::vector<std::pair<uint64_t,uint64_t>> out;const char* env=std::getenv("GOLEM_RESOURCE_TRACE_CYCLE_WINDOWS");
        std::stringstream s(env?env:"");std::string item;
        while(std::getline(s,item,',')){auto p=item.find(':');if(p==std::string::npos)throw std::invalid_argument("trace window must be begin:end");
            auto a=std::stoull(item.substr(0,p)),b=std::stoull(item.substr(p+1));if(b<=a)throw std::invalid_argument("empty trace window");out.emplace_back(a,b);}
        return out;
    }();
    if(windows.empty())return true;
    for(auto w:windows)if(submit<w.second*tpc&&done>=w.first*tpc)return true;
    return false;
}

inline void traceResourceInterval(const char* domain, const char* resource,
        int64_t core, uint64_t request, uint64_t tag, uint64_t generation,
        uint64_t submit, uint64_t start, uint64_t done, uint64_t visible,
        uint64_t bytes, uint64_t depth, uint64_t address = 0,
        int64_t client = -1, int64_t traffic = -1, bool ok = true) {
    if (!resourceTraceEnabled()) return;
    static const bool computeOnly = []() {
        const char* value = std::getenv("GOLEM_RESOURCE_TRACE_COMPUTE_ONLY");
        return value && std::string(value) == "1";
    }();
    if (computeOnly && (std::string_view(domain) != "array" || std::string_view(resource) != "compute")) return;
    if (!resourceTraceLocationSelected(core,submit,visible)) return;
    // Optional output filtering retains phase/control records and permits
    // experiment matrices without tens of GiB of per-lane SFU/HBM logs.
    static const std::string domains = []() {
        const char* value = std::getenv("GOLEM_RESOURCE_TRACE_DOMAINS");
        return value ? std::string(",") + value + "," : std::string();
    }();
    if (!domains.empty() && domains.find(std::string(",") + domain + ",") == std::string::npos) return;
    std::printf("[RESOURCE_INTERVAL] domain=%s resource=%s core=%lld request=%llu tag=%llu generation=%llu submit_tick=%llu start_tick=%llu done_tick=%llu visible_tick=%llu bytes=%llu queue_depth=%llu address=%llu client=%lld traffic=%lld ok=%u\n",
        domain, resource, (long long)core, (unsigned long long)request,
        (unsigned long long)tag, (unsigned long long)generation,
        (unsigned long long)submit, (unsigned long long)start,
        (unsigned long long)done, (unsigned long long)visible,
        (unsigned long long)bytes, (unsigned long long)depth,
        (unsigned long long)address, (long long)client, (long long)traffic,
        ok ? 1u : 0u);
}

} }
#endif
