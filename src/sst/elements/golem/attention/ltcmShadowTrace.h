#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
namespace SST { namespace Golem {
// Passive binary evidence. Native SST ticks; ten little-endian uint64 fields
// on the supported x86 host. No payload, queue or simulated event is added.
static inline bool ltcmShadowEnabled() {
    static const bool enabled = std::getenv("GOLEM_LTCM_BLOCK_TRACE") != nullptr;
    return enabled;
}
static inline void ltcmShadowInterval(uint64_t core, uint64_t kind, uint64_t request,
        uint64_t client, uint64_t submit, uint64_t start, uint64_t done,
        uint64_t address, uint64_t bytes, bool ok=true) {
    if (!ltcmShadowEnabled()) return;
    static FILE* file=[] {
        auto* f=std::fopen(std::getenv("GOLEM_LTCM_BLOCK_TRACE"),"wb");
        if(!f)throw std::runtime_error("cannot open LTCM block trace");
        return f;
    }();
    const uint64_t row[]={core,kind,request,client,submit,start,done,address,bytes,uint64_t(ok)};
    if(std::fwrite(row,sizeof(row),1,file)!=1)throw std::runtime_error("LTCM block trace write failed");
}
}}
