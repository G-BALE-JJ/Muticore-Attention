#ifndef GOLEM_LTCM_H
#define GOLEM_LTCM_H
#include <sst/elements/golem/globalmemory/globalmemory.h>
namespace SST { namespace Golem {
// LTCM includes the existing GM SRAM and private TE/SFU SRAM regions.
// This endpoint implements the GM region of LTCM. The existing implementation also owns the
// DMA/NoC endpoint; this name adds no storage, ports, queues or timing changes.
using LTCMAPI = GlobalMemoryAPI;
class LTCM : public GlobalMemoryImplement {
public:
    SST_ELI_REGISTER_SUBCOMPONENT(LTCM,"golem","LTCM",
        SST_ELI_ELEMENT_VERSION(1,0,0),"Worker LTCM with existing DMA/NoC endpoint",
        SST::Golem::GlobalMemoryAPI)
    LTCM(ComponentId_t id,Params& params):GlobalMemoryImplement(id,params) {}
};
}}
#endif
