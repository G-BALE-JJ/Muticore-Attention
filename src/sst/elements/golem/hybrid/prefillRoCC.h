#ifndef GOLEM_HYBRID_PREFILL_ROCC_H
#define GOLEM_HYBRID_PREFILL_ROCC_H

#include <sst/elements/golem/isa/xtilemc_isa.h>
#include <sst/elements/vanadis/rocc/vroccinterface.h>
#include <sst/core/event.h>
#include <sst/core/link.h>
#include <memory>

namespace SST::Golem::Hybrid {

class PrefillSubmitEvent : public Event {
public:
    ImplementSerializable(SST::Golem::Hybrid::PrefillSubmitEvent)
};

class PrefillRoCC : public Vanadis::VanadisRoCCInterface {
public:
    SST_ELI_REGISTER_SUBCOMPONENT(PrefillRoCC, "hybrid", "PrefillRoCC",
        SST_ELI_ELEMENT_VERSION(1,0,0), "One preloaded Prefill request", SST::Vanadis::VanadisRoCCInterface)
    SST_ELI_DOCUMENT_PORTS({"prefill", "Submit and first-token completion", {}})

    PrefillRoCC(ComponentId_t id, Params& params) : VanadisRoCCInterface(id, params) {
        prefill = configureLink("prefill", "1ns",
            new Event::Handler2<PrefillRoCC, &PrefillRoCC::complete>(this));
    }

    bool RoCCFull() override { return bool(command); }
    bool isBusy() override { return bool(command); }
    size_t roccQueueSize() override { return command ? 1 : 0; }
    void init(unsigned int) override {}

    void push(Vanadis::RoCCCommand* value) override {
        stat_rocc_issued->addData(1);
        command.reset(value);
    }

    Vanadis::RoCCResponse* respond() override { return response.release(); }

    void tick(uint64_t) override {
        if (!command || response) return;
        using XTileMC::Status;
        const auto& inst = *command->inst;
        if (inst.func7 == XTileMC::kFunc7Submit && inst.xd && inst.xs1 && inst.xs2) {
            if (command->rs1 != 0 || command->rs2 != sizeof(uint64_t)) {
                reply(XTileMC::submitError(Status::InvalidDescriptor));
            } else if (submitted) {
                reply(XTileMC::submitError(Status::QueueFull));
            } else {
                submitted = active = true;
                prefill->send(new PrefillSubmitEvent);
                std::printf("[PREFILL_ROCC] submit_tick=%" PRIu64 "\n", getCurrentSimCycle());
                reply(1);
            }
        } else if (inst.func7 == XTileMC::kFunc7Wait && inst.xd && inst.xs1 && !inst.xs2) {
            if (command->rs1 != 1 || !active) {
                reply(uint64_t(Status::BadToken));
            } else if (completed) {
                active = false;
                std::printf("[PREFILL_ROCC] wait_reply_tick=%" PRIu64 "\n", getCurrentSimCycle());
                reply(uint64_t(Status::Success));
            }
        } else {
            reply(XTileMC::submitError(Status::Unsupported));
        }
    }

private:
    void complete(Event* event) {
        delete event;
        completed = true;
    }

    void reply(uint64_t value) {
        response = std::make_unique<Vanadis::RoCCResponse>(
            command->inst->rd, value, command->cmd_id, command->hw_thread);
        command.reset();
    }

    Link* prefill = nullptr;
    bool submitted = false;
    bool active = false;
    bool completed = false;
    std::unique_ptr<Vanadis::RoCCCommand> command;
    std::unique_ptr<Vanadis::RoCCResponse> response;
};

} // namespace SST::Golem::Hybrid
#endif
