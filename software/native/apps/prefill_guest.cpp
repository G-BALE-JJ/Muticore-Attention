#include <sst/elements/golem/isa/xtilemc_isa.h>

int main() {
    // The simulator has preloaded one request in device descriptor slot zero.
    constexpr uint64_t slot = 0;
    constexpr uint64_t descriptorBytes = sizeof(uint64_t);
    int64_t token;
    asm volatile("fence rw, w\n.insn r 0x0b, %3, %4, %0, %1, %2"
        : "=r"(token) : "r"(slot), "r"(descriptorBytes),
          "i"(XTileMC::kFunct3Submit), "i"(XTileMC::kFunc7Submit) : "memory");
    if (token <= 0) return 1;
    uint64_t status;
    asm volatile(".insn r 0x0b, %2, %3, %0, %1, x0\nfence r, rw"
        : "=r"(status) : "r"(token), "i"(XTileMC::kFunct3Wait),
          "i"(XTileMC::kFunc7Wait) : "memory");
    return status == uint64_t(XTileMC::Status::Success) ? 0 : 2;
}
