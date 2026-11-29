#include <sst/elements/golem/hybrid/control.h>
#include <sst/elements/golem/fp16.h>
#include <sst/elements/golem/tileunit/hostProjection.h>
#include <sst/elements/golem/tileunit/tileUnit.h>
#include <cassert>
#include <cmath>
#include <functional>
#include <random>
using namespace SST::Golem::Hybrid;
void rejects(std::function<void()> f){bool failed=false;try{f();}catch(const std::exception&){failed=true;}assert(failed);}
static void testControl(){
 Managers m(3);assert(m.workers()==12&&m.owner(7)==1);
 m.begin(0,Mode::Prefill,0);m.begin(9,Mode::Prefill,0);
 rejects([&]{m.begin(0,Mode::Prefill,0);});rejects([&]{m.begin(1,Mode::Decode,0);});
 rejects([&]{m.switchAll(Mode::Decode,true);});m.complete(0,0);rejects([&]{m.complete(0,0);});m.complete(9,0);
 rejects([&]{m.switchAll(Mode::Decode,false);});m.switchAll(Mode::Decode,true);assert(m.generation()==1);
 for(unsigned i=0;i<12;++i)assert(m.mode(i)==Mode::Decode);
 rejects([&]{m.begin(2,Mode::Prefill,1);});rejects([&]{m.begin(2,Mode::Decode,0);});
 m.begin(2,Mode::Decode,1);rejects([&]{m.complete(2,0);});m.complete(2,1);
 rejects([&]{m.switchAll(Mode::Prefill,true);});
 Managers split(2);split.switchManager(1,Mode::Decode,true);
 assert(split.mode(0)==Mode::Prefill&&split.mode(4)==Mode::Decode);
 rejects([&]{split.switchAll(Mode::Decode,true);});
 split.begin(4,Mode::Decode,1);rejects([&]{split.switchManager(0,Mode::Decode,true);});split.complete(4,1);
 split.switchManager(0,Mode::Decode,true);assert(split.mode(0)==Mode::Decode);
 Managers concurrent(1);
 concurrent.begin(0,Mode::Prefill,0);
 concurrent.begin(0,Mode::Prefill,0,true);
 assert(!concurrent.drained());
 concurrent.complete(0,0);
 assert(!concurrent.drained());
 rejects([&]{concurrent.switchAll(Mode::Decode,true);});
 rejects([&]{concurrent.begin(0,Mode::Prefill,0);});
 rejects([&]{concurrent.complete(0,1);});
 concurrent.complete(0,0);assert(concurrent.drained());
 rejects([&]{concurrent.complete(0,0);});
 concurrent.switchAll(Mode::Decode,true);
 KVLayout kv{0x10000,0x50000,2,2,17,64};kv.validate();
 auto first=kv.address(false,1,1,0);auto append=kv.address(false,1,1,5);
 assert(append-first==5*64*2);assert(kv.address(false,1,1,0)==first);
 rejects([&]{kv.address(true,0,0,17);});rejects([&]{kv.address(true,2,0,0);});
 KVLayout overlap{0x10000,0x10002,1,1,17,64};rejects([&]{overlap.validate();});
}

static void testFp16Underflow() {
    using SST::Golem::golem_float_to_fp16;
    const float midpoint = std::ldexp(1.f, -25);
    assert(golem_float_to_fp16(midpoint) == 0);
    assert(golem_float_to_fp16(std::nextafter(midpoint, 1.f)) == 1);
    assert(golem_float_to_fp16(std::nextafter(midpoint, 0.f)) == 0);
    assert(golem_float_to_fp16(-std::nextafter(midpoint, 1.f)) == 0x8001);
    assert(golem_float_to_fp16(std::ldexp(1.5f, -25)) == 1);
}

static void testHostProjection() {
#if defined(__x86_64__) && defined(__GNUC__)
    using namespace SST::Golem;
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("f16c")) return;

    std::mt19937 random(11);
    std::uniform_int_distribution<uint32_t> bits(0, 0xfbff);
    auto sample = [&]() {
        GolemFp16 value;
        value.bits = bits(random);
        if ((value.bits & 0x7c00) == 0x7c00) value.bits = 0;
        return float(value);
    };
    float matrix[64 * 64], input[64], output[64];
    TileUnit<float> tu(64);
    for (uint32_t trial = 0; trial < 400; ++trial) {
        for (float& value : matrix) value = sample();
        for (float& value : input) value = sample();
        const uint32_t columns = 1 + trial % 64;
        hostProjectionDots(matrix, input, output, 64, 64, columns);
        for (uint32_t row = 0; row < 64; ++row) {
            const GolemFp16 simd(output[row]);
            const GolemFp16 scalar(tu.projectionDot(row, matrix + row * 64, input, columns));
            assert(simd.bits == scalar.bits ||
                   (std::isnan(float(simd)) && std::isnan(float(scalar))));
        }
    }
#endif
}

int main() {
    testControl();
    testFp16Underflow();
    testHostProjection();
}
