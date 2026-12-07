#include <sst/elements/golem/hybrid/residentTensor.h>

#include <cassert>

using namespace SST::Golem::Hybrid;

int main()
{
    constexpr uint64_t input = 0x1000;
    constexpr uint64_t stride = 256;
    constexpr uint64_t local = 0x8000;
    using Source = PrefillInputSource;

    assert(prefillInputPlacement({}, input, 2, stride).source == Source::Hbm);

    ResidentTensor gap{0, local, 0, input + 128, 1, 64, 128, 2, 2};
    assert(prefillInputPlacement({gap}, input, 2, stride).source == Source::HbmInRowGaps);

    ResidentTensor mixed{0, local, 0, input, 1, 32, 128, 2, 2};
    assert(prefillInputPlacement({mixed}, input, 2, stride).source == Source::Mixed);

    ResidentTensor packed{0, local, 0, input, 2, 64, stride, 2, 2};
    auto placement = prefillInputPlacement({packed}, input, 2, stride);
    assert(placement.source == Source::PackedLtcm && placement.local == local);

    ResidentTensor strided{0, local, 0, input, 2, 128, stride, 2, 2};
    assert(prefillInputPlacement({strided}, input, 2, stride).source == Source::StridedLtcm);

    ResidentTensor firstRow{0, local, 0, input, 1, 64, stride, 2, 2};
    ResidentTensor secondRow{0, local + 4096, 0, input + stride, 1, 64, stride, 2, 2};
    assert(prefillInputPlacement({firstRow, secondRow}, input, 2, stride).source == Source::StridedLtcm);
}
