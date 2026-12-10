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

    // Fetching columns of the consumer's matrix follows consecutive LTCM
    // offsets. Only the requested elements can be transferred across a gap.
    const MatrixTransferOrder transposed{2, 3, 2, true};
    ResidentTensor tile{0, local, 0, input, 3, 4, stride, 2, 2};
    assert(tile.covers(input, transposed.rows, transposed.cols, 2, stride, 2));
    assert(tile.contiguousColumns(input, transposed.rows, transposed.cols, 2, stride));
    assert(!tile.packedTranspose(input, transposed.rows, transposed.cols, 2, stride));
    assert(tile.contiguousElements(transposed, input, 2, stride, 0, 16) == 2);
    assert(tile.contiguousElements(transposed, input, 2, stride, 2, 2) == 1);
    const std::array<size_t, 6> offsets{0, 6, 2, 8, 4, 10};
    for (size_t index = 0; index < offsets.size(); ++index)
        assert(transposed.logicalOffset(index * 2) == offsets[index]);
    const std::array<uint8_t, 12> logical{0,1,2,3,4,5,6,7,8,9,10,11};
    const std::array<uint8_t, 12> wire{0,1,6,7,2,3,8,9,4,5,10,11};
    std::array<uint8_t, 12> parts{}, restored{};
    // A page cut may occur inside an element. The fragments can ACK out of order.
    transposed.pack(logical.data(), 5, 7, parts.data() + 5);
    transposed.pack(logical.data(), 0, 5, parts.data());
    assert(parts == wire);
    transposed.unpack(parts.data() + 5, 5, 7, restored.data());
    transposed.unpack(parts.data(), 0, 5, restored.data());
    assert(restored == logical);

    const MatrixTransferOrder wholeTile{4, 3, 2, true};
    assert(tile.packedTranspose(input, wholeTile.rows, wholeTile.cols, 2, stride));
    assert(tile.contiguousElements(wholeTile, input, 2, stride, 0, 32) == 12);
    assert(tile.contiguousElements(wholeTile, input, 2, stride, 0, 6) == 3);
    assert(!tile.contiguousColumns(input, 3, 4, stride, 2));
}
