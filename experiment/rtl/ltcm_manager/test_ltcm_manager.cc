#include "Vltcm_manager.h"
#include "verilated.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#ifndef TEST_SEGMENTS
#define TEST_SEGMENTS 4
#endif

namespace {
constexpr unsigned page = 4096;
constexpr unsigned capacity = 512 * page;
constexpr unsigned output = 6, dma = 5, weight = 1;
constexpr unsigned granted = 0, directory = 2, pages = 3, fragmented = 4;

struct Request {
    unsigned bytes;
    unsigned use = output;
    unsigned segments = 8;
    uint64_t extend = 0;
    bool borrow = false;
};

struct Reservation {
    uint64_t start, ready;
    unsigned status;
    std::vector<uint64_t> handles;
};

struct Span {
    unsigned address;
    unsigned bytes;
};

struct Translation {
    unsigned latency;
    std::vector<Span> spans;
};

class Bench {
public:
    explicit Bench(const char* path) : trace(path)
    {
        assert(trace.good());
        dut.rst_n = 0;
        dut.reserve_valid = 0;
        dut.descriptor_valid = 0;
        dut.pin_valid = 0;
        dut.close_valid = 0;
        dut.unpin_valid = 0;
        dut.grant_ready = 1;
        dut.translation_ready = 1;
        tick();
        dut.rst_n = 1;
    }

    Reservation reserve(const std::vector<Request>& requests, unsigned expected = granted,
                        const std::vector<Request>& progress = {}, unsigned mode = 0,
                        unsigned sparePages = 0, unsigned spareEntries = 0, uint64_t concurrentPin = 0)
    {
        const auto newCount = std::count_if(requests.begin(), requests.end(), [](const Request& request) {
            return request.extend == 0;
        });
        dut.reserve_count = requests.size();
        dut.reserve_new_count = newCount;
        dut.reserve_first_dma = requests.front().use == dma;
        dut.progress_count = progress.size();
        dut.reserve_mode = mode;
        dut.page_headroom = sparePages;
        dut.directory_headroom = spareEntries;
        dut.reserve_valid = 1;
        dut.eval();
        while (!dut.reserve_ready) tick();
        if (concurrentPin) {
            dut.pin_handle = concurrentPin;
            dut.pin_bytes = 1;
            dut.pin_valid = 1;
            dut.translation_ready = 0;
            dut.eval();
            assert(dut.pin_ready);
        }
        tick();
        const auto start = cycle;
        dut.reserve_valid = 0;
        dut.pin_valid = 0;
        for (const auto& list : {&requests, &progress}) {
            for (const auto& request : *list) {
                while (!dut.descriptor_ready && !dut.grant_valid) tick();
                if (dut.grant_valid) break;
                dut.descriptor_valid = 1;
                dut.descriptor_bytes = request.bytes;
                dut.descriptor_use = request.use;
                dut.descriptor_segments = request.segments;
                dut.descriptor_extend = request.extend;
                dut.descriptor_borrow = request.borrow;
                tick();
                if (concurrentPin && cycle == start + 1) assert(dut.translation_valid);
                dut.descriptor_valid = 0;
            }
        }
        while (!dut.grant_valid) tick();
        if (concurrentPin) {
            assert(dut.translation_valid && !dut.translation_error && dut.translation_count == 1);
            const auto address = slice(dut.translation_addresses, 0, 21);
            assert(slice(dut.translation_bytes, 0, 22) == 1);
            trace << start << " pin " << concurrentPin << " 1 1 " << start + 1 << " 1 " << address << " 1\n";
            assert(!dut.pin_ready);
            dut.translation_ready = 1;
        }
        assert(dut.grant_status == expected);
        Reservation result{start, cycle, dut.grant_status, {}};
        if (dut.grant_status == granted) {
            for (size_t i = 0; i < requests.size(); ++i) {
                const auto handle = uint64_t(dut.grant_handles[2 * i + 1]) << 32 | dut.grant_handles[2 * i];
                result.handles.push_back(handle);
            }
        } else {
            for (size_t i = 0; i < requests.size(); ++i)
                assert(dut.grant_handles[2 * i] == 0 && dut.grant_handles[2 * i + 1] == 0);
        }
        trace << start << " reserve " << expected << ' ' << cycle << ' ' << mode << ' '
              << sparePages << ' ' << spareEntries << ' ' << requests.size() << ' ' << progress.size();
        for (const auto& list : {&requests, &progress}) {
            for (const auto& request : *list)
                trace << ' ' << request.bytes << ' ' << (request.use + (request.borrow ? 8 : 0))
                      << ' ' << request.segments << ' ' << request.extend;
        }
        for (auto handle : result.handles) trace << ' ' << handle;
        trace << '\n';
        return result;
    }

    Translation translate(uint64_t handle, unsigned bytes, bool valid = true)
    {
        dut.pin_valid = 1;
        dut.pin_handle = handle;
        dut.pin_bytes = bytes;
        dut.eval();
        while (!dut.pin_ready) tick();
        tick();
        const auto start = cycle;
        dut.pin_valid = 0;
        while (!dut.translation_valid) tick();
        assert(bool(dut.translation_error) == !valid);
        Translation result{unsigned(cycle - start), {}};
        for (unsigned i = 0; i < dut.translation_count; ++i) {
            result.spans.push_back({slice(dut.translation_addresses, i * 21, 21),
                                    slice(dut.translation_bytes, i * 22, 22)});
        }
        trace << start << " pin " << handle << ' ' << bytes << ' ' << valid << ' '
              << cycle << ' ' << result.spans.size();
        for (const auto& span : result.spans) trace << ' ' << span.address << ' ' << span.bytes;
        trace << '\n';
        return result;
    }

    void close(uint64_t handle)
    {
        dut.close_valid = 1;
        dut.close_handle = handle;
        tick();
        assert(!dut.close_error);
        trace << cycle << " close " << handle << '\n';
        dut.close_valid = 0;
    }

    void unpin(uint64_t handle)
    {
        dut.unpin_valid = 1;
        dut.unpin_handle = handle;
        tick();
        assert(!dut.unpin_error);
        trace << cycle << " unpin " << handle << '\n';
        dut.unpin_valid = 0;
    }

    void tick()
    {
        assert(cycle < 100000);
        ++cycle;
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();
        if (dut.free_valid)
            trace << cycle << " free " << unsigned(dut.free_frame) << ' ' << unsigned(dut.free_directory) << '\n';
        dut.clk = 0;
        dut.eval();
    }

    void drain()
    {
        for (unsigned i = 0; !dut.empty && i <= 512; ++i) tick();
        assert(dut.empty);
        trace << cycle << " empty\n";
    }

    void expectAvailable(unsigned pages, unsigned entries, bool pending, unsigned borrowable = 0)
    {
        assert(dut.available_pages == pages && dut.available_entries == entries);
        assert(bool(dut.progress_pending) == pending);
        assert(dut.borrowable_pages == borrowable);
        trace << cycle << " available " << pages << ' ' << entries << ' ' << pending << ' ' << borrowable << '\n';
    }

    Vltcm_manager dut;
    uint64_t cycle = 0;

private:
    template<class WordArray>
    static unsigned slice(const WordArray& value, unsigned start, unsigned width)
    {
        const auto offset = start % 32;
        const auto word = start / 32;
        uint64_t bits = uint64_t(value[word]) >> offset;
        if (offset + width > 32) bits |= uint64_t(value[word + 1]) << (32 - offset);
        return unsigned(bits) & ((1u << width) - 1);
    }

    std::ofstream trace;
};

void expect(const Translation& result, unsigned address, unsigned bytes)
{
    assert(result.spans.size() == 1);
    assert(result.spans.front().address == address);
    assert(result.spans.front().bytes == bytes);
}

void exercise(Bench& bench)
{
    const auto one = bench.reserve({{127, dma}});
    const auto two = bench.reserve({{page, dma}});
    assert(one.ready - one.start == 7 && two.start - one.start == 8);
    const auto handle = one.handles.front();
    auto miss = bench.translate(handle + 126, 1);
    expect(miss, 126, 1);
    bench.unpin(handle);
    auto hit = bench.translate(handle, 127);
    expect(hit, 0, 127);
    bench.translate(handle + 126, 2, false);
    bench.close(handle);
    bench.tick();
    assert(!bench.dut.free_valid);
    bench.unpin(handle);
    bench.tick();
    assert(bench.dut.free_valid && bench.dut.free_directory && bench.dut.free_frame == 0);
    bench.translate(handle, 1, false);
    bench.close(two.handles.front());
    bench.drain();

    const auto full = bench.reserve({{capacity}}).handles.front();
    bench.reserve({{1}}, pages);
    expect(bench.translate(full + capacity - 1, 1), capacity - 1, 1);
    bench.unpin(full);
    bench.close(full);
    bench.drain();

    std::vector<uint64_t> directoryHandles;
    for (unsigned i = 0; i < 4; ++i) {
        const auto result = bench.reserve(std::vector<Request>(16, {page}));
        directoryHandles.insert(directoryHandles.end(), result.handles.begin(), result.handles.end());
        for (auto h : result.handles) expect(bench.translate(h, 1), ((h >> 21) & 63) * page, 1);
        for (auto h : result.handles) bench.unpin(h);
        if (i == 3) bench.reserve({{1}}, directory);
    }
    for (auto h : directoryHandles) bench.close(h);
    bench.drain();

    const auto protectedObjects = bench.reserve({{capacity - 2 * page}}, granted, {{2 * page, weight}}, 1);
    bench.reserve({{page, dma}}, pages);
    const auto workspace = bench.reserve({{2 * page, weight}}, granted, {}, 2);
    expect(bench.translate(workspace.handles[0] + page, 1), capacity - page, 1);
    bench.unpin(workspace.handles[0]);
    bench.close(workspace.handles[0]);
    bench.close(protectedObjects.handles[0]);
    bench.drain();

    const auto activation = bench.reserve({{64 * page}}, granted, {{128 * page, weight}}, 1, 1, 1);
    bench.expectAvailable(320, 62, true, 128);
    bench.reserve({{320 * page}}, pages, {}, 0, 1, 1);
    auto landing = bench.reserve({{page, dma}}).handles.front();
    bench.expectAvailable(319, 61, true, 128);
    const auto accumulator = bench.reserve({{128 * page, weight}}, granted, {}, 2);
    bench.expectAvailable(319, 61, false);
    bench.close(activation.handles.front());
    bench.tick();
    bench.expectAvailable(320, 61, false);
    for (unsigned i = 0; i < 63; ++i) bench.tick();
    bench.expectAvailable(383, 62, false);
    bench.close(accumulator.handles.front());
    bench.close(landing);
    bench.drain();

    const auto producer = bench.reserve({{64 * page}}, granted, {{128 * page, weight}}, 1);
    bench.reserve({{2 * page, weight, 8, 0, true}, {320 * page}}, pages);
    bench.expectAvailable(320, 62, true, 128);
    const auto mixed = bench.reserve({{2 * page, weight, 8, 0, true}, {319 * page}});
    bench.expectAvailable(1, 60, true, 126);
    expect(bench.translate(mixed.handles[0], 1), 64 * page, 1);
    bench.close(mixed.handles[0]);
    bench.reserve({{128 * page, weight}}, pages, {}, 2);
    bench.expectAvailable(1, 60, true, 126);
    bench.unpin(mixed.handles[0]);
    const auto claimed = bench.reserve({{128 * page, weight}}, granted, {}, 2);
    expect(bench.translate(claimed.handles[0], 1), 64 * page, 1);
    bench.unpin(claimed.handles[0]);
    bench.close(producer.handles.front());
    bench.close(mixed.handles[1]);
    bench.close(claimed.handles[0]);
    bench.drain();

    // The TE already owns four C tiles. Protect the remaining 112 shared pages
    // while allowing one extra 16-page output and keeping a DMA landing slot.
    const auto prior = bench.reserve({{304 * page}});
    const auto splitC = bench.reserve({{64 * page}}, granted, {{112 * page, weight}}, 1, 1, 1);
    bench.expectAvailable(32, 61, true, 112);
    const auto temporary = bench.reserve({{16 * page, weight, 8, 0, true}, {16 * page}});
    auto dmaLanding = bench.reserve({{page, dma}}).handles.front();
    bench.expectAvailable(15, 58, true, 96);
    bench.reserve({{112 * page, weight}}, pages, {}, 2);
    bench.close(temporary.handles[0]);
    const auto compactC = bench.reserve({{112 * page, weight}}, granted, {}, 2);
    expect(bench.translate(compactC.handles[0] + 111 * page, page), 479 * page, page);
    bench.unpin(compactC.handles[0]);
    for (const auto handle : {prior.handles.front(), splitC.handles.front(),
                              temporary.handles[1], dmaLanding, compactC.handles.front()})
        bench.close(handle);
    bench.drain();

    const auto block = capacity / 4;
    const auto filled = bench.reserve({{block}, {block}, {block}, {block}});
    bench.close(filled.handles[0]);
    bench.close(filled.handles[2]);
    // The failed transaction first allocates a page in its trial bitmap.
    bench.reserve({{page}, {block + page, weight, 1}}, fragmented);
    const auto split = bench.reserve({{2 * block - 7, weight, 2}});
    const auto crossing = bench.translate(split.handles[0] + block - 1, 2);
    assert(crossing.spans.size() == 2 && crossing.latency >= 2);
    assert(crossing.spans[0].address == block - 1 && crossing.spans[0].bytes == 1);
    assert(crossing.spans[1].address == 2 * block && crossing.spans[1].bytes == 1);
    bench.unpin(split.handles[0]);
    bench.translate(split.handles[0] + 2 * block - 7, 1, false);
    bench.close(split.handles[0]);
    bench.close(filled.handles[1]);
    bench.close(filled.handles[3]);
    bench.drain();

    auto striped = bench.reserve(std::vector<Request>(16, {page}));
    auto stripTail = bench.reserve({{capacity - 16 * page}}).handles.front();
    for (size_t i = 0; i < striped.handles.size(); i += 2) bench.close(striped.handles[i]);
    const auto many = bench.reserve({{8 * page}}, TEST_SEGMENTS == 8 ? granted : fragmented);
    if (!many.handles.empty()) {
        const auto translated = bench.translate(many.handles[0], 8 * page);
        assert(translated.spans.size() == 8);
        for (unsigned i = 0; i < 8; ++i) {
            assert(translated.spans[i].address == 2 * i * page);
            assert(translated.spans[i].bytes == page);
        }
        bench.unpin(many.handles[0]);
        bench.close(many.handles[0]);
    }
    for (size_t i = 1; i < striped.handles.size(); i += 2) bench.close(striped.handles[i]);
    bench.close(stripTail);
    bench.drain();

    // The largest observed Prefill transactions contain six objects and four trial descriptors.
    const auto batch = bench.reserve({{4 * page}, {8 * page, weight}, {page, dma},
                                     {8 * page, weight}, {16 * page}, {2 * page}},
                                    granted, {{64 * page}, {8 * page, weight}, {16 * page}, {8 * page}});
    for (auto h : batch.handles) bench.close(h);
    bench.drain();

    const auto previous = bench.reserve({{page, dma}}).handles.front();
    const auto joint = bench.reserve({{8 * page, weight}}, granted, {}, 0, 0, 0, previous);
    bench.unpin(previous);
    bench.close(previous);
    bench.close(joint.handles[0]);
    bench.drain();

    auto base = bench.reserve({{page}}).handles.front();
    expect(bench.translate(base, page), 0, page);
    bench.unpin(base);
    auto tail = bench.reserve({{page, output, 8, base}});
    assert(tail.handles[0] == base + page);
    expect(bench.translate(base + page - 1, 2), page - 1, 2);
    bench.unpin(base);
    const auto guard = bench.reserve({{page}}).handles.front();
    tail = bench.reserve({{page, output, 8, base}});
    assert(tail.handles[0] == base + 2 * page);
    const auto afterGuard = bench.translate(base + 2 * page, page);
    expect(afterGuard, 3 * page, page);
    assert(afterGuard.latency == 2);
    bench.unpin(base);
    bench.close(base);
    bench.close(guard);
    bench.drain();

    std::mt19937 random(7821);
    for (unsigned round = 0; round < 40; ++round) {
        std::vector<Request> requests;
        for (unsigned i = 0; i < round % 6 + 1; ++i)
            requests.push_back({1 + unsigned(random() % (12 * page)), i % 2 == 0 ? dma : output});
        const auto result = bench.reserve(requests);
        unsigned firstPage = 0;
        for (size_t i = 0; i < requests.size(); ++i) {
            const auto bytes = requests[i].bytes;
            const unsigned offset = random() % bytes;
            const auto h = result.handles[i];
            expect(bench.translate(h + offset, 1), firstPage * page + offset, 1);
            bench.unpin(h);
            bench.close(h);
            firstPage += (bytes + page - 1) / page;
        }
        bench.drain();
    }
    std::cout << "segments=" << TEST_SEGMENTS << " single_grant_cycles=7 single_ii_cycles=8"
              << " translation_miss_cycles=" << miss.latency << " translation_hit_cycles=" << hit.latency
              << " split_lookup_cycles=" << crossing.latency << " directed_randomized=PASS\n";
}
}

int main(int argc, char** argv)
{
    assert(argc == 2);
    Verilated::commandArgs(argc, argv);
    Bench bench(argv[1]);
    exercise(bench);
}
