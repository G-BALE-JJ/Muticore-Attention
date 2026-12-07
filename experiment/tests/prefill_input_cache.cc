#include <sst/elements/golem/hybrid/prefillInputCache.h>

using SST::Golem::Hybrid::PrefillInputCache;

int main() {
    PrefillInputCache cache;
    const PrefillInputCache::Key key{0x10000, 64, 2048, 8192, 2};
    cache.begin(key, false);
    cache.start(0);
    cache.capture(0);
    cache.invalidate(key[0] + 128, 64, 64, key[3], 2, 2);
    assert(cache.invalidated() == 0);
    for (unsigned kt = 1; kt < PrefillInputCache::tiles; ++kt) {
        cache.start(kt);
        cache.capture(kt);
    }
    assert(cache.complete());

    cache.begin(key, true);
    cache.invalidate(key[0] + 4096, 64, 2048, 8192, 2, 2);
    assert(cache.complete());
    cache.invalidate(key[0] + 127, 1, 1, 1, 1, 2);
    assert(cache.invalidated() == 3 && !cache.complete());

    cache.begin(key, false);
    cache.start(31);
    cache.invalidate(key[0] + 63 * key[3] + 4094, 1, 1, 2, 2, 2);
    cache.capture(31);
    cache.start(31);
    assert(cache.invalidated() == (uint32_t{1} << 31));
    assert(!cache.complete());

    cache.begin(key, false);
    for (unsigned kt = 0; kt < PrefillInputCache::tiles; ++kt) cache.start(kt);
    assert(!cache.complete());
}
