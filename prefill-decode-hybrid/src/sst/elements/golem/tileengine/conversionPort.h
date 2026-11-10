#ifndef SST_GOLEM_TE_CONVERSION_PORT_H
#define SST_GOLEM_TE_CONVERSION_PORT_H
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
namespace SST { namespace Golem {
// Non-owning client port. The TileEngine owns conversion state and its clock.
class TEInputConversionAPI {
public:
    virtual ~TEInputConversionAPI() = default;
    virtual bool inputConversionEnabled() const = 0;
    virtual void submitInputConversion(size_t count, std::function<bool()> valid,
        std::function<void(size_t,size_t)> convert, std::function<void()> done) = 0;
    // Numerical implementation of the TE FP32->FP16 datapath. Host carriers
    // remain float/double, with binary16 values and RNE/gradual underflow.
    template<class T> static T round(T value) {
        const double x = static_cast<double>(value);
        if (!std::isfinite(x) || x == 0.0) return value;
        const double magnitude = std::abs(x);
        if (magnitude >= 65520.0)
            return static_cast<T>(std::copysign(INFINITY, x));
        int exponent = 0;
        std::frexp(magnitude, &exponent);
        // Normal: 11 significant bits. Subnormal: fixed 2^-24 spacing.
        const int shift = std::max(-24, exponent - 11);
        const double scaled = std::ldexp(magnitude, -shift);
        double integral = std::floor(scaled);
        const double fraction = scaled - integral;
        if (fraction > 0.5 || (fraction == 0.5 && static_cast<unsigned>(integral) % 2))
            ++integral;
        // Round directly from the host carrier, avoiding double -> float ->
        // half double-rounding at half-ULP ties (including overflow).
        return static_cast<T>(std::copysign(std::ldexp(integral, shift), x));
    }
};
} }
#endif
