#ifndef SST_GOLEM_SFU_LUT_H
#define SST_GOLEM_SFU_LUT_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sst/elements/golem/fp16.h>
#include <sst/elements/golem/sfu/lut_tables.h>
#include <sst/elements/golem/sfu/silu_lut_tables.h>

namespace SST { namespace Golem {

// Inputs are rounded to binary16 by SFUArithmetic. The approximate LUT path
// performs its segment interpolation in the host scalar type and leaves the
// final FP16 rounding to SFUArithmetic.
class SFULut {
public:
    static constexpr uint64_t siluBytes=SFURom::SiLUBytes;
    static constexpr uint64_t expBytes=sizeof(SFURom::ExpPositive)+sizeof(SFURom::ExpNegative);
    static constexpr uint64_t expDecodeLatency=2;
    static constexpr const char* implementation="fp16-rom-v5-packed-single-port";
    static constexpr uint64_t reciprocalBytes=sizeof(SFURom::Reciprocal);
    static constexpr uint64_t sqrtBytes=sizeof(SFURom::Sqrt);
    static uint16_t bits(double x) { return golem_float_to_fp16(static_cast<float>(x)); }
    static double decode(uint16_t x) { return golem_fp16_to_float(x); }
    static double silu(double x) {
        x=decode(bits(x));
        if(std::isnan(x))return std::numeric_limits<double>::quiet_NaN();
        if(x<SFURom::SiLUMin)return 0.;
        if(x>SFURom::SiLUMax)return x;
        return interpolate(x,SFURom::SiLUMin,SFURom::SiLUMax,SFURom::SiLUSegments,
                           SFURom::SiLU);
    }
    static double exp(double x) {
        x=decode(bits(x));
        if(std::isnan(x))return std::numeric_limits<double>::quiet_NaN();
        if(x<SFURom::ExpNegativeBegin)return 0.;
        if(x<0.)return interpolate(x,SFURom::ExpNegativeBegin,SFURom::ExpNegativeEnd,
                                   SFURom::ExpSegments,SFURom::ExpNegative);
        if(x>SFURom::ExpPositiveEnd)return std::numeric_limits<double>::infinity();
        return interpolate(x,SFURom::ExpPositiveBegin,SFURom::ExpPositiveEnd,
                           SFURom::ExpSegments,SFURom::ExpPositive);
    }
    static double reciprocal(double x) {
        const uint16_t raw=bits(x),mag=raw&0x7fff;
        if(mag>0x7c00)return std::numeric_limits<double>::quiet_NaN();
        if(mag==0)return std::copysign(std::numeric_limits<double>::infinity(),x);
        if(mag==0x7c00)return std::copysign(0.,x);
        int exponent;uint16_t mantissa;normalize(mag,exponent,mantissa);
        const uint32_t bank=exponent>=14 ? exponent-13 : 0;
        return std::copysign(std::ldexp(decode(SFURom::Reciprocal[bank*1024+mantissa]),-exponent),x);
    }
    static double root(double x,bool inverse) {
        // RSQRT is two FP16 operations using SQRT then RCP, not a fifth ROM.
        if(inverse) {
            const double r=decode(bits(root(x,false)));
            return reciprocal(r);
        }
        const uint16_t raw=bits(x),mag=raw&0x7fff;
        if(mag>0x7c00 || ((raw&0x8000) && mag))return std::numeric_limits<double>::quiet_NaN();
        if(mag==0)return inverse ? std::copysign(std::numeric_limits<double>::infinity(),x) : x;
        if(mag==0x7c00)return inverse ? 0. : x;
        int exponent;uint16_t mantissa;normalize(mag,exponent,mantissa);
        const int parity=(exponent%2+2)%2,shift=(exponent-parity)/2;
        const uint32_t index=parity*1024+mantissa;
        return std::ldexp(decode(SFURom::Sqrt[index]),shift);
    }
private:
    static double interpolate(double x,double lo,double hi,uint32_t segments,
                              const uint32_t* rom) {
        const double u=(x-lo)*static_cast<double>(segments)/(hi-lo);
        uint32_t index=static_cast<uint32_t>(u);
        if(index>=segments)index=segments-1;
        // Q0.8 truncation fits exactly in eight bits; upper endpoint bypass
        // reconstructs the last segment endpoint without storing a ninth bit.
        const double t=u-static_cast<double>(index);
        const uint8_t fraction=static_cast<uint8_t>(std::floor(std::min(t,255./256.)*256.));
        const uint32_t entry=rom[index];
        return decode(uint16_t(entry))+decode(uint16_t(entry>>16))*(x==hi?1.:double(fraction)/256.);
    }
    static void normalize(uint16_t raw,int& exponent,uint16_t& mantissa) {
        exponent=(raw>>10)-15;mantissa=raw&0x3ff;
        if((raw>>10)==0) {
            exponent=-14;
            while(mantissa<1024){mantissa<<=1;--exponent;}
            mantissa&=0x3ff;
        }
    }
};

} }
#endif
