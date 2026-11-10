#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
namespace SST::Golem {
// Host simulation acceleration only. Eight independent output dots retain
// identical per-CU K order, FP16 product rounding and FP16 add rounding.
// Does not alter TU events, latency, resource counts, bandwidth or storage.
__attribute__((target("avx2,f16c")))
inline void hostProjectionDots(const float* matrix,const float* input,float* dots,
                              uint32_t rows,uint32_t stride,uint32_t k){
 const __m256i offsets=_mm256_setr_epi32(0,stride,2*stride,3*stride,4*stride,5*stride,6*stride,7*stride);
 for(uint32_t row=0;row<rows;row+=8){
  __m256 sum=_mm256_setzero_ps();
  for(uint32_t col=0;col<k;++col){
   const __m256 x=_mm256_set1_ps(input[col]);
   const __m256 w=_mm256_i32gather_ps(matrix+row*stride+col,offsets,4);
   const __m256 product=_mm256_cvtph_ps(_mm256_cvtps_ph(_mm256_mul_ps(w,x),0));
   sum=_mm256_cvtph_ps(_mm256_cvtps_ph(_mm256_add_ps(sum,product),0));
  }
  _mm256_storeu_ps(dots+row,sum);
 }
}
inline bool hostProjectionEnabled(){
 static const bool enabled=[](){const char* x=std::getenv("HYBRID_HOST_FP16_SIMD");return x && std::strcmp(x,"1")==0 && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");}();
 return enabled;
}
}
#else
namespace SST::Golem {inline bool hostProjectionEnabled(){return false;}}
#endif
