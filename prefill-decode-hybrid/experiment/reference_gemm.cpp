// Independent host oracle. No simulator/production arithmetic headers.
// RNE binary16 products, ordered binary16 sums and per-64-K C updates.
#include <immintrin.h>
#include <cstdint>
#include <algorithm>
extern "C" void reference_gemm(const float* a,const float* b,float* out,int m,int k,int n){
 #pragma omp parallel for schedule(static) if(m*n>=65536)
 for(int row=0;row<m;++row){
  for(int col=0;col<n;col+=8){
   const int lanes=std::min(8,n-col);__m256 total=_mm256_setzero_ps();
   for(int base=0;base<k;base+=64){
    __m256 dot=_mm256_setzero_ps();
    for(int x=base;x<std::min(k,base+64);++x){
     alignas(32) float tail[8]={};const float* bp=b+x*n+col;
     if(lanes<8){for(int j=0;j<lanes;++j)tail[j]=bp[j];bp=tail;}
     __m256 product=_mm256_mul_ps(_mm256_set1_ps(a[row*k+x]),_mm256_loadu_ps(bp));
     product=_mm256_cvtph_ps(_mm256_cvtps_ph(product,0));
     dot=_mm256_cvtph_ps(_mm256_cvtps_ph(_mm256_add_ps(dot,product),0));
    }
    total=_mm256_cvtph_ps(_mm256_cvtps_ph(_mm256_add_ps(total,dot),0));
   }
   alignas(32) float result[8];_mm256_store_ps(result,total);
   for(int j=0;j<lanes;++j)out[row*n+col+j]=result[j];
  }
 }
}
