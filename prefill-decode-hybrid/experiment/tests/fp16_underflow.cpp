#include <sst/elements/golem/fp16.h>
#include <cmath>
#include <cassert>
using SST::Golem::golem_float_to_fp16;
int main(){
 const float midpoint=std::ldexp(1.f,-25);
 assert(golem_float_to_fp16(midpoint)==0);
 assert(golem_float_to_fp16(std::nextafter(midpoint,1.f))==1);
 assert(golem_float_to_fp16(std::nextafter(midpoint,0.f))==0);
 assert(golem_float_to_fp16(-std::nextafter(midpoint,1.f))==0x8001);
 assert(golem_float_to_fp16(std::ldexp(1.5f,-25))==1);
}
