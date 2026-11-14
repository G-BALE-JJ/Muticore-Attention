#include <sst/elements/golem/hybrid/control.h>
#include <cassert>
#include <functional>
using namespace SST::Golem::Hybrid;
void rejects(std::function<void()> f){bool failed=false;try{f();}catch(const std::exception&){failed=true;}assert(failed);}
int main(){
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
