"""Exercise converter capacity, fairness, cancellation and binary16 boundaries."""
from pathlib import Path
import subprocess
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[4]


class TEInputConverterTest(unittest.TestCase):
    def test_capacity_fairness_tails_reserved_destination_and_cancel(self):
        source = r'''
#include <sst/elements/golem/tileengine/input_converter.h>
#include <cassert>
#include <vector>
using namespace SST::Golem;
int main() {
    TEInputConverter c;
    std::vector<int> order;
    unsigned done=0; uint64_t clock=0;
    c.submit(65,0,[]{return true;},[&](size_t b,size_t n){
        assert(clock>=2);assert(b+n<=65);order.push_back(1);},[&]{++done;});
    c.submit(32,0,[]{return true;},[&](size_t b,size_t n){
        assert(b==0 && n==32);order.push_back(2);},[&]{++done;});
    for(clock=0;clock<=5;++clock){c.step(clock);c.step(clock);}
    assert((order==std::vector<int>{1,2,1,1}));
    assert(done==2 && !c.active());
    assert(c.elements==97 && c.batches==4 && c.laneSlots==128 && c.maxFlight==2);
    // Destination payload stays owned outside the converter after completion.
    std::vector<int> destination(32);bool downstreamReady=false;
    TEInputConverter slow;slow.configure(32,5,1,2);
    slow.submit(96,0,[]{return true;},[&](size_t,size_t){destination[0]=7;},[&]{downstreamReady=true;});
    for(clock=0;clock<5;++clock)slow.step(clock);
    assert(slow.batches==2 && slow.maxFlight==2 && slow.capacityStallCycles==3 && !downstreamReady);
    for(;clock<=10;++clock)slow.step(clock);
    assert(!slow.active() && downstreamReady && destination[0]==7);
    // Invalidated generations cannot mutate a reused context or call completion.
    TEInputConverter cancel;bool valid=true;unsigned mutations=0;
    cancel.submit(100,0,[&]{return valid;},[&](size_t,size_t){++mutations;},[&]{++mutations;});
    cancel.step(0);valid=false;
    for(clock=1;clock<=3;++clock)cancel.step(clock);
    assert(!cancel.active() && mutations==0 && cancel.batches==1);
    // Completion may submit the next descriptor without recursion/double issue.
    TEInputConverter chain;unsigned finished=0;
    chain.submit(1,0,[]{return true;},[](size_t,size_t){},[&]{
        ++finished;chain.submit(1,2,[]{return true;},[](size_t,size_t){},[&]{++finished;});chain.step(2);});
    for(clock=0;clock<=4;++clock)chain.step(clock);
    assert(finished==2 && chain.batches==2 && !chain.active());
}
'''
        self.compile_and_run(source)

    def test_fp32_inputs_match_independent_numpy_binary16_conversion(self):
        source = r'''
#include <sst/elements/golem/tileengine/input_converter.h>
#include <sst/elements/golem/tileengine/conversionPort.h>
#include <iostream>
#include <vector>
using namespace SST::Golem;
int main() {
    std::vector<float> v;float x;
    while(std::cin.read(reinterpret_cast<char*>(&x),sizeof(x)))v.push_back(x);
    TEInputConverter c;
    bool done=false;
    c.submit(v.size(),0,[]{return true;},[&](size_t b,size_t n){
        for(size_t i=b;i<b+n;++i)v[i]=TEInputConversionAPI::round(v[i]);},[&]{done=true;});
    for(uint64_t now=0;c.active();++now)c.step(now);
    if(!done)return 2;
    std::cout.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(float));
}
'''
        halves = np.arange(0x7c00, dtype=np.uint16).view(np.float16).astype(np.float32)
        mids = (halves[:-1]+halves[1:])*np.float32(.5)
        values = np.r_[halves, mids, np.nextafter(mids,np.float32(np.inf)),
                       np.nextafter(mids,np.float32(-np.inf)),
                       np.float32(2**-25),np.nextafter(np.float32(2**-25),np.float32(np.inf)),
                       np.float32(65520),np.inf,np.nan].astype(np.float32)
        values = np.r_[values,-values]
        output = self.compile_and_run(source, values.tobytes())
        actual = np.frombuffer(output,dtype=np.float32)
        with np.errstate(all='ignore'):
            expected=values.astype(np.float16).astype(np.float32)
        np.testing.assert_array_equal(actual, expected)
        valid=~np.isnan(expected)
        np.testing.assert_array_equal(np.signbit(actual[valid]),np.signbit(expected[valid]))

    def compile_and_run(self, source, data=b''):
        with tempfile.TemporaryDirectory(prefix='sfu-convert-') as tmp:
            p=Path(tmp)
            (p/'test.cc').write_text(source)
            subprocess.run(['g++','-std=c++17','-O2','-Wall','-Wextra','-Werror',
                            '-I',str(ROOT/'src'),str(p/'test.cc'),'-o',str(p/'test')],check=True)
            return subprocess.run([str(p/'test')],input=data,capture_output=True,check=True).stdout


if __name__ == '__main__':
    unittest.main()
