#ifndef SST_GOLEM_WORKER_ALU_H
#define SST_GOLEM_WORKER_ALU_H
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <stdexcept>
#include <vector>
#include <cmath>
#include <sst/elements/golem/sfu/hardware_pipeline.h>
#include <sst/elements/golem/sfu/arithmetic.h>
namespace SST { namespace Golem {
enum class AluOp : uint8_t { Add, Sub, Mul, Fma, Compare, Max, Min, Neg, Abs, Count };
// Worker-owned execution resources. No SST VPU component and no SFU ownership.
// Requests are already operand-ready finite beats. Reservations can cover several
// lane waves; result visibility waits for fixed shared writeback bandwidth.
class WorkerAlu {
public:
    struct Config {
        size_t lanes=16, depthPerLane=16, maxPendingElements=256;
        size_t readOperandsPerCycle=32, writeResultsPerCycle=16, issuePerCycle=16;
        // Independent full-duplex links, separate from register-file ports.
        size_t toSfuBytesPerCycle=256, fromSfuBytesPerCycle=256, linkCredits=16;
        bool explicitLinks=false, dependencySchedule=false;
        uint64_t ii=1;
        std::array<uint64_t,size_t(AluOp::Count)> latency{{3,3,3,3,1,1,1,1,1}};
    };
    struct Lane {uint64_t next=0; std::deque<uint64_t> done; uint64_t issued=0;};
    struct Grant {uint64_t first=0,lastIssue=0,done=0;size_t elements=0;};
    explicit WorkerAlu(const Config& c):cfg(c),lanes(c.lanes) {
        if(!c.lanes || !c.depthPerLane || !c.maxPendingElements || c.readOperandsPerCycle<3 ||
           !c.writeResultsPerCycle || !c.issuePerCycle || !c.ii ||
           !c.toSfuBytesPerCycle || !c.fromSfuBytesPerCycle || !c.linkCredits)
            throw std::invalid_argument("invalid worker ALU capacity");
        for(auto l:c.latency)if(!l)throw std::invalid_argument("zero ALU latency");
    }
    static const char* name(AluOp op) {
        static const char* names[]={"add","sub","mul","fma","compare","max","min","neg","abs"};
        return names[size_t(op)];
    }
    static float execute(AluOp op,float a,float b=0,float c=0) {
        const SFUArithmetic fp16;
        a=fp16.round(a);b=fp16.round(b);c=fp16.round(c);
        switch(op) {
        case AluOp::Add:return fp16.add(a,b);
        case AluOp::Sub:return fp16.sub(a,b);
        case AluOp::Mul:return fp16.mul(a,b);
        case AluOp::Fma:return fp16.fma(a,b,c);
        case AluOp::Compare:return a<b?1.f:0.f;
        case AluOp::Max:return std::max(a,b);
        case AluOp::Min:return std::min(a,b);
        case AluOp::Neg:return -a;
        case AluOp::Abs:return std::abs(a);
        default:throw std::invalid_argument("invalid ALU opcode");
        }
    }
    static size_t operands(AluOp op) {return op==AluOp::Fma?3:(op==AluOp::Neg||op==AluOp::Abs?1:2);}
    void retire(uint64_t now) {
        for(auto& lane:lanes)while(!lane.done.empty()&&lane.done.front()<=now){lane.done.pop_front();--pending;}
        for(auto* calendar:{&reads,&writes,&issues})while(!calendar->empty()&&calendar->begin()->first<now)calendar->erase(calendar->begin());
        for(auto& link:links) {
            while(!link.completions.empty()&&link.completions.front()<=now)link.completions.pop_front();
            while(!link.bytes.empty()&&link.bytes.begin()->first<now)link.bytes.erase(link.bytes.begin());
        }
    }
    struct Link {
        std::map<uint64_t,size_t> bytes;
        std::deque<uint64_t> completions;
        uint64_t transfers=0,totalBytes=0,waitCycles=0,backpressure=0;
        size_t highWater=0,maxBytes=0;
    };
    std::array<Link,2> links; // 0 ALU/register domain -> SFU; 1 SFU -> register domain
    bool transfer(size_t direction,size_t bytes,uint64_t ready,uint64_t now,uint64_t& done) {
        retire(now);auto& link=links.at(direction);
        if(link.completions.size()>=cfg.linkCredits){++link.backpressure;return false;}
        const size_t cap=direction?cfg.fromSfuBytesPerCycle:cfg.toSfuBytesPerCycle;
        const uint64_t start=std::max(ready,now);uint64_t t=start;size_t remaining=bytes;
        while(remaining) {
            const size_t take=std::min(remaining,cap-link.bytes[t]);
            link.bytes[t]+=take;remaining-=take;link.maxBytes=std::max(link.maxBytes,link.bytes[t]);++t;
        }
        done=t;link.completions.insert(std::upper_bound(link.completions.begin(),link.completions.end(),done),done);
        ++link.transfers;link.totalBytes+=bytes;link.waitCycles+=done-start;
        link.highWater=std::max(link.highWater,link.completions.size());return true;
    }
    // A special operation advances through input transfer, physical pipeline,
    // and output forwarding without retiring resources at a future timestamp.
    struct SpecialRequest {unsigned stage=0;size_t elements=0,inputs=0;uint64_t ready=0,computeDone=0,done=0;
        uint64_t traceAttempt=0,traceInputDone=0,tracePipelineIssue=0;};
    bool special(TensorHardwarePipeline& p,size_t count,size_t inputs,uint64_t now,SpecialRequest& s,uint64_t& done) {
        // Readiness of pooled banks must be refreshed even while a client
        // waits; never leave an old all-banks-full sentinel blocking progress.
        p.retire(now);
        if(!cfg.explicitLinks) {
            if(now<p.nextIssueCycle)return false;
            return p.reserve(now,&done,count);
        }
        if(!s.stage) {
            if(!s.traceAttempt)s.traceAttempt=now;
            if(!transfer(0,count*inputs*2,now,now,s.ready))return false;
            s.traceInputDone=s.ready;
            s.elements=count;s.inputs=inputs;s.stage=1;
        }
        if(s.stage==1) {
            if(now<s.ready || now<p.nextIssueCycle || !p.reserve(now,&s.computeDone,count))return false;
            s.tracePipelineIssue=p.lastReservationIssue;
            s.stage=2;
        }
        if(s.stage==2) {
            if(!transfer(1,s.elements*2,s.computeDone,now,s.done))return false;
            s.stage=3;
        }
        done=s.done;return true;
    }
    bool reserve(AluOp op,size_t count,uint64_t now,Grant* grant) {
        retire(now);
        if(!grant||!count||size_t(op)>=size_t(AluOp::Count))throw std::invalid_argument("invalid ALU request");
        size_t free=0;for(const auto& lane:lanes)free+=cfg.depthPerLane-lane.done.size();
        if(count>free||count>cfg.maxPendingElements-pending){++backpressure;return false;}
        Grant g;g.first=UINT64_MAX;g.elements=count;
        for(size_t e=0;e<count;++e) {
            size_t selected=0;uint64_t earliest=UINT64_MAX;
            for(size_t i=0;i<lanes.size();++i)if(lanes[i].done.size()<cfg.depthPerLane) {
                uint64_t t=std::max(now,lanes[i].next);
                while(reads[t]+operands(op)>cfg.readOperandsPerCycle||issues[t]>=cfg.issuePerCycle)++t;
                if(t<earliest){earliest=t;selected=i;}
            }
            if(earliest==UINT64_MAX)throw std::logic_error("ALU reservation accounting");
            auto& lane=lanes[selected];uint64_t done=earliest+cfg.latency[size_t(op)];
            while(writes[done]>=cfg.writeResultsPerCycle)++done;
            // A lane's completion queue is ordered even with variable latency.
            lane.done.insert(std::upper_bound(lane.done.begin(),lane.done.end(),done),done);
            lane.next=earliest+cfg.ii;++lane.issued;++pending;
            reads[earliest]+=operands(op);++issues[earliest];++writes[done];
            maxReads=std::max(maxReads,reads[earliest]);maxWrites=std::max(maxWrites,writes[done]);maxIssues=std::max(maxIssues,issues[earliest]);
            g.first=std::min(g.first,earliest);g.lastIssue=std::max(g.lastIssue,earliest);g.done=std::max(g.done,done);
            writebackDelay+=done-earliest-cfg.latency[size_t(op)];
        }
        ++requests;elements[size_t(op)]+=count;queueWait+=g.lastIssue-now;
        highWater=std::max(highWater,pending);*grant=g;return true;
    }
    const Config cfg;
    std::vector<Lane> lanes;
    size_t pending=0,highWater=0,maxReads=0,maxWrites=0,maxIssues=0;
    uint64_t requests=0,backpressure=0,queueWait=0,writebackDelay=0;
    std::array<uint64_t,size_t(AluOp::Count)> elements{};
private:
    std::map<uint64_t,size_t> reads,writes,issues;
};
} }
#endif
