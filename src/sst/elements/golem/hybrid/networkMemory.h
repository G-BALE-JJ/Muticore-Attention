#pragma once
#include <sst/elements/golem/hybrid/interfaceMemory.h>
#include <sst/elements/golem/ltcm/ltcm.h>

namespace SST::Golem::Hybrid {

// A stable logical address maps to a 4 KiB page on one of four HBM nodes.
constexpr uint64_t hbmPage = 4096;
inline uint64_t hbmNodeBytes = 128ull << 20;
inline uint64_t physicalAddress(uint64_t logical) {
    const auto page = logical / hbmPage;
    return (page % 4) * hbmNodeBytes + (page / 4) * hbmPage + logical % hbmPage;
}

// Gather/scatter submits real DMA spans. A transposed view reads contiguous
// rows from the same physical KV cache, then changes order in worker software.
class NetworkMemory {
public:
    using Bytes = Memory::Bytes;
    using Read = Memory::Read;
    using Done = Memory::Done;
    enum class Priority { Demand, Prefetch };
    using Traffic = std::shared_ptr<Priority>;
    explicit NetworkMemory(GlobalMemoryAPI* gm, LTCMManager* manager = nullptr, bool prioritizeDemand = false,
                           bool profileDemand = false, bool reuseLanding = false)
        : gm_(gm), manager_(manager), prioritizeDemand_(prioritizeDemand), profileDemand_(profileDemand),
          reuseLanding_(reuseLanding) {}
    uint64_t readBytes = 0, writeBytes = 0;
    static constexpr size_t slots=16;
    struct LandingWait {
        uint64_t busy=0, directory=0, pages=0, segments=0;

        void report(std::ostream& out) const {
            out << busy << ',' << directory << ',' << pages << ',' << segments;
        }
    };
    std::array<LandingWait,2> landingWait;
    struct LandingStats {
        uint64_t allocations=0, reuses=0, releases=0, idlePageCycles=0;
    };
    const LandingStats& landingStats() const { return landingStats_; }
    bool idle() const { return jobs_.empty() && active_ == 0 && local_.empty() && idleLandings_.empty(); }
    bool prefetchHeadroom() const { return active_ < slots / 2 && jobs_.size() < slots / 2; }
    size_t residentReadWindow(size_t limit) const {
        const auto ports=gm_->localReadPorts();
        const bool queuedDemand=std::any_of(jobs_.begin(),jobs_.end(),[](const auto& job){
            return !job->traffic || *job->traffic==Priority::Demand;
        });
        // Leave space for DMA landing reads when the shared read port has a backlog.
        if (queuedDemand && (gm_->localReadBacklog() >= ports || active_)) return std::min(limit, ports);
        if (active_ || gm_->localReadBacklog() > ports) return std::min(limit, 2 * ports);
        return limit;
    }
    size_t demandLandingHeadroom() const {
        const auto available = slots - active_;
        size_t pending = 0;
        for (const auto& job : jobs_) {
            if (!job->traffic || *job->traffic == Priority::Demand) {
                pending += job->spans.size() - job->next;
                if (pending >= available) break;
            }
        }
        const auto headroom = pending || active_ ? std::min(pending, available) : 1;
        return headroom - std::min(headroom, idleLandings_.size());
    }
    const std::map<uint64_t,uint64_t>& demandWaitHistogram() const { return demandWaitHistogram_; }
    void releaseIdleLandings() {
        for (const auto handle : idleLandings_) {
            manager_->close(handle);
            ++landingStats_.releases;
        }
        idleLandings_.clear();
    }
    void tick(uint64_t cycle = 0, bool decode = false, bool workspaceWaiting = false) {
        landingStats_.idlePageCycles += (cycle - lastTick_) * idleLandings_.size();
        lastTick_ = cycle;
        workspaceWaiting_ = workspaceWaiting;
        if (workspaceWaiting_ || jobs_.empty()) releaseIdleLandings();
        while (!waiting_.empty() && waiting_.front().first <= cycle) {
            auto issue = std::move(waiting_.front().second);
            waiting_.pop_front();
            issue();
        }
        for (size_t n = local_.size(); n; --n) {
            auto fn = std::move(local_.front()); local_.pop_front();
            if (!fn()) local_.push_back(std::move(fn));
        }
        // Bounded by existing GM space and a fixed DMA software issue window.
        while (active_ < slots && !jobs_.empty()) {
            auto selected = jobs_.begin();
            if (prioritizeDemand_) {
                const auto demand = std::find_if(jobs_.begin(), jobs_.end(), [](const auto& job) {
                    return !job->traffic || *job->traffic == Priority::Demand;
                });
                if (demand != jobs_.end()) selected = demand;
            }
            auto job = *selected;
            const bool demand = !job->traffic || *job->traffic == Priority::Demand;
            uint64_t landing = 0;
            uint64_t grant = 0;
            if (!idleLandings_.empty()) {
                landing = idleLandings_.back();
                idleLandings_.pop_back();
                ++landingStats_.reuses;
            } else if (manager_) {
                std::vector<uint64_t> handles;
                using Result=LTCMManager::ReserveResult;
                const auto result=manager_->reserveDetailed(
                    {{reuseLanding_ ? hbmPage : job->spans.at(job->next).size, LTCMManager::Use::DMA}},
                    0,0,handles,grant);
                if (result!=Result::Granted) {
                    if (profileDemand_ && demand && job->firstBlocked == UINT64_MAX)
                        job->firstBlocked = cycle;
                    auto& wait=landingWait[decode];
                    switch (result) {
                    case Result::Busy: ++wait.busy; break;
                    case Result::Directory: ++wait.directory; break;
                    case Result::Pages: ++wait.pages; break;
                    case Result::Segments: ++wait.segments; break;
                    case Result::Granted: break;
                    }
                    break;
                }
                landing = handles.front();
                ++landingStats_.allocations;
            }
            jobs_.erase(selected);
            if (job->firstBlocked != UINT64_MAX) {
                ++demandWaitHistogram_[cycle - job->firstBlocked];
                job->firstBlocked = UINT64_MAX;
            }
            const auto span = job->spans.at(job->next++);
            if (job->next < job->spans.size()) jobs_.push_back(job);
            issue(job, span, landing, grant);
        }
        if (jobs_.empty()) releaseIdleLandings();
    }
    void localRead(uint64_t addr, size_t n, Read cb) {
        if(n>gm_->localMaxRequestBytes()){
            auto data=std::make_shared<Bytes>();auto offset=std::make_shared<size_t>(0);
            auto pump=std::make_shared<Done>();*pump=[=]{
                size_t count=std::min(n-*offset,gm_->localMaxRequestBytes());
                localRead(addr+*offset,count,[=](const Bytes&b){
                    data->insert(data->end(),b.begin(),b.end());*offset+=count;
                    if(*offset<n)(*pump)();else{*pump={};cb(*data);}
                });
            };(*pump)();return;
        }
        local_.push_back([=]{return gm_->localReadAsync(addr,n,LocalMemoryClient::RoCC,0,
            [cb](bool ok,uint64_t,const Bytes& b){require(ok,"GM read failed");cb(b);});});
    }
    void localWrite(uint64_t addr, const Bytes& data, Done cb) {
        if(data.size()>gm_->localMaxRequestBytes()){
            auto offset=std::make_shared<size_t>(0);auto pump=std::make_shared<Done>();
            *pump=[=]{size_t count=std::min(data.size()-*offset,gm_->localMaxRequestBytes());
                Bytes part(data.begin()+*offset,data.begin()+*offset+count);
                localWrite(addr+*offset,part,[=]{*offset+=count;
                    if(*offset<data.size())(*pump)();else{*pump={};cb();}
                });
            };(*pump)();return;
        }
        local_.push_back([=]{return gm_->localWriteAsync(addr,data,LocalMemoryClient::RoCC,0,
            [cb](bool ok,uint64_t){require(ok,"GM write failed");cb();});});
    }
    void readMatrix(uint64_t a,uint64_t rows,uint64_t cols,uint64_t rs,uint64_t cs,uint64_t elem,Read cb,
                    Traffic traffic={}) {
        submit(a,rows,cols,rs,cs,elem,{},std::move(cb),{},std::move(traffic));
    }
    void writeMatrix(uint64_t a,uint64_t rows,uint64_t cols,uint64_t rs,uint64_t cs,uint64_t elem,Bytes b,Done cb) {
        require(b.size()==rows*cols*elem,"matrix write size mismatch");
        submit(a,rows,cols,rs,cs,elem,std::move(b),{},std::move(cb),{});
    }
private:
    static constexpr uint64_t scratch=0x180000;
    struct Span {uint64_t addr, offset, size;};
    struct Job {
        Bytes data;
        std::vector<Span> spans;
        size_t next=0, remaining=0;
        Read read; Done write;
        Traffic traffic;
        uint64_t firstBlocked=UINT64_MAX;
    };
    GlobalMemoryAPI* gm_;
    LTCMManager* manager_;
    bool prioritizeDemand_;
    bool profileDemand_;
    bool reuseLanding_;
    bool workspaceWaiting_ = false;
    uint64_t lastTick_ = 0;
    LandingStats landingStats_;
    std::vector<uint64_t> idleLandings_;
    std::map<uint64_t,uint64_t> demandWaitHistogram_;
    std::deque<std::pair<uint64_t, Done>> waiting_;
    size_t active_=0;
    std::array<bool,slots> busy_{};
    std::deque<std::shared_ptr<Job>> jobs_;
    std::deque<std::function<bool()>> local_;
    void submit(uint64_t a,uint64_t rows,uint64_t cols,uint64_t rs,uint64_t cs,uint64_t elem,Bytes b,Read read,Done write,
                Traffic traffic) {
        require(rows && cols && (elem==2 || elem==4),"invalid matrix DMA");
        Memory::checkH(a+(rows-1)*rs+(cols-1)*cs,elem);
        auto job=std::make_shared<Job>();
        job->traffic=std::move(traffic);
        const bool transpose=cs!=elem && rs==elem;
        if (transpose && read) {
            job->read=[=](const Bytes& raw){
                Bytes ordered(raw.size());
                for(size_t r=0;r<rows;++r) for(size_t c=0;c<cols;++c)
                    std::memcpy(ordered.data()+(r*cols+c)*elem,raw.data()+(c*rows+r)*elem,elem);
                read(ordered);
            };
        } else {
            require(!transpose || !write,"transposed DMA output unsupported");
            job->read=std::move(read);
        }
        if(transpose){std::swap(rows,cols);std::swap(rs,cs);}
        job->write=std::move(write);
        job->data=std::move(b);job->data.resize(rows*cols*elem);
        auto append=[&](uint64_t addr,uint64_t offset,uint64_t n){
            if(!job->spans.empty()) {
                auto& last=job->spans.back();
                if(last.addr+last.size==addr && last.offset+last.size==offset &&
                   last.addr/hbmPage==(addr+n-1)/hbmPage){last.size+=n;return;}
            }
            job->spans.push_back({addr,offset,n});
        };
        auto span=[&](uint64_t addr,uint64_t offset,uint64_t n){
            while(n){auto m=std::min(n,hbmPage-addr%hbmPage);append(addr,offset,m);addr+=m;offset+=m;n-=m;}
        };
        for(uint64_t r=0;r<rows;++r){
            if(cs==elem)span(a+r*rs,r*cols*elem,cols*elem);
            else for(uint64_t c=0;c<cols;++c)span(a+r*rs+c*cs,(r*cols+c)*elem,elem);
        }
        job->remaining=job->spans.size();jobs_.push_back(job);
    }
    void issue(const std::shared_ptr<Job>& job, Span s, uint64_t landing, uint64_t grant) {
        auto slot=std::find(busy_.begin(),busy_.end(),false)-busy_.begin();
        busy_[slot]=true;++active_;
        auto gm=manager_ ? landing : gm_->getBaseAddr()+scratch+slot*hbmPage;
        auto done=[=]{
            busy_[slot]=false;--active_;
            if (manager_) {
                if (reuseLanding_ && !workspaceWaiting_ && !jobs_.empty()) {
                    idleLandings_.push_back(landing);
                } else {
                    manager_->close(landing);
                    ++landingStats_.releases;
                }
            }
            if(--job->remaining==0) {
                if(job->read)job->read(job->data);else job->write();
            }
        };
        auto launch = [=] {
            if(job->read) {
                readBytes+=s.size;
                gm_->dma_read_from_host_to_globalmem(physicalAddress(s.addr),s.size,gm,[=](bool ok){
                    require(ok,"HBM DMA read failed");
                    localRead(gm,s.size,[=](const Bytes& b){
                        std::copy(b.begin(),b.end(),job->data.begin()+s.offset);done();
                    });
                });
            } else {
                writeBytes+=s.size;
                Bytes b(job->data.begin()+s.offset,job->data.begin()+s.offset+s.size);
                localWrite(gm,b,[=]{
                    gm_->dma_write_from_globalmem_to_host(gm,physicalAddress(s.addr),s.size,
                        [=](bool ok){require(ok,"HBM DMA write failed");done();});
                });
            }
        };
        if (manager_ && grant) waiting_.emplace_back(grant, std::move(launch));
        else launch();
    }
};
}
