#pragma once
#include <sst/elements/golem/hybrid/interfaceMemory.h>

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
    explicit NetworkMemory(GlobalMemoryAPI* gm) : gm_(gm) {}
    uint64_t readBytes = 0, writeBytes = 0;
    bool idle() const { return jobs_.empty() && active_ == 0 && local_.empty(); }
    void tick() {
        for (size_t n = local_.size(); n; --n) {
            auto fn = std::move(local_.front()); local_.pop_front();
            if (!fn()) local_.push_back(std::move(fn));
        }
        // Bounded by existing GM space and a fixed DMA software issue window.
        while (active_ < slots && !jobs_.empty()) {
            auto job = jobs_.front(); jobs_.pop_front();
            const auto span = job->spans.at(job->next++);
            if (job->next < job->spans.size()) jobs_.push_back(job);
            issue(job, span);
        }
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
    void readMatrix(uint64_t a,uint64_t rows,uint64_t cols,uint64_t rs,uint64_t cs,uint64_t elem,Read cb) {
        submit(a,rows,cols,rs,cs,elem,{},std::move(cb),{});
    }
    void writeMatrix(uint64_t a,uint64_t rows,uint64_t cols,uint64_t rs,uint64_t cs,uint64_t elem,Bytes b,Done cb) {
        require(b.size()==rows*cols*elem,"matrix write size mismatch");
        submit(a,rows,cols,rs,cs,elem,std::move(b),{},std::move(cb));
    }
private:
    static constexpr size_t slots=16;
    static constexpr uint64_t scratch=0x180000;
    struct Span {uint64_t addr, offset, size;};
    struct Job {
        Bytes data;
        std::vector<Span> spans;
        size_t next=0, remaining=0;
        Read read; Done write;
    };
    GlobalMemoryAPI* gm_;
    size_t active_=0;
    std::array<bool,slots> busy_{};
    std::deque<std::shared_ptr<Job>> jobs_;
    std::deque<std::function<bool()>> local_;
    void submit(uint64_t a,uint64_t rows,uint64_t cols,uint64_t rs,uint64_t cs,uint64_t elem,Bytes b,Read read,Done write) {
        require(rows && cols && (elem==2 || elem==4),"invalid matrix DMA");
        Memory::checkH(a+(rows-1)*rs+(cols-1)*cs,elem);
        auto job=std::make_shared<Job>();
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
    void issue(const std::shared_ptr<Job>& job,Span s) {
        auto slot=std::find(busy_.begin(),busy_.end(),false)-busy_.begin();
        busy_[slot]=true;++active_;
        auto gm=gm_->getBaseAddr()+scratch+slot*hbmPage;
        auto done=[=]{
            busy_[slot]=false;--active_;
            if(--job->remaining==0) {
                if(job->read)job->read(job->data);else job->write();
            }
        };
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
    }
};
}
