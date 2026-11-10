#pragma once
#include <sst/elements/golem/globalmemory/globalmemory.h>
#include <algorithm>
#include <deque>
#include <stdexcept>
#include <functional>
#include <cstring>
namespace SST { namespace Golem { namespace Hybrid {
inline void require(bool v,const char* s){if(!v)throw std::runtime_error(s);}
// Functional HBM with four shared serialized bandwidth channels. This is an
// interface model, not Ramulator/NoC. Each worker still has exactly 2 MiB GM.
struct HBM {
 inline static std::vector<uint8_t> data;
 inline static uint64_t available[4]={0,0,0,0};
 inline static uint64_t readBytes=0,writeBytes=0;
};
class LTCMInterface:public GlobalMemoryAPI {
public:
 SST_ELI_REGISTER_SUBCOMPONENT(LTCMInterface,"hybrid","LTCMInterface",SST_ELI_ELEMENT_VERSION(1,0,0),"Bounded experimental HBM/GM interface",SST::Golem::GlobalMemoryAPI)
 LTCMInterface(ComponentId_t id,Params&p):GlobalMemoryAPI(id,p),gm(2*1024*1024,0){}
 using Bytes=std::vector<uint8_t>;
 using Read=std::function<void(const Bytes&)>;
 using Done=std::function<void()>;
 struct Pending{uint64_t due;Done action;};
 static constexpr size_t queueDepth=64;
 std::deque<Pending> queue;Bytes gm;uint64_t cycle=0,gmAvailable=0,readBytes=0,writeBytes=0;
 void tick(uint64_t c){cycle=c;std::vector<Done>done;
  for(auto i=queue.begin();i!=queue.end();)if(i->due<=c){done.push_back(std::move(i->action));i=queue.erase(i);}else ++i;
  for(auto&f:done)f();
 }
 bool idle()const{return queue.empty();}
 void checkG(uint64_t a,uint64_t n)const{require(a<=gm.size()&&n<=gm.size()-a,"GM out of bounds");}
 static void checkH(uint64_t a,uint64_t n){require(a<=HBM::data.size()&&n<=HBM::data.size()-a,"HBM out of bounds");}
 uint64_t hbmDue(uint64_t a,uint64_t n,bool write){
  const uint64_t channel=(a/4096)%4;
  auto due=std::max(cycle,HBM::available[channel])+20+(n+31)/32;
  HBM::available[channel]=due;if(write){HBM::writeBytes+=n;writeBytes+=n;}else{HBM::readBytes+=n;readBytes+=n;}return due;
 }
 void local(uint64_t n,Done cb){require(queue.size()<queueDepth,"GM interface queue full");auto due=std::max(cycle,gmAvailable)+2+(n+63)/64;gmAvailable=due;queue.push_back({due,std::move(cb)});}
 // The address strides describe software gather/swizzle, never arithmetic.
 void readMatrix(uint64_t a,uint64_t rows,uint64_t cols,uint64_t rs,uint64_t cs,uint64_t elem,Read cb){
  require(queue.size()<queueDepth,"HBM interface queue full");
  require(rows&&cols&&(elem==2||elem==4),"invalid gather");checkH(a+(rows-1)*rs+(cols-1)*cs,elem);
  const uint64_t charged=cs==elem?rows*((cols*elem+63)/64)*64:rows*cols*64;
  queue.push_back({hbmDue(a,charged,false),[=]{Bytes b(rows*cols*elem);for(uint64_t i=0;i<rows;++i)for(uint64_t j=0;j<cols;++j)
   std::memcpy(b.data()+(i*cols+j)*elem,HBM::data.data()+a+i*rs+j*cs,elem);cb(b);}});
 }
 void writeMatrix(uint64_t a,uint64_t rows,uint64_t cols,uint64_t rs,uint64_t cs,uint64_t elem,Bytes b,Done cb){
  require(queue.size()<queueDepth,"HBM interface queue full");
  require(rows&&cols&&b.size()==rows*cols*elem,"invalid scatter");checkH(a+(rows-1)*rs+(cols-1)*cs,elem);
  const uint64_t charged=cs==elem?rows*((cols*elem+63)/64)*64:rows*cols*64;
  queue.push_back({hbmDue(a,charged,true),[=]{for(uint64_t i=0;i<rows;++i)for(uint64_t j=0;j<cols;++j)
   std::memcpy(HBM::data.data()+a+i*rs+j*cs,b.data()+(i*cols+j)*elem,elem);cb();}});
 }
 void wr_to_globalmem(uint64_t a,size_t n,const Bytes&d)override{checkG(a,n);require(d.size()>=n,"short write");std::copy_n(d.begin(),n,gm.begin()+a);}
 void rd_from_globalmem(uint64_t a,size_t n,Bytes&d)override{checkG(a,n);d.assign(gm.begin()+a,gm.begin()+a+n);}
 bool localReadAsync(uint64_t a,size_t n,LocalMemoryClient,uint64_t t,LocalReadCallback cb)override{if(queue.size()>=queueDepth)return false;checkG(a,n);local(n,[=]{Bytes b;rd_from_globalmem(a,n,b);cb(true,t,b);});return true;}
 bool localWriteAsync(uint64_t a,const Bytes&b,LocalMemoryClient,uint64_t t,LocalWriteCallback cb)override{if(queue.size()>=queueDepth)return false;checkG(a,b.size());local(b.size(),[=]{wr_to_globalmem(a,b.size(),b);cb(true,t);});return true;}
 size_t localMaxRequestBytes()const override{return 1024;}
 void wr_to_network(uint64_t,size_t,Bytes&)override{throw std::runtime_error("NoC unavailable in interface model");}
 void rd_to_network(uint64_t,size_t,uint64_t)override{throw std::runtime_error("NoC unavailable in interface model");}
 void setBaseAddr(uint64_t a)override{require(a==0,"GM base must be zero");}
 uint64_t getBaseAddr()const override{return 0;}
 uint64_t getSize()const override{return gm.size();}
 void dma_write_to_host(uint64_t a,size_t n,const Bytes&d,DmaCallback cb,DmaRequestKind)override{
  require(queue.size()<queueDepth,"DMA interface queue full");
  require(d.size()>=n,"short DMA");checkH(a,n);Bytes b(d.begin(),d.begin()+n);
  queue.push_back({hbmDue(a,n,true),[=]{std::copy(b.begin(),b.end(),HBM::data.begin()+a);cb(true);}});
 }
 void dma_write_from_globalmem_to_host(uint64_t a,uint64_t b,size_t n,DmaCallback cb,DmaRequestKind k)override{
  localReadAsync(a,n,LocalMemoryClient::RoCC,0,[=](bool,uint64_t,const Bytes&d){dma_write_to_host(b,n,d,cb,k);});
 }
 void dma_read_from_host_to_globalmem(uint64_t a,size_t n,uint64_t b,DmaCallback cb,DmaRequestKind,const DmaConsumerMetadata&)override{
  require(queue.size()<queueDepth,"DMA interface queue full");
  checkH(a,n);checkG(b,n);queue.push_back({hbmDue(a,n,false),[=]{Bytes d(HBM::data.begin()+a,HBM::data.begin()+a+n);
   localWriteAsync(b,d,LocalMemoryClient::RoCC,0,[=](bool ok,uint64_t){cb(ok);});}});
 }
 void dma_update_consumer_progress(uint64_t,uint64_t,const DmaConsumerMetadata&)override{}
 uint64_t serial=0;std::map<uint64_t,bool>tokens;
 uint64_t dma_write_to_host_async(uint64_t a,size_t n,const Bytes&b)override{auto t=++serial;tokens[t]=false;dma_write_to_host(a,n,b,[=](bool ok){require(ok,"DMA failure");tokens[t]=true;},DmaRequestKind::Unknown);return t;}
 bool dma_completion_done(uint64_t t)const override{auto i=tokens.find(t);return i!=tokens.end()&&i->second;}
 void dma_completion_retire(uint64_t t)override{require(dma_completion_done(t),"DMA not acknowledged");tokens.erase(t);}
 bool controlNetworkAvailable()const override{return false;}
 bool sendControlMessage(uint32_t,const ControlTransportMessage&)override{return false;}
 void setControlMessageHandler(ControlMessageHandler)override{}
};
using Memory = LTCMInterface; // transport helper source compatibility
}}}
