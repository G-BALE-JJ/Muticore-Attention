#include <sst/elements/golem/hybrid/residentTensor.h>
#include <set>
#include <sst/elements/golem/ltcm/ltcm.h>
#include <sst/core/component.h>
#include <sst/elements/golem/tileunit/tileUnitAPI.h>
#include <sst/elements/golem/hybrid/control.h>
#include <sst/elements/golem/attention/reuseWindowGemm.h>
#include <sst/elements/golem/sfu/sfu.h>
#include <sst/elements/golem/alu/workerAlu.h>
#include <sst/elements/golem/hybrid/networkMemory.h>
#include <sst/elements/golem/hybrid/parallelNGemv.h>
#include <sst/elements/golem/hybrid/weightShare.h>
#include <array>
#include <fstream>
#include <memory>
#include <iomanip>
using namespace SST;using namespace SST::Golem;using namespace SST::Golem::Hybrid;
using Values=std::vector<double>;using Bytes=std::vector<uint8_t>;
struct Task{std::array<uint64_t,40> f{};uint64_t operator[](size_t i)const{return f[i];}};
static_assert(sizeof(Task)==40*sizeof(uint64_t),"task image ABI");
static Values unpack(const Bytes&b,uint32_t elem){Values v(b.size()/elem);for(size_t i=0;i<v.size();++i){
 if(elem==2){uint16_t h;std::memcpy(&h,b.data()+2*i,2);v[i]=golem_fp16_to_float(h);}else{float x;std::memcpy(&x,b.data()+4*i,4);v[i]=x;}}return v;}
static Bytes pack(const Values&v,uint32_t elem){Bytes b(v.size()*elem);for(size_t i=0;i<v.size();++i){
 if(elem==2){uint16_t h=golem_float_to_fp16(v[i]);std::memcpy(b.data()+2*i,&h,2);}else{float x=v[i];std::memcpy(b.data()+4*i,&x,4);}}return b;}
class Driver:public Component{
public:
 SST_ELI_REGISTER_COMPONENT(Driver,"hybrid","Driver",SST_ELI_ELEMENT_VERSION(1,0,0),"Single request hybrid manager runtime",COMPONENT_CATEGORY_UNCATEGORIZED)
 SST_ELI_DOCUMENT_PARAMS({"managers","Four workers per manager","1"},{"program","Program image",""},{"output","Result image",""},{"trace","Task trace",""},{"events","Phase and token events",""},{"real_network","Use production GlobalMemory/NoC/HBM","0"},{"hbm_node_bytes","HBM address capacity per node","134217728"},{"max_cycles","Maximum simulated accelerator cycles","100000000"},{"attention_concurrent","Overlap Prefill QK and Softmax on existing resources","0"},{"optimized_dataflow","Enable dependency scheduling and pinned LTCM producer/consumer reuse","0"},{"dataflow_dir","Software schedule metadata directory",""})
 SST_ELI_DOCUMENT_SUBCOMPONENT_SLOTS({"ltcm","Worker LTCM and DMA endpoint","SST::Golem::GlobalMemoryAPI"},{"manager_global_memory","Manager NoC endpoints","SST::Golem::GlobalMemoryAPI"},{"tile_unit","Native TU bank","SST::Golem::TileUnitAPI"},{"tile_engine","Production TE","SST::Golem::TileEngineAPI"},{"ltcm_interface","Bounded LTCM transport interface","SST::Golem::GlobalMemoryAPI"},{"sfu","Production full FP16 SFU","SST::Golem::SFUAPI"})
 struct AsyncSoftmax {bool active=false,done=false,reply=false,vectorPending=false;SFUVectorResult vr;Task task;uint64_t submitted=0,start=0,end=0,generation=0;};
 std::map<uint32_t,AsyncSoftmax> asyncSoftmax;
 std::map<uint64_t,std::pair<uint64_t,uint64_t>> taskTraffic;
 struct Worker{TileUnitAPI*tu=nullptr;TileEngineAPI*te=nullptr;LTCMAPI*ltcm=nullptr;Memory*fixture=nullptr;std::unique_ptr<NetworkMemory>network;SFUAPI*sfu=nullptr;
  std::unique_ptr<HybridWeightCohort>weightShare;bool shareFinished=false,inputCacheValid=false,inputCacheTracking=false;uint64_t inputCacheGeneration=0;std::array<uint64_t,5>inputCacheKey{};
  std::unique_ptr<WorkerAlu>alu;std::unique_ptr<ReuseWindowGemm>gemm;std::unique_ptr<ParallelNGemv>parallel;bool busy=false,done=false,vectorPending=false,replySent=false,fusedNormPhase=false;Task task;SFUVectorResult vr;
  uint64_t start=0,submitted=0,computeEnd=0,r=0,w=0,generation=0;};
 Driver(ComponentId_t id,Params&p):Component(id),managers(p.find<uint32_t>("managers",1)){
  hbmNodeBytes=p.find<uint64_t>("hbm_node_bytes",128ull<<20);maxCycles=p.find<uint64_t>("max_cycles",100000000);
  real=p.find<int>("real_network",0)!=0;events.open(p.find<std::string>("events",p.find<std::string>("trace")+".events.csv"));events<<"event,step,cycle,worker\n";
  output=p.find<std::string>("output");trace.open(p.find<std::string>("trace"));
  trace<<"wave,worker,manager,mode,kind,job,step,start_cycle,worker_start_cycle,worker_end_cycle,end_cycle,hbm_read_bytes,hbm_write_bytes,reuse_windows,array_launches,decode_parallel_n,tu_group_max,weight_slot_high_water,tu_launch_mask,tu_completion_mask\n";
  std::ifstream f(p.find<std::string>("program"),std::ios::binary);uint64_t h[4];f.read((char*)h,sizeof(h));
  require(f.good()&&h[0]==0x4859425249443031ull&&h[1]==managers.workers(),"bad hybrid image/topology");
  require(h[2]<1000000&&h[3]<=4*hbmNodeBytes,"image exceeds first-version admission limits");
  HBM::data.resize(h[3]);f.read((char*)HBM::data.data(),h[3]);tasks.resize(h[2]);f.read((char*)tasks.data(),tasks.size()*sizeof(Task));require(f.good(),"short program image");
  taskCompletion=p.find<int>("attention_task_completion",0)!=0;
  qReuse=p.find<int>("attention_q_reuse",0)!=0;
  packedLocal=p.find<int>("attention_packed_local",0)!=0;
  kvCache=p.find<int>("attention_kv_cache",0)!=0;kvPrefetch=p.find<int>("attention_kv_prefetch",0)!=0;
  deep=p.find<int>("attention_deep",0)!=0;
  concurrent=p.find<int>("attention_concurrent",0)!=0;
  const char* pinEnv=std::getenv("GOLEM_FFN_PIN_INPUT_ACROSS_TASKS");ffnPinInput=pinEnv&&std::strcmp(pinEnv,"0")!=0;
  const char* pipelineEnv=std::getenv("GOLEM_FFN_PRODUCER_PIPELINE");ffnProducerPipeline=pipelineEnv&&std::strcmp(pipelineEnv,"0")!=0;
  optimized=p.find<int>("optimized_dataflow",0)!=0;
  if(optimized){
   auto dir=p.find<std::string>("dataflow_dir");std::ifstream sf(dir+"/schedule.bin",std::ios::binary);
   uint64_t n=0;sf.read((char*)&n,8);require(n==tasks.size(),"bad DAG task count");
   successors.resize(n);remainingDeps.resize(n);taskFinished.assign(n,false);ready.resize(managers.workers());
   for(uint64_t i=0;i<n;++i){sf.read((char*)&remainingDeps[i],8);for(uint64_t j=0;j<remainingDeps[i];++j){uint64_t d;sf.read((char*)&d,8);require(d<i,"DAG not topological");successors[d].push_back(i);}}
   require(sf.good(),"short DAG metadata");
   for(uint64_t i=0;i<n;++i){if(tasks[i][2]==0)++prefillRemaining;if(tasks[i][3]!=7 && !remainingDeps[i])ready[tasks[i][1]].insert(i);}
   std::ifstream rf(dir+"/residency.bin",std::ios::binary);rf.read((char*)&n,8);
   for(uint64_t i=0;i<n;++i){std::array<uint64_t,9>x;rf.read((char*)x.data(),72);ResidentTensor t{x[0],x[1],x[2],x[3],x[4],x[5],x[6],x[7],x[8]};residency.emplace(t.task,t);}
   require(rf.good(),"short residency plan");residentLive.resize(managers.workers());
   residentEvidence.open(dir+"/resident_observed.bin",std::ios::binary);
  }
  for(uint32_t i=0;i<managers.workers();++i){auto w=std::make_unique<Worker>();
   w->tu=getSubComponentSlotInfo("tile_unit",true)->create<TileUnitAPI>(i,ComponentInfo::SHARE_NONE,getTimeConverter("1ns"),new Event::Handler2<Driver,&Driver::tileUnitDone,uint32_t>(this,i));
   w->te=getSubComponentSlotInfo("tile_engine",true)->create<TileEngineAPI>(i,ComponentInfo::SHARE_NONE);
   w->ltcm=getSubComponentSlotInfo(real?"ltcm":"ltcm_interface",true)->create<GlobalMemoryAPI>(i,ComponentInfo::SHARE_NONE);
   if(real)w->network=std::make_unique<NetworkMemory>(w->ltcm);
   else {w->fixture=dynamic_cast<Memory*>(w->ltcm);require(w->fixture,"interface memory missing");}
   w->sfu=getSubComponentSlotInfo("sfu",true)->create<SFUAPI>(i,ComponentInfo::SHARE_NONE);
   require(w->tu&&w->te&&w->ltcm&&w->sfu,"hybrid worker component missing");
   WorkerAlu::Config ac;ac.lanes=32;ac.explicitLinks=true;ac.dependencySchedule=true;
   ac.readOperandsPerCycle=128;ac.writeResultsPerCycle=128;ac.issuePerCycle=64;
   std::printf("[HYBRID_WORKER_ARCH] core=%u tu=64 cu_per_tu=64 ltcm_bytes=2097152 special_banks=4 alu_lanes=32 alu_reads=128 alu_writes=128 alu_issue=64 te_converters=1 sfu_converters=0\n",i);
   w->alu=std::make_unique<WorkerAlu>(ac);w->sfu->bindWorkerAlu(w->alu.get());
   w->te->bindResources(i,nullptr,w->ltcm,w->tu,nullptr,w->sfu);w->sfu->bindGlobalMemory(w->ltcm);w->sfu->setCoreInfo(i,managers.workers());
   if(real)w->ltcm->setControlMessageHandler([this,i](const ControlTransportMessage&m){inbox.push_back({i,m});});
   w->gemm=std::make_unique<ReuseWindowGemm>(w->ltcm,w->te);w->parallel=std::make_unique<ParallelNGemv>(w->te);workers.push_back(std::move(w));
  }
  const char* shareEnv=std::getenv("GOLEM_HYBRID_WEIGHT_SHARE");
  const uint32_t shareWidth=shareEnv?uint32_t(std::atoi(shareEnv)):0;
  require(shareWidth==0 || (real&&optimized&&workers.size()==16&&(shareWidth==2||shareWidth==4)),"unsupported hybrid sharing topology");
  if(shareWidth){
   const char* tiledShareEnv=std::getenv("GOLEM_HYBRID_WEIGHT_SHARE_TILED");
   const bool tiledShare=tiledShareEnv&&std::atoi(tiledShareEnv)!=0;
   std::map<uint64_t,std::map<uint32_t,uint64_t>> groups;
   for(uint64_t id=0;id<tasks.size();++id){const auto&t=tasks[id];
    if(t[2]==0&&t[3]==1&&t[16]==0&&t[38]&&!t[31]&&t[7]==64&&t[8]%64==0&&t[9]%64==0&&(t[9]>2048||t[8]>=4096||(tiledShare&&t[9]==2048&&t[8]>=256))){
     require(t[5]<=UINT32_MAX,"weight epoch overflow");
     require(groups[t[5]].emplace(t[1],id).second,"repeated weight epoch member");
    }
   }
   for(const auto& group:groups)for(uint32_t leader=0;leader<workers.size();leader+=shareWidth){
    bool complete=true;for(uint32_t j=0;j<shareWidth;++j)complete&=group.second.count(leader+j)!=0;
    if(!complete)continue;
    const auto& first=tasks[group.second.at(leader)];
    for(uint32_t j=0;j<shareWidth;++j){uint64_t id=group.second.at(leader+j);const auto&t=tasks[id];
     for(auto field:{8,9,12,13})require(t[field]==first[field],"incompatible weight cohort");
     sharedTasks.insert(id);weightOwners[{leader+j,uint32_t(group.first)}]=id;
     for(uint32_t k=0;k<shareWidth;++k)sharedPeers[id].push_back(group.second.at(leader+k));
    }
   }
   for(uint32_t i=0;i<workers.size();++i)workers[i]->weightShare=std::make_unique<HybridWeightCohort>(workers[i]->ltcm,i,shareWidth,
    [this,i](uint32_t epoch,uint64_t source,uint64_t destination,std::function<void(bool)> done){
     const auto owner=weightOwners.at({i,epoch});
     readMatrix(i,source,1,4096,8192,2,2,[this,i,destination,done](const Bytes&b){
      localWrite(i,destination-workers[i]->ltcm->getBaseAddr(),b,[done]{done(true);});
     },owner);
    });
  }
  if(real)for(uint32_t g=0;g<workers.size()/4;++g){
   auto* gm=getSubComponentSlotInfo("manager_global_memory",true)->create<GlobalMemoryAPI>(g,ComponentInfo::SHARE_NONE);
   require(gm,"manager endpoint missing");gm->setControlMessageHandler([this,g](const ControlTransportMessage&m){inbox.push_back({uint32_t(workers.size()+g),m});});managerMemory.push_back(gm);
  }
  registerClock("1GHz",new Clock::Handler2<Driver,&Driver::tick>(this));registerAsPrimaryComponent();primaryComponentDoNotEndSim();
 }
 void init(unsigned int phase)override{if(real){for(auto&w:workers)w->ltcm->init(phase);for(auto*gm:managerMemory)gm->init(phase);}}
 void setup()override{if(real){for(auto&w:workers)w->ltcm->setup();for(auto*gm:managerMemory)gm->setup();}}
 void complete(unsigned int phase)override{if(real){for(auto&w:workers)w->ltcm->complete(phase);for(auto*gm:managerMemory)gm->complete(phase);}}
 void finish()override{for(auto&w:workers){w->ltcm->finish();w->sfu->finish();w->tu->finish();w->te->finish();}for(auto*gm:managerMemory)gm->finish();}
 void tileUnitDone(Event*e,uint32_t worker){lastProgress=cycle;auto*ae=dynamic_cast<ArrayEvent*>(e);require(ae,"bad array event");workers.at(worker)->te->handleArrayDone(ae->getArrayID(),getCurrentSimTime("1GHz"));delete e;}
 bool drained()const{for(const auto& entry:asyncSoftmax)if(entry.second.active)return false;if(!managers.drained())return false;for(auto&w:workers)if(w->busy||!memoryIdle(*w)||w->te->isBusy()||w->gemm->active()||w->parallel->active()||w->vectorPending)return false;return true;}
 bool memoryIdle(const Worker&w)const{return real?w.network->idle():w.fixture->idle();}
 uint64_t reads(const Worker&w)const{return real?w.network->readBytes:w.fixture->readBytes;}
 uint64_t writes(const Worker&w)const{return real?w.network->writeBytes:w.fixture->writeBytes;}
 void event(const char*name,uint64_t step=0,uint32_t worker=0){events<<name<<','<<step<<','<<cycle<<','<<worker<<'\n';events.flush();}
 void readMatrix(uint32_t i,uint64_t a,uint64_t rows,uint64_t cols,uint64_t rs,uint64_t cs,uint64_t elem,Memory::Read cb,uint64_t owner=UINT64_MAX){
  if(owner==UINT64_MAX)owner=workers[i]->task[39];
  if(optimized){
   for(const auto& t:residentLive[i])if(t.covers(a,rows,cols,rs,cs,elem)){
    if(packedLocal&&(cols==1||t.offset(a+cs)==t.offset(a)+elem)&&(rows==1||t.offset(a+rs)==t.offset(a)+cols*elem)){
     localRead(i,t.local+t.offset(a),rows*cols*elem,[this,cb](const Bytes&b){lastProgress=cycle;residentReadBytes+=b.size();cb(b);});return;
    }
    auto data=std::make_shared<Bytes>(rows*cols*elem);auto row=std::make_shared<uint64_t>(0);auto pump=std::make_shared<Memory::Done>();
    *pump=[=]{uint64_t r=*row;uint64_t first=t.offset(a+r*rs),last=t.offset(a+r*rs+(cols-1)*cs)+elem;
     localRead(i,t.local+first,last-first,[=](const Bytes& b){for(uint64_t c=0;c<cols;++c)std::memcpy(data->data()+(r*cols+c)*elem,b.data()+t.offset(a+r*rs+c*cs)-first,elem);
      if(++*row<rows)(*pump)();else{*pump={};lastProgress=cycle;residentReadBytes+=data->size();cb(*data);}});
    };(*pump)();return;
   }
  }
  if(optimized){
   const uint64_t end=a+(rows-1)*rs+(cols-1)*cs+elem;bool overlap=false;
   for(const auto& t:residentLive[i])if(a<t.address+(t.rows-1)*t.rs+(t.cols-1)*t.cs+t.elem && t.address<end){overlap=true;break;}
   if(overlap){
    struct Piece{uint64_t address,offset,bytes;bool local;};auto pieces=std::make_shared<std::vector<Piece>>();bool any=false;
    for(uint64_t r=0;r<rows;++r)for(uint64_t c=0;c<cols;++c){
     uint64_t logical=a+r*rs+c*cs,source=logical;bool local=false;
     for(const auto& t:residentLive[i])if(t.covers(logical,1,1,elem,elem,elem)){source=t.local+t.offset(logical);local=true;any=true;break;}
     uint64_t offset=(r*cols+c)*elem;
     if(!pieces->empty() && pieces->back().local==local && pieces->back().address+pieces->back().bytes==source && pieces->back().offset+pieces->back().bytes==offset)pieces->back().bytes+=elem;
     else pieces->push_back({source,offset,elem,local});
    }
    if(any){auto data=std::make_shared<Bytes>(rows*cols*elem);auto next=std::make_shared<size_t>(0);auto pump=std::make_shared<Memory::Done>();
     *pump=[=]{auto part=pieces->at(*next);auto done=[=](const Bytes& b){std::copy(b.begin(),b.end(),data->begin()+part.offset);if(part.local)residentReadBytes+=b.size();if(++*next<pieces->size())(*pump)();else{*pump={};lastProgress=cycle;cb(*data);}};
      if(part.local)localRead(i,part.address,part.bytes,done);else readMatrix(i,part.address,1,part.bytes/elem,part.bytes,elem,elem,done,owner);
     };(*pump)();return;
    }
   }
  }
  auto progress=[this,cb=std::move(cb)](const Bytes& bytes){lastProgress=cycle;cb(bytes);};
  taskTraffic[owner].first+=rows*cols*elem;
  auto&w=*workers[i];if(real)w.network->readMatrix(a,rows,cols,rs,cs,elem,std::move(progress));else w.fixture->readMatrix(a,rows,cols,rs,cs,elem,std::move(progress));
 }
 void writeMatrix(uint32_t i,uint64_t a,uint64_t rows,uint64_t cols,uint64_t rs,uint64_t cs,uint64_t elem,Bytes b,Memory::Done cb,uint64_t owner=UINT64_MAX){
  if(owner==UINT64_MAX)owner=workers[i]->task[39];
  for(auto& worker:workers){auto& cache=*worker;
   if(cache.inputCacheTracking){const auto& k=cache.inputCacheKey;
    const uint64_t end=a+(rows-1)*rs+(cols-1)*cs+elem;
    const uint64_t cachedEnd=k[0]+(k[1]-1)*k[3]+(k[2]-1)*k[4]+2;
    if(a<cachedEnd&&k[0]<end){cache.inputCacheValid=false;++cache.inputCacheGeneration;}
   }
  }
  if(optimized){
   const uint64_t id=owner;auto range=residency.equal_range(id);auto found=std::find_if(range.first,range.second,[&](const auto& entry){return entry.second.covers(a,rows,cols,rs,cs,elem);});
   if(found!=range.second && found->second.covers(a,rows,cols,rs,cs,elem)){
    auto t=found->second;auto& live=residentLive[i];
    live.erase(std::remove_if(live.begin(),live.end(),[&](const ResidentTensor& old){return old.task!=t.task && old.local<t.local+t.size() && t.local<old.local+old.size();}),live.end());
    if(std::none_of(live.begin(),live.end(),[&](const ResidentTensor& old){return old.task==t.task && old.address==t.address;}))live.push_back(t);
    if(packedLocal&&(cols==1||t.offset(a+cs)==t.offset(a)+elem)&&(rows==1||t.offset(a+rs)==t.offset(a)+cols*elem)){
     localWrite(i,t.local+t.offset(a),b,[this,a,rows,cols,rs,cs,elem,b,cb]{
      std::array<uint64_t,6>header{a,rows,cols,rs,cs,elem};residentEvidence.write((char*)header.data(),48);residentEvidence.write((char*)b.data(),b.size());residentEvidence.flush();residentWriteBytes+=b.size();lastProgress=cycle;cb();});return;
    }
    auto row=std::make_shared<uint64_t>(0);auto pump=std::make_shared<Memory::Done>();
    *pump=[=]{uint64_t r=*row;uint64_t first=t.offset(a+r*rs);Bytes packed(b.begin()+r*cols*elem,b.begin()+(r+1)*cols*elem);
     localWrite(i,t.local+first,packed,[=]{if(++*row<rows)(*pump)();else{*pump={};
      std::array<uint64_t,6>header{a,rows,cols,rs,cs,elem};residentEvidence.write((char*)header.data(),48);residentEvidence.write((char*)b.data(),b.size());residentEvidence.flush();
      residentWriteBytes+=b.size();lastProgress=cycle;cb();}});
    };(*pump)();return;
   }
  }
  taskTraffic[owner].second+=rows*cols*elem;
  auto&w=*workers[i];if(real){auto mirror=b;w.network->writeMatrix(a,rows,cols,rs,cs,elem,std::move(b),[=]{
   for(uint64_t r=0;r<rows;++r)for(uint64_t c=0;c<cols;++c)std::memcpy(HBM::data.data()+a+r*rs+c*cs,mirror.data()+(r*cols+c)*elem,elem);
   cb();});}else w.fixture->writeMatrix(a,rows,cols,rs,cs,elem,std::move(b),std::move(cb));
 }
 void localRead(uint32_t i,uint64_t addr,size_t n,Memory::Read cb){
  auto&w=*workers[i];addr+=w.ltcm->getBaseAddr();if(real)w.network->localRead(addr,n,std::move(cb));
  else require(w.ltcm->localReadAsync(addr,n,LocalMemoryClient::RoCC,0,[cb](bool ok,uint64_t,const Bytes&b){require(ok,"local read failed");cb(b);}),"local read rejected");
 }
 void localWrite(uint32_t i,uint64_t addr,const Bytes&b,Memory::Done cb){
  auto&w=*workers[i];addr+=w.ltcm->getBaseAddr();if(real)w.network->localWrite(addr,b,std::move(cb));
  else require(w.ltcm->localWriteAsync(addr,b,LocalMemoryClient::RoCC,0,[cb](bool ok,uint64_t){require(ok,"local write failed");cb();}),"local write rejected");
 }
 void finishTask(uint32_t i){auto&w=*workers[i];w.done=true;}
 void writeResult(uint32_t i,Values values,uint64_t addr,uint64_t rows,uint64_t cols,uint64_t rs,uint64_t cs,uint32_t elem,std::function<void()> cb,uint64_t owner=UINT64_MAX){
  writeMatrix(i,addr,rows,cols,rs,cs,elem,pack(values,elem),std::move(cb),owner);
 }
 void launch(uint32_t i,const Task&t){auto&w=*workers[i];if(!real){managers.begin(i,Mode(t[2]),managers.generation(),concurrent);w.busy=true;w.submitted=cycle;}w.done=false;w.task=t;w.start=cycle;w.generation=managers.generation();w.r=reads(w);w.w=writes(w);w.replySent=false;
  if(!cacheableFfnInput(t)){w.inputCacheValid=false;w.inputCacheTracking=false;}
  if(kvPrefetch&&t[2]==0&&t[3]==1&&t[16])prefetchNext(i,t);
  if(t[3]==9){fusedAddNorm(i,t);return;}
  if(t[3]==8){commitCache(i,t);return;}
  if(t[3]==1){if(t[31])parallelGemv(i,t);else gemm(i,t);return;}
  if(t[3]==4){softmax(i,t);return;}
  if(t[3]==5){ // Dynamic embedding lookup from previous greedy token, not a teacher-forced token.
   readMatrix(i,t[4],1,1,t[32]?t[32]:2,t[32]?t[32]:2,t[32]?t[32]:2,[this,i,t](const Bytes&b){uint32_t token=0;std::memcpy(&token,b.data(),t[32]?t[32]:2);require(token<t[9],"embedding token out of range");
    readMatrix(i,t[5]+uint64_t(token)*t[8]*2,1,t[8],t[8]*2,2,2,[this,i,t](const Bytes&v){writeMatrix(i,t[6],1,t[8],t[14],t[15],2,v,[this,i]{finishTask(i);});});});return;
  }
  if(t[3]==6){readMatrix(i,t[4],1,t[8],t[10],t[11],2,[this,i,t](const Bytes&b){auto v=unpack(b,2);uint32_t token=std::max_element(v.begin(),v.end())-v.begin();uint32_t tokenBytes=t[32]?t[32]:2;Bytes out(tokenBytes);std::memcpy(out.data(),&token,tokenBytes);
    writeMatrix(i,t[6],1,1,tokenBytes,tokenBytes,tokenBytes,out,[this,i]{finishTask(i);});});return;}
  readMatrix(i,t[4],t[7],t[8],t[10],t[11],2,[this,i,t](const Bytes&b){
   if(t[3]==3){writeMatrix(i,t[6],t[7],t[8],t[14],t[15],2,b,[this,i]{finishTask(i);});return;}
   require(t[3]==2,"unknown task opcode");auto input=unpack(b,2);
   uint64_t rows=(t[16]==1 || t[16]==3 || t[16]==4 || t[16]==6)?t[7]:1;
   readMatrix(i,t[5],rows,t[8],t[12],t[13],2,[this,i,t,input](const Bytes&coef){
    Values coefficients=unpack(coef,2);std::vector<uint32_t>positions(t[7]);for(uint32_t r=0;r<t[7];++r)positions[r]=r;
    SFUVectorRequest req;req.op=SFUVectorOp(t[16]);req.input=&input;req.coefficients=&coefficients;req.positions=&positions;req.rowWidth=t[8];req.activeWidth=t[8];req.coefficientStride=t[8];
    auto&w=*workers[i];w.vr={};require(w.sfu->issueVectorOp(req,&w.vr),"SFU vector admission failed");w.vectorPending=true;
   });
  });
 }
 void fusedAddNorm(uint32_t i,const Task&t){
  readMatrix(i,t[4],t[7],t[8],t[10],t[11],2,[this,i,t](const Bytes& a){
   readMatrix(i,t[5],t[7],t[8],t[12],t[13],2,[this,i,t,a](const Bytes& b){
    Values input=unpack(a,2),coefficient=unpack(b,2);SFUVectorRequest req;
    req.op=SFUVectorOp(3);req.input=&input;req.coefficients=&coefficient;req.rowWidth=t[8];req.activeWidth=t[8];req.coefficientStride=t[8];
    auto&w=*workers[i];w.vr={};w.fusedNormPhase=false;require(w.sfu->issueVectorOp(req,&w.vr),"fused Add rejected");w.vectorPending=true;
   });
  });
 }
 void fusedNorm(uint32_t i,const Task&t,Values input){
  // The already rounded FP16 Add result is forwarded to RMSNorm. It is also
  // published for the later residual consumer, with the original precision.
  writeResult(i,input,t[35],t[7],t[8],t[14],t[15],2,[this,i,t,input]{
   readMatrix(i,t[34],1,t[8],t[36],t[37],2,[this,i,t,input](const Bytes& gamma){
    Values coefficient=unpack(gamma,2);SFUVectorRequest req;req.op=SFUVectorOp(2);req.input=&input;req.coefficients=&coefficient;req.rowWidth=t[8];req.activeWidth=t[8];req.coefficientStride=t[8];
    auto&w=*workers[i];w.vr={};w.fusedNormPhase=true;require(w.sfu->issueVectorOp(req,&w.vr),"fused Norm rejected");w.vectorPending=true;
   });
  });
 }
 // Cache ledger and prefix digest are host-side verification/control metadata,
 // not a cache copy, compute resource or modeled accelerator storage.
 struct Cache {uint64_t k=0,v=0,capacity=0,dim=0,valid=0,kHash=0,vHash=0;};
 std::map<std::pair<uint64_t,uint64_t>,Cache>cache;
 uint64_t digest(uint64_t address,uint64_t bytes)const{
  Memory::checkH(address,bytes);uint64_t h=1469598103934665603ull;
  for(uint64_t j=0;j<bytes;++j){h^=HBM::data[address+j];h*=1099511628211ull;}return h;
 }
 void commitCache(uint32_t i,const Task&t){
  KVLayout shape{t[4],t[5],1,1,uint32_t(t[9]),uint32_t(t[8])};shape.validate();
  auto key=std::make_pair(t[20],t[21]);auto& c=cache[key];
  if(!c.capacity){require(t[16]==0,"KV first write must be Prefill");c.k=t[4];c.v=t[5];c.capacity=t[9];c.dim=t[8];}
  require(c.k==t[4]&&c.v==t[5]&&c.capacity==t[9]&&c.dim==t[8],"KV address/shape changed between phases");
  require(c.valid==t[16]&&t[7]&&t[7]<=c.capacity-c.valid,"KV append position/capacity mismatch");
  if(c.valid)require(digest(c.k,c.valid*c.dim*2)==c.kHash&&digest(c.v,c.valid*c.dim*2)==c.vHash,"KV append modified existing prefix");
  c.valid+=t[7];c.kHash=digest(c.k,c.valid*c.dim*2);c.vHash=digest(c.v,c.valid*c.dim*2);
  std::printf("[KV_COMMIT] layer=%llu head=%llu k=%llu v=%llu valid=%llu prefix_unchanged=1 cycle=%llu\n",(unsigned long long)t[20],(unsigned long long)t[21],(unsigned long long)c.k,(unsigned long long)c.v,(unsigned long long)c.valid,(unsigned long long)cycle);finishTask(i);
 }
 bool committedKV(uint64_t a,uint64_t rows,uint64_t cols,uint64_t rs,uint64_t cs)const{
  uint64_t end=a+(rows-1)*rs+(cols-1)*cs+2;
  for(const auto& entry:cache){const auto& c=entry.second;for(uint64_t base:{c.k,c.v})if(a>=base&&end<=base+c.valid*c.dim*2)return true;}return false;
 }
 void readKV(uint32_t i,const std::array<uint64_t,6>& key,Memory::Read cb,uint64_t owner,bool speculative=false){
  auto& slots=kvSlots[i];uint32_t slot=16;
  for(uint32_t j=0;j<16;++j)if(slots[j].valid&&slots[j].key==key){slot=j;++kvHits;break;}
  if(slot==16){
   for(uint32_t j=0;j<16;++j)if(!slots[j].valid){slot=j;break;}
   if(slot==16)for(uint32_t j=0;j<16;++j)if(!slots[j].loading&&!slots[j].users&&(slot==16||slots[j].age<slots[slot].age))slot=j;
   if(slot==16){if(!speculative)readMatrix(i,key[0],key[1],key[2],key[3],key[4],key[5],std::move(cb),owner);return;}
   auto& s=slots[slot];s={};s.valid=true;s.loading=true;s.key=key;s.age=++kvAge;++kvMisses;if(speculative)++kvPrefetches;
   if(cb)s.waiters.push_back(std::move(cb));
   readMatrix(i,key[0],key[1],key[2],key[3],key[4],key[5],[this,i,slot](const Bytes&b){
    localWrite(i,0x160000+slot*8192,b,[this,i,slot]{auto&s=kvSlots[i][slot];s.loading=false;auto waiters=std::move(s.waiters);s.waiters.clear();for(auto&cb:waiters)readKVSlot(i,slot,std::move(cb));});
   },owner);return;
  }
  auto&s=slots[slot];s.age=++kvAge;
  if(!cb)return;
  if(s.loading)s.waiters.push_back(std::move(cb));else readKVSlot(i,slot,std::move(cb));
 }
 void readKVSlot(uint32_t i,uint32_t slot,Memory::Read cb){auto&s=kvSlots[i][slot];++s.users;
  localRead(i,0x160000+slot*8192,s.key[1]*s.key[2]*s.key[5],[this,i,slot,cb](const Bytes&b){--kvSlots[i][slot].users;cb(b);});
 }
 void prefetchNext(uint32_t i,const Task&t){
  for(uint64_t id=t[39]+1;id<tasks.size();++id){auto next=tasks[id];if(next[1]!=i)continue;
   if(next[2]!=0||next[3]==8)return;
   if(next[3]!=1)continue;
   if(!next[16])return;
   if(next[8]>64||next[9]>64)return;
   std::array<uint64_t,6> key{next[5],next[8],next[9],next[13],next[12],2};
   if(key[1]*key[2]*2<=8192&&committedKV(key[0],key[1],key[2],key[3],key[4]))readKV(i,key,{},id,true);
   return;
  }
 }
 void readWeight(uint32_t i,const Task&t,uint32_t nt,uint32_t kt,uint32_t tiles,Memory::Read cb){
  uint64_t nr=std::min<uint64_t>(tiles*64,t[8]-nt*64),kr=std::min<uint64_t>(64,t[9]-kt*64);
  if(t[38]){
   require(t[16]==0 && nr==tiles*64 && kr==64 && t[9]%64==0,"invalid packed weight descriptor");
   // Same bytes and 16 existing DMA landing slots. Each 64x64 tile is now
   // contiguous; the real NetworkMemory path still splits it at 4-KiB pages.
   readMatrix(i,t[5]+uint64_t(nt)*64*t[13]+uint64_t(kt)*8192,
              tiles,4096,64*t[13],2,2,std::move(cb));
  }else{
   uint64_t a=t[5]+kt*64*t[12]+nt*64*t[13];
   if(kvCache&&t[2]==0&&t[16]&&nr*kr*2<=8192&&committedKV(a,nr,kr,t[13],t[12]))readKV(i,{a,nr,kr,t[13],t[12],2},std::move(cb),t[39]);
   else readMatrix(i,a,nr,kr,t[13],t[12],2,std::move(cb));
  }
 }
 void parallelGemv(uint32_t i,const Task&t){
  require(t[2]<=1&&t[7]==1&&t[16]==0&&t[26]==2&&t[8]<=4096,"invalid parallel N task");
  auto&w=*workers[i];
  ParallelNGemv::WeightBatch batchWeight=[this,i,t](uint32_t nt,uint32_t tiles,uint32_t kt,ParallelNGemv::Loaded cb){
    uint64_t nr=std::min<uint64_t>(tiles*64,t[8]-nt*64),kr=std::min<uint64_t>(64,t[9]-kt*64);
    readWeight(i,t,nt,kt,tiles,
     [this,i,nr,kr,tiles,cb](const Bytes& b){
      Bytes packed(tiles*8192,0);
      for(uint64_t n=0;n<nr;++n)std::copy_n(b.begin()+n*kr*2,kr*2,packed.begin()+n*128);
      localWrite(i,0x90000,packed,[this,i,tiles,cb]{
       localRead(i,0x90000,tiles*8192,[cb](const Bytes& bytes){cb(unpack(bytes,2));});});
     });
   };
  w.parallel->start((t[8]+63)/64,(t[9]+63)/64,
   [this,i,t](uint32_t kt,ParallelNGemv::Loaded cb){
    uint64_t count=std::min<uint64_t>(64,t[9]-kt*64);
    readMatrix(i,t[4]+kt*64*t[11],1,count,t[10],t[11],2,[this,i,cb](const Bytes& b){
     Bytes a(128,0);std::copy(b.begin(),b.end(),a.begin());
     localWrite(i,0x10000,a,[this,i,cb]{localRead(i,0x10000,128,[cb](const Bytes& bytes){cb(unpack(bytes,2));});});
    });
   },
   [this,i,t](uint32_t nt,uint32_t kt,uint32_t slot,ParallelNGemv::Loaded cb){
    uint64_t nr=std::min<uint64_t>(64,t[8]-nt*64),kr=std::min<uint64_t>(64,t[9]-kt*64);
    readWeight(i,t,nt,kt,1,
     [this,i,nr,kr,slot,cb](const Bytes& b){
      Bytes packed(8192,0);for(uint64_t n=0;n<nr;++n)std::copy_n(b.begin()+n*kr*2,kr*2,packed.begin()+n*128);
      uint64_t addr=0x90000+slot*8192;
      localWrite(i,addr,packed,[this,i,addr,cb]{localRead(i,addr,8192,[cb](const Bytes& bytes){cb(unpack(bytes,2));});});
     });
   },
   [this,i,t](const Values& values,std::function<void()> done){
    require(values.size()==((t[8]+63)/64)*64,"parallel output shape mismatch");
    writeResult(i,Values(values.begin(),values.begin()+t[8]),t[6],1,t[8],t[14],t[15],2,std::move(done));
   },[this,i]{finishTask(i);},t[31]==3,(t[31]&4)!=0,((t[31]&8)&&t[8]>=2048&&t[9]%64==0)?batchWeight:ParallelNGemv::WeightBatch{});
 }
 void attentionInput(uint32_t i,const Task&t,uint64_t kt,uint64_t count,Memory::Read cb){
  uint64_t a=t[4]+kt*64*t[11];
  if(qReuse&&t[2]==0&&t[16]==1&&t[7]*count*2<=8192)readKV(i,{a,t[7],count,t[10],t[11],2},std::move(cb),t[39]);
  else readMatrix(i,a,t[7],count,t[10],t[11],2,std::move(cb));
 }
 bool cacheableFfnInput(const Task&t)const{
  const char* kw=std::getenv("GOLEM_REUSE_WINDOW_K_TILES");
  return ffnPinInput&&t[2]==0&&t[3]==1&&!t[31]&&t[16]==0&&t[38]&&t[7]==64&&t[9]==2048&&t[14]==16384&&(!kw||std::atoi(kw)==32);
 }
 void gemm(uint32_t i,const Task&t){auto&w=*workers[i];
  const bool kstream=t[33]!=0;require(!kstream||(t[2]==0&&t[16]==0&&t[7]==64&&t[8]==1024),"bad K stream");
  ReuseWindowGemm::Initial partial;
  if(kstream&&(t[33]&2))partial=[this,i](uint32_t nt,ReuseWindowGemm::Loaded cb){localRead(i,0x50000+uint64_t(nt)*16384,16384,[cb](const Bytes&b){cb(true,unpack(b,4));});};
  const bool pinInput=cacheableFfnInput(t);
  const std::array<uint64_t,5> key{t[4],t[7],t[9],t[10],t[11]};
  const bool inputHit=pinInput&&w.inputCacheValid&&w.inputCacheKey==key;
  w.inputCacheValid=false;w.inputCacheTracking=pinInput;if(pinInput)w.inputCacheKey=key;
  const uint64_t inputGeneration=w.inputCacheGeneration;
  std::function<uint64_t(uint32_t)> directInput;
  if(inputHit)directInput=[base=w.ltcm->getBaseAddr()+0x10000,rows=t[7]](uint32_t kt){return base+uint64_t(kt)*rows*128;};
  const bool shared=sharedTasks.count(t[39]);w.shareFinished=false;if(shared)w.weightShare->begin(uint32_t(t[5]));std::vector<uint32_t>tiles((t[8]+63)/64);for(uint32_t n=0;n<tiles.size();++n)tiles[n]=n;
  w.gemm->start(t[7],(t[9]+63)/64,tiles,w.ltcm->getBaseAddr()+0x10000,w.ltcm->getBaseAddr()+0x90000,w.ltcm->getBaseAddr()+0xa0000,
   [this,i,t](uint32_t kt,ReuseWindowGemm::Loaded cb){uint64_t count=std::min<uint64_t>(64,t[9]-kt*64);
    attentionInput(i,t,kt,count,[=](const Bytes&b){auto x=unpack(b,2);Values padded(t[7]*64,0);for(uint32_t r=0;r<t[7];++r)std::copy_n(x.begin()+r*count,count,padded.begin()+r*64);cb(true,padded);});},
   [](uint32_t nt,uint32_t kt){return (uint64_t(nt)<<32)|kt;},
   [this,i,t](uint32_t nt,const Values&v){uint64_t count=std::min<uint64_t>(64,t[8]-nt*64);Values out(t[7]*count);
    for(uint32_t r=0;r<t[7];++r)std::copy_n(v.begin()+r*64,count,out.begin()+r*count);
    if(t[33]&1){localWrite(i,0x50000+uint64_t(nt)*16384,pack(out,4),[this,i]{workers[i]->gemm->resumeOutput();});return;}
    writeResult(i,out,t[6]+nt*64*t[15],t[7],count,t[14],t[15],t[26],[this,i]{workers[i]->gemm->resumeOutput();});},
   [this,i,t,pinInput,inputHit,key,inputGeneration](bool ok){require(ok,"ReuseWindowGemm failed");
    if(pinInput){workers[i]->inputCacheKey=key;workers[i]->inputCacheValid=workers[i]->inputCacheGeneration==inputGeneration;
     std::printf("[HYBRID_FFN_A_REUSE] core=%u task=%llu hit=%u retained_bytes=262144 saved_hbm_bytes=%u capacity_added=0\n",i,(unsigned long long)t[39],inputHit?1:0,inputHit?262144:0);
    }
    const char* diagnostic=std::getenv("GOLEM_HYBRID_GEMM_DIAGNOSTICS");
    if(diagnostic && std::strcmp(diagnostic,"0")!=0){
     auto& g=*workers[i]->gemm;
     std::printf("[HYBRID_GEMM_DIAGNOSTIC] core=%u task=%llu mode=%llu step=%llu m=%llu n=%llu k=%llu start=%llu end=%llu local_read=%llu local_write=%llu c_read=%llu c_write=%llu transfer_overlap=%llu group_overlap=%llu group_program=%llu group_compute=%llu\n",
      i,(unsigned long long)t[39],(unsigned long long)t[2],(unsigned long long)t[30],
      (unsigned long long)t[7],(unsigned long long)t[8],(unsigned long long)t[9],
      (unsigned long long)workers[i]->start,(unsigned long long)cycle,
      (unsigned long long)g.localReadBytes(),(unsigned long long)g.localWriteBytes(),
      (unsigned long long)g.cReadBytes(),(unsigned long long)g.cWriteBytes(),
      (unsigned long long)g.transferOverlapCycles(),(unsigned long long)g.groupOverlapCycles(),
      (unsigned long long)g.groupProgramCycles(),(unsigned long long)g.groupComputeArrayCycles());
     g.trace(i,uint32_t(t[39]),uint32_t(t[30]),"hybrid");
    }
    if(sharedTasks.count(t[39]))workers[i]->shareFinished=true;else finishTask(i);},partial,directInput,t[2]==0&&t[16]==0&&std::getenv("GOLEM_FFN_OUTPUT_PIPELINE")&&std::atoi(std::getenv("GOLEM_FFN_OUTPUT_PIPELINE"))!=0,
   [this,i,t](uint64_t address,uint64_t dst,std::function<void(bool)> cb){uint32_t nt=address>>32,kt=uint32_t(address);uint64_t nr=std::min<uint64_t>(64,t[8]-nt*64),kr=std::min<uint64_t>(64,t[9]-kt*64);
    if(sharedTasks.count(t[39])){
     workers[i]->weightShare->fetch(uint32_t(t[5]),t[5]+uint64_t(nt)*64*t[13]+uint64_t(kt)*8192,dst,std::move(cb));return;
    }
    // Packed B tile is column-major: each CU receives one output column.
    readWeight(i,t,nt,kt,1,[=](const Bytes&b){Bytes packed(8192,0);for(uint64_t n=0;n<nr;++n)std::copy_n(b.begin()+n*kr*2,kr*2,packed.begin()+n*128);
      localWrite(i,dst-workers[i]->ltcm->getBaseAddr(),packed,[cb]{cb(true);});});
   },{},{},0,false,{},false,{},ReuseWindowGemm::Semantics(t[16]),(t[33]&1)?4:2);
 }
 void softmax(uint32_t i,const Task&t){
  if(t[2]==0&&t[38])for(const auto& r:residentLive[i]){
   if(r.address==t[4]&&r.rows==t[7]&&r.cols==t[8]&&r.elem==4){
    issueSoftmax(i,t,r.local);return;
   }
  }
  readMatrix(i,t[4],t[7],t[8],t[10],t[11],4,[this,i,t](const Bytes&b){
   localWrite(i,0x110000,b,[this,i,t]{issueSoftmax(i,t,0x110000);});
  },t[39]);
 }
 void issueSoftmax(uint32_t i,const Task&t,uint64_t scoreLocal){
  AttentionTileRequest r;r.tag=t[23];r.jobId=t[23];r.onlineHeadIndex=0;r.localScoreAddr=workers[i]->ltcm->getBaseAddr()+scoreLocal;r.rows=t[7];r.cols=t[8];r.headDim=t[20];r.kvTileIndex=t[21];r.numKvTiles=t[22];r.keyBegin=t[24];r.globalRowBegin=t[25];r.causal=true;r.firstTileForJob=t[21]==0;
  const char* directPEnv=std::getenv("GOLEM_ATTENTION_PACKED_P_OUTPUT");
  if(real && packedLocal && directPEnv && std::strcmp(directPEnv,"0")!=0) {
   auto range=residency.equal_range(t[39]);
   auto it=std::find_if(range.first,range.second,[&](const auto& entry){const auto& x=entry.second;
    return x.covers(t[6],t[7],t[8],t[14],t[15],2) && x.offset(t[6])==0 &&
     (t[8]==1||x.offset(t[6]+t[15])==2) && (t[7]==1||x.offset(t[6]+t[14])==t[8]*2);});
   if(it!=range.second)r.localPackedPAddr=workers[i]->ltcm->getBaseAddr()+it->second.local;
  }
  if(concurrent)event("attention_sfu_begin",t[39],i);
  require(workers[i]->sfu->issueAttentionTile(r,[this,i,t,scoreLocal,packedP=r.localPackedPAddr](bool ok,const AttentionTileResult&result){require(ok,"attention SFU failed");if(concurrent)event("attention_sfu_end",t[39],i);
   Values scale(t[7]*t[20]);for(uint32_t row=0;row<t[7];++row)std::fill_n(scale.begin()+row*t[20],t[20],result.oldOutputScale[row]);
   if(packedP) {
    require(result.observedPackedP.size()==t[7]*t[8]*2,"packed P observation size");
    auto range=residency.equal_range(t[39]);auto it=std::find_if(range.first,range.second,[&](const auto& entry){return entry.second.address==t[6];});
    require(it!=range.second,"packed P lifetime missing");const auto resident=it->second;auto& live=residentLive[i];
    live.erase(std::remove_if(live.begin(),live.end(),[&](const ResidentTensor& old){return old.task!=resident.task && old.local<resident.local+resident.size() && resident.local<old.local+old.size();}),live.end());
    live.push_back(resident);
    // Validation-only evidence. PV still reads the ACKed physical LTCM bytes.
    std::array<uint64_t,6> header{t[6],t[7],t[8],t[14],t[15],2};
    residentEvidence.write((char*)header.data(),48);residentEvidence.write((char*)result.observedPackedP.data(),result.observedPackedP.size());residentEvidence.flush();
    residentWriteBytes+=result.observedPackedP.size();lastProgress=cycle;
    writeResult(i,scale,t[27],t[7],t[20],t[20]*2,2,2,[this,i,t]{if(concurrent&&asyncSoftmax[i].active&&asyncSoftmax[i].task[39]==t[39])asyncSoftmax[i].done=true;else finishTask(i);},t[39]);
    return;
   }
   localRead(i,scoreLocal,t[7]*t[8]*4,[this,i,t,scale](const Bytes&b){
    writeResult(i,unpack(b,4),t[6],t[7],t[8],t[14],t[15],2,[this,i,t,scale]{
     writeResult(i,scale,t[27],t[7],t[20],t[20]*2,2,2,[this,i,t]{if(concurrent&&asyncSoftmax[i].active&&asyncSoftmax[i].task[39]==t[39])asyncSoftmax[i].done=true;else finishTask(i);},t[39]);},t[39]);
   });
  }),"attention admission rejected");
 }
 void retire(uint32_t i){
  auto&w=*workers.at(i);auto&t=w.task;require(w.busy&&w.replySent,"unexpected completion");
  lastProgress=cycle;managers.complete(i,w.generation);
  if(optimized){uint64_t id=t[39];require(!taskFinished[id],"duplicate DAG completion");taskFinished[id]=true;++finishedTasks;if(t[2]==0){require(prefillRemaining,"Prefill count underflow");--prefillRemaining;}residentLive[i].erase(std::remove_if(residentLive[i].begin(),residentLive[i].end(),[&](const ResidentTensor& r){return taskFinished[r.last];}),residentLive[i].end());
   for(auto child:successors[id]){require(remainingDeps[child],"DAG dependency underflow");if(!--remainingDeps[child] && tasks[child][3]!=7)ready[tasks[child][1]].insert(child);}}
  trace<<t[0]<<','<<i<<','<<i/4<<','<<t[2]<<','<<t[3]<<','<<t[23]<<','<<t[30]<<','<<w.submitted<<','<<w.start<<','<<w.computeEnd<<','<<cycle<<','<<(concurrent?taskTraffic[t[39]].first:reads(w)-w.r)<<','<<(concurrent?taskTraffic[t[39]].second:writes(w)-w.w)<<','<<(t[3]==1&&!t[31]?w.gemm->windows():0)<<','<<(t[3]==1?(t[31]?w.parallel->launches():w.gemm->launches()):0)<<','<<t[31]<<','<<(t[31]?w.parallel->maxTus():0)<<','<<(t[31]?w.parallel->slotHighWater():0)<<','<<(t[31]?w.parallel->launchMask():0)<<','<<(t[31]?w.parallel->completionMask():0)<<'\n';trace.flush();w.busy=false;
  if(t[3]==6)event("token_ready",t[30],i);
 }
 bool secondary(const Task&t)const{return concurrent&&t[2]==0&&(t[3]==4||(deep&&t[3]==2));}
 bool teAttention(const Task&t)const{return concurrent&&t[2]==0&&t[3]==1&&(t[16]==1||(deep&&t[16]==2)||(ffnProducerPipeline&&t[16]==0));}
 void asyncSfu(uint32_t i,const Task&t){
  if(t[3]==4){softmax(i,t);return;}
  require(deep&&t[3]==2,"invalid secondary opcode");
  readMatrix(i,t[4],t[7],t[8],t[10],t[11],2,[this,i,t](const Bytes&b){
   auto input=unpack(b,2);uint64_t rows=(t[16]==1||t[16]==3||t[16]==4||t[16]==6)?t[7]:1;
   readMatrix(i,t[5],rows,t[8],t[12],t[13],2,[this,i,t,input](const Bytes&coef){
    Values coefficients=unpack(coef,2);std::vector<uint32_t>positions(t[7]);for(uint32_t r=0;r<t[7];++r)positions[r]=r;
    SFUVectorRequest req;req.op=SFUVectorOp(t[16]);req.input=&input;req.coefficients=&coefficients;req.positions=&positions;req.rowWidth=t[8];req.activeWidth=t[8];req.coefficientStride=t[8];
    auto&a=asyncSoftmax[i];a.vr={};require(workers[i]->sfu->issueVectorOp(req,&a.vr),"async vector rejected");a.vectorPending=true;
   },t[39]);
  },t[39]);
 }
 void dispatchSoftmax(const Task&t){
  uint32_t i=t[1];auto&a=asyncSoftmax[i];require(!a.active,"Softmax lane busy");
  managers.begin(i,Mode(t[2]),managers.generation(),true);a={};a.active=true;a.task=t;a.submitted=cycle;a.generation=managers.generation();
  if(!real){a.start=cycle;asyncSfu(i,t);return;}
  ControlTransportMessage m;m.kind=ControlTransportMessageKind::HybridDispatch;m.workerCore=i;m.jobId=a.generation;
  m.tensorPayload.resize(sizeof(t));std::memcpy(m.tensorPayload.data(),&t,sizeof(t));require(managerMemory[i/4]->sendControlMessage(i,m),"softmax dispatch rejected");
 }
 void retireSoftmax(uint32_t i){
  auto&a=asyncSoftmax[i];auto&t=a.task;uint64_t id=t[39];require(a.active&&a.reply&&!taskFinished[id],"duplicate Softmax completion");
  managers.complete(i,a.generation);taskFinished[id]=true;++finishedTasks;--prefillRemaining;
  for(auto child:successors[id]){require(remainingDeps[child],"Softmax DAG underflow");if(!--remainingDeps[child]&&tasks[child][3]!=7)ready[tasks[child][1]].insert(child);}
  trace<<t[0]<<','<<i<<','<<i/4<<','<<t[2]<<','<<t[3]<<','<<t[23]<<','<<t[30]<<','<<a.submitted<<','<<a.start<<','<<a.end<<','<<cycle<<','<<taskTraffic[id].first<<','<<taskTraffic[id].second<<",0,0,0,0,0,0,0\n";trace.flush();a.active=false;lastProgress=cycle;
 }
 void dispatch(const Task&t){
  uint32_t i=t[1];auto&w=*workers.at(i);
  if(!real){launch(i,t);return;}
  managers.begin(i,Mode(t[2]),managers.generation(),concurrent);w.busy=true;w.done=false;w.replySent=false;w.submitted=cycle;
  ControlTransportMessage m;m.kind=ControlTransportMessageKind::HybridDispatch;m.workerCore=i;m.jobId=managers.generation();
  m.tensorPayload.resize(sizeof(t));std::memcpy(m.tensorPayload.data(),&t,sizeof(t));
  require(managerMemory[i/4]->sendControlMessage(i,m),"dispatch transport rejected");
 }
 void receive(){
  auto messages=std::move(inbox);inbox.clear();
  for(auto&entry:messages){auto receiver=entry.first;auto&m=entry.second;
   if(HybridWeightCohort::accepts(m.kind)){
    require(receiver<workers.size()&&workers[receiver]->weightShare,"missing weight service");workers[receiver]->weightShare->receive(m);
   }else if(m.kind==ControlTransportMessageKind::HybridDispatch){
    require(receiver<workers.size()&&m.workerCore==receiver&&m.jobId==managers.generation()&&m.tensorPayload.size()==sizeof(Task),"bad dispatch");
    Task t;std::memcpy(&t,m.tensorPayload.data(),sizeof(t));
    if(secondary(t)){auto& a=asyncSoftmax[receiver];a.start=cycle;asyncSfu(receiver,t);}else launch(receiver,t);
   }else if(m.kind==ControlTransportMessageKind::HybridComplete){
    require(receiver==workers.size()+m.workerCore/4&&m.jobId==managers.generation(),"bad completion");if(concurrent&&!m.tensorPayload.empty()){retireSoftmax(m.workerCore);}else retire(m.workerCore);
   }else if(m.kind==ControlTransportMessageKind::HybridMode){
    require(receiver<workers.size()&&memoryIdle(*workers[receiver]),"busy mode endpoint");
    m.kind=ControlTransportMessageKind::HybridModeAck;
    require(workers[receiver]->ltcm->sendControlMessage(workers.size()+receiver/4,m),"mode ACK rejected");
   }else if(m.kind==ControlTransportMessageKind::HybridModeAck){
    require(receiver==workers.size()+m.workerCore/4&&modePending,"unexpected mode ACK");
    require(modeAcked.insert(m.workerCore).second,"duplicate mode ACK");
    if(--modePending==0)event("mode_transition_end",1);
   }else throw std::runtime_error("unexpected hybrid control message");
  }
 }
 bool tick(Cycle_t c){cycle=c;if(real)receive();require(c<maxCycles,"hybrid execution timeout");
  for(uint32_t i=0;i<workers.size();++i){auto&w=*workers[i];if(real)w.network->tick();else w.fixture->tick(c);w.te->tick(c);w.gemm->tick(c);w.parallel->tick(c);if(w.weightShare){w.weightShare->tick();
    if(w.shareFinished&&w.weightShare->release(uint32_t(w.task[5]))){w.weightShare->trace(uint32_t(w.task[5]));w.shareFinished=false;finishTask(i);}}

   if(w.vectorPending&&w.vr.completed&&getCurrentSimCycle()>=w.vr.readyTick){w.vectorPending=false;auto t=w.task;
    if(t[3]==9 && !w.fusedNormPhase){fusedNorm(i,t,w.vr.values);continue;}
    writeResult(i,w.vr.values,t[6],t[7],t[8],t[14],t[15],2,[this,i]{finishTask(i);});}
   if(w.busy&&w.done&&(taskCompletion||memoryIdle(w))&&!w.gemm->active()&&!w.parallel->active()&&!w.te->isBusy()){
    if(!w.replySent){w.replySent=true;w.computeEnd=cycle;
     if(real){ControlTransportMessage m;m.kind=ControlTransportMessageKind::HybridComplete;m.workerCore=i;m.jobId=w.generation;
      require(w.ltcm->sendControlMessage(workers.size()+i/4,m),"completion transport rejected");}
     else retire(i);
    }
   }
  }
  if(concurrent)for(auto& entry:asyncSoftmax){auto i=entry.first;auto&a=entry.second;if(a.active&&a.vectorPending&&a.vr.completed&&getCurrentSimCycle()>=a.vr.readyTick){a.vectorPending=false;auto t=a.task;
   writeResult(i,a.vr.values,t[6],t[7],t[8],t[14],t[15],2,[this,i]{asyncSoftmax[i].done=true;},t[39]);
  }if(a.active&&a.done&&!a.reply){a.reply=true;a.end=cycle;
   if(real){ControlTransportMessage m;m.kind=ControlTransportMessageKind::HybridComplete;m.workerCore=i;m.jobId=a.generation;m.tensorPayload.resize(8);std::memcpy(m.tensorPayload.data(),&a.task.f[39],8);require(workers[i]->ltcm->sendControlMessage(workers.size()+i/4,m),"Softmax reply rejected");}else retireSoftmax(i);
  }}
  if(c-lastProgress>=1000000){
   for(uint32_t i=0;i<workers.size();++i){auto&w=*workers[i];
    if(w.fixture)std::fprintf(stderr,"[HYBRID_STALL_DIAGNOSTIC] core=%u cycle=%llu memory_pending=%zu next_memory_due=%llu te_busy=%u gemv_active=%u\n",i,(unsigned long long)c,w.fixture->queue.size(),(unsigned long long)(w.fixture->queue.empty()?0:w.fixture->queue.front().due),w.te->isBusy(),w.parallel->active());
   }
   throw std::runtime_error("hybrid stalled for one million cycles; inspect last completed wave in trace.csv");
  }
  if((optimized?finishedTasks==tasks.size():next==tasks.size())&&drained()){
   if(!real){std::ofstream f(output,std::ios::binary);f.write((char*)HBM::data.data(),HBM::data.size());require(f.good(),"output write failed");}
   if(kvCache)std::printf("[HYBRID_KV_REUSE] hits=%llu misses=%llu prefetches=%llu bytes_per_worker=131072\n",(unsigned long long)kvHits,(unsigned long long)kvMisses,(unsigned long long)kvPrefetches);
   event("request_end");trace.flush();if(optimized)std::printf("[HYBRID_RESIDENCY] read_bytes=%llu write_bytes=%llu capacity_bytes_per_worker=786432 storage=existing_ltcm only_single_worker_consumers=1\n",(unsigned long long)residentReadBytes,(unsigned long long)residentWriteBytes);
   uint64_t totalReads=0,totalWrites=0;for(auto&w:workers){totalReads+=reads(*w);totalWrites+=writes(*w);}
   std::printf("[HYBRID_PASS] workers=%u end_cycle=%llu hbm_read_bytes=%llu hbm_write_bytes=%llu transport=%s\n",managers.workers(),(unsigned long long)cycle,(unsigned long long)totalReads,(unsigned long long)totalWrites,real?"merlin_ramulator2":"interface_model");primaryComponentOKToEndSim();return true;
  }
  if(optimized){
   if(!started){started=true;event("request_begin");}
   if(prefillRemaining==0 && !decodeMode && drained() && !modePending){
    event("mode_transition_begin",1);managers.switchAll(Mode::Decode,true);decodeMode=true;
    for(uint64_t j=0;j<tasks.size();++j)if(tasks[j][3]==7){taskFinished[j]=true;++finishedTasks;}
    if(real){modePending=workers.size();modeAcked.clear();for(uint32_t i=0;i<workers.size();++i){ControlTransportMessage m;m.kind=ControlTransportMessageKind::HybridMode;m.workerCore=i;m.jobId=managers.generation();require(managerMemory[i/4]->sendControlMessage(i,m),"DAG mode rejected");}}
    else event("mode_transition_end",1);
   }
   if(!modePending)for(uint32_t i=0;i<workers.size();++i)if(!ready[i].empty()){
    auto selected=ready[i].end();
    for(auto it=ready[i].begin();it!=ready[i].end();++it){const auto&t=tasks[*it];
     // A cohort may not occupy workers needed by an unfinished peer's producers
     // (notably row-distributed SwiGLU). Leave it ready and run other work first.
     bool peersReady=true;auto peers=sharedPeers.find(*it);
     if(peers!=sharedPeers.end())for(auto peer:peers->second)peersReady&=remainingDeps[peer]==0;
     if(!peersReady)continue;
     bool sm=secondary(t);bool qk=teAttention(t);
     if(sm?(!asyncSoftmax[i].active&&(!workers[i]->busy||teAttention(workers[i]->task))):(!workers[i]->busy&&(qk||!asyncSoftmax[i].active))){selected=it;break;}}
    if(selected==ready[i].end())continue;
    uint64_t id=*selected;if(tasks[id][2]!=(decodeMode?1:0))continue;
    ready[i].erase(id);Task t=tasks[id];t.f[39]=id;if(secondary(t))dispatchSoftmax(t);else dispatch(t);
   }
   return false;
  }
  if(drained()&&!modePending&&next<tasks.size()){
   if(!started){started=true;event("request_begin");}
   if(tasks[next][3]==7){require(tasks[next][2]==1,"invalid mode switch opcode");event("mode_transition_begin",1);managers.switchAll(Mode::Decode,true);
    if(real){modePending=workers.size();modeAcked.clear();for(uint32_t i=0;i<workers.size();++i){ControlTransportMessage m;m.kind=ControlTransportMessageKind::HybridMode;m.workerCore=i;m.jobId=managers.generation();require(managerMemory[i/4]->sendControlMessage(i,m),"mode command rejected");}}
    else event("mode_transition_end",1);
    std::printf("[MODE_SWITCH] cycle=%llu all_workers=%u generation=%llu dma_drained=1\n",(unsigned long long)c,managers.workers(),(unsigned long long)managers.generation());++next;}
   if(!modePending&&next<tasks.size()){auto wave=tasks[next][0];do{auto t=tasks[next++];require(t[3]!=7,"switch must have its own wave");dispatch(t);}while(next<tasks.size()&&tasks[next][0]==wave);}
  }
  return false;
 }
private:
 bool ffnProducerPipeline=false,ffnPinInput=false;
 std::map<uint64_t,std::vector<uint64_t>>sharedPeers;std::set<uint64_t> sharedTasks;std::map<std::pair<uint32_t,uint32_t>,uint64_t>weightOwners;
 struct KVSlot {bool valid=false,loading=false;uint32_t users=0;std::array<uint64_t,6> key{};uint64_t age=0;std::vector<Memory::Read> waiters;};
 std::map<uint32_t,std::array<KVSlot,16>> kvSlots;
 uint64_t kvAge=0,kvHits=0,kvMisses=0,kvPrefetches=0;
 bool taskCompletion=false;bool qReuse=false;bool packedLocal=false;bool kvCache=false,kvPrefetch=false;bool deep=false;bool concurrent=false;bool optimized=false,decodeMode=false;uint64_t finishedTasks=0,prefillRemaining=0,residentReadBytes=0,residentWriteBytes=0;
 std::vector<std::vector<uint64_t>>successors;std::vector<uint64_t>remainingDeps;std::vector<bool>taskFinished;
 std::vector<std::set<uint64_t>>ready;std::multimap<uint64_t,ResidentTensor>residency;
 std::vector<std::vector<ResidentTensor>>residentLive;std::ofstream residentEvidence;
 uint64_t maxCycles=100000000;
 bool real=false,started=false;uint32_t modePending=0;std::set<uint32_t>modeAcked;
 std::vector<GlobalMemoryAPI*>managerMemory;
 std::vector<std::pair<uint32_t,ControlTransportMessage>>inbox;
 std::ofstream events;
 Managers managers;std::vector<std::unique_ptr<Worker>>workers;std::vector<Task>tasks;size_t next=0;uint64_t cycle=0,lastProgress=0;std::string output;std::ofstream trace;
};
