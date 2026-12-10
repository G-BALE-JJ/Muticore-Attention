#include <sst/elements/golem/hybrid/residentTensor.h>
#include <sst/elements/golem/hybrid/prefillInputCache.h>
#include <set>
#include <sst/elements/golem/ltcm/ltcm.h>
#include <sst/core/component.h>
#include <sst/elements/golem/tileunit/tileUnitAPI.h>
#include <sst/elements/golem/hybrid/control.h>
#include <sst/elements/golem/hybrid/prefillRoCC.h>
#include <sst/elements/golem/attention/reuseWindowGemm.h>
#include <sst/elements/golem/sfu/sfu.h>
#include <sst/elements/golem/alu/workerAlu.h>
#include <sst/elements/golem/hybrid/networkMemory.h>
#include <sst/elements/golem/hybrid/parallelNGemv.h>
#include <sst/elements/golem/hybrid/weightShare.h>
#include <array>
#include <chrono>
#include <deque>
#include <fstream>
#include <memory>
#include <iomanip>
#include <algorithm>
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
 SST_ELI_DOCUMENT_PORTS({"prefill_submit", "Guest request submission and first-token completion", {}})
 SST_ELI_DOCUMENT_SUBCOMPONENT_SLOTS({"ltcm","Worker LTCM and DMA endpoint","SST::Golem::GlobalMemoryAPI"},{"manager_global_memory","Manager NoC endpoints","SST::Golem::GlobalMemoryAPI"},{"ltcm_manager","Dynamic LTCM control","SST::Golem::LTCMManager"},{"tile_unit","Native TU bank","SST::Golem::TileUnitAPI"},{"tile_engine","Production TE","SST::Golem::TileEngineAPI"},{"ltcm_interface","Bounded LTCM transport interface","SST::Golem::GlobalMemoryAPI"},{"sfu","Production full FP16 SFU","SST::Golem::SFUAPI"})
 struct AsyncSoftmax {bool active=false,done=false,reply=false,vectorPending=false;SFUVectorResult vr;Task task;uint64_t submitted=0,start=0,end=0,generation=0;};
 struct ReuseCreditQueue {
  struct CompletedTask {uint64_t task; size_t next; uint64_t completedCycle;};
  struct Notification {uint64_t task; size_t generation; uint64_t completedCycle;};
  std::deque<CompletedTask> completedTasks;
  std::deque<Notification> notifications;
  size_t peak=0,peakCompletedTasks=0;
  uint64_t arrived=0,applied=0;
 };
 std::map<uint32_t,AsyncSoftmax> asyncSoftmax;
 std::map<uint64_t,std::pair<uint64_t,uint64_t>> taskTraffic;
 struct FfnGroup {
  uint64_t first,second;
  uint64_t firstBlocked=UINT64_MAX;
  bool jointGranted=false,jointRejected=false;
 };
 struct TaskStorage {
  uint64_t task=UINT64_MAX, grant=0, a=0, b=0, c=0, score=0, cohort=0;
 };
 static constexpr size_t peerPieceRows=16, peerPieceCols=512, peerRows=64, peerCols=8192;
 static constexpr size_t peerChunkBytes=peerPieceRows*128, peerChunks=peerPieceCols/64;
 static constexpr size_t peerInputBytes=peerRows*peerCols*2, peerTiles=peerCols/64;
 static constexpr size_t peerSegmentTiles=32, peerSegments=peerTiles/peerSegmentTiles;
 static constexpr unsigned peerTileRowsReady=(1u<<(peerRows/peerPieceRows))-1;
 struct PeerDestination {
  std::array<uint8_t,peerTiles> written{};
  std::array<uint64_t,peerTiles> tileWriteAck{}, lastTileRead{};
  std::array<uint64_t,peerSegments> handles{},closeCycles{};
  std::array<uint32_t,peerSegments> finalReads{};
  uint64_t firstLaunch=0, inputWait=0;
  uint64_t nextWindowGrant=0, lastWindowReclaimedFrames=0;
  uint64_t earlyWindowProducer=UINT64_MAX, earlyWindowReclaimedFrames=0;
  size_t currentWindow=0, lastWindowAttempt=0, lastBudgetDeferredWindow=0;
  size_t privateCTiles=0;
  bool windowed=false;
  bool dispatched=false;
 };
 struct PeerActivation {
  enum State { Pending, Local, HBM } state=Pending;
  unsigned readerCount=2;
  std::array<uint64_t,2> readers{};
  std::array<uint64_t,2> firstProducer{UINT64_MAX,UINT64_MAX};
  std::array<TaskStorage,2> workspace{};
  std::array<PeerDestination,2> destinations{};
  size_t pendingPrerequisites=0;
  uint64_t grant=0, transferBytes=0, firstRead=0, lastAck=0;
  unsigned retired=0;
 };
 struct PeerTransfer {
  Bytes data;
  Memory::Done complete;
  unsigned issued=0, received=0, acked=0;
 };
 std::vector<PeerActivation> peerActivations;
 std::vector<size_t> peerByProducer, peerByReader;
 std::vector<std::vector<size_t>> peerDownPrerequisiteGroups;
 bool streamPeerDown=false;
 bool windowPeerA=false,deferWindowC=false;
 bool retryDownWindow=false, downTrace=false;
 bool downBReadOrder=false, downPrivateC=false;
 struct GemmInputTiles {
  std::vector<uint32_t> pendingWriters;
  uint32_t barriers=0;
  bool dispatched=false;
 };
 struct GemmInputDependency {uint64_t reader;uint32_t tile;};
 static constexpr uint32_t gemmLaunchBarrier=UINT32_MAX;
 std::vector<GemmInputTiles> gemmInputTiles;
 std::vector<std::vector<GemmInputDependency>> gemmInputDependencies;
 std::vector<std::vector<std::pair<uint64_t,bool>>> prefillFirstTileProducers;
 std::map<std::array<uint64_t,6>,uint64_t> prefillTaskDurations;
 std::vector<uint32_t> normPublishedTiles;
 std::vector<bool> normTileWriter;
 uint64_t normTileTasks=0;
 bool streamPrefillTiles=false;
 bool trackPrefillInputTiles=false;
 std::vector<uint8_t> graphInputReuse;
 std::map<uint64_t,PeerTransfer> peerTransfers;
 struct ExchangeDestination {
  ResidentTensor view;
  uint32_t worker;
  size_t readers;
  uint64_t lastReader;
  std::vector<uint64_t> readerTasks;
  size_t dispatched=0, available=0;
  uint64_t offer=0, retry=0, grant=0, publish=0, firstDispatch=0, firstAvailable=0, closed=0;
  uint64_t decision=0, predictedDelay=0, fillLead=0;
  const char* denial="";
 };
 struct Exchange {
  enum State { Pending, Local, HBM, Deferred } state=Pending;
  ResidentTensor output;
  std::vector<ExchangeDestination> destinations;
  bool keepHbm=false;
  size_t written=0, sent=0;
  uint64_t grant=0, published=0, closed=0;
  const char* rejection="";
  uint64_t protectedTask=UINT64_MAX;
 };
 struct ExchangeTransfer {
  struct Span {uint32_t worker; uint64_t source, destination; size_t bytes;};
  std::vector<Span> spans;
  size_t next=0;
  bool receiving=false;
  Memory::Done complete;
 };
 static constexpr size_t exchangePageBudget=64, exchangeEntryBudget=16;
 std::vector<Exchange> exchanges;
 std::vector<size_t> exchangeByProducer;
 std::vector<std::vector<std::pair<size_t,size_t>>> exchangeByReader;
 std::map<uint64_t,ExchangeTransfer> exchangeTransfers;
 std::vector<size_t> exchangePages, exchangeEntries;
 bool delayedExchanges=false;
 std::vector<std::set<std::pair<size_t,size_t>>> deferredCandidates;
 std::vector<bool> deferredFilling,exchangeReaderDispatched;
 bool estimateExchangeWindow=false, requireExchangeReuse=false;
 std::vector<std::vector<uint64_t>> exchangePredecessors;
 std::vector<uint64_t> exchangeTaskSubmitted, exchangePrimaryTask;
 std::array<uint64_t,24> exchangeTaskCycles{};
 std::vector<std::array<uint64_t,4>> exchangeFillCycles;
 using KVKey=std::array<uint64_t,6>;
 struct KVSlot {NetworkMemory::Traffic traffic;uint64_t handle=0, submitted=0, traceFill=0;bool valid=false,loading=false,prefetched=false;uint32_t users=0;KVKey key{};uint64_t age=0;std::vector<Memory::Done> waiters;};
 struct LogitsLookahead {
  uint64_t handle=0;
  bool ready=false;
  NetworkMemory::Traffic traffic;
  ParallelNGemv::Loaded consumer;
 };
 struct PrefillWeightLookahead {
  uint64_t task=UINT64_MAX, handle=0, issued=0, ready=0, demanded=0;
  uint32_t tiles=0;
  bool discard=false;
  Memory::Read consumer;
 };
 struct Worker{TileUnitAPI*tu=nullptr;TileEngineAPI*te=nullptr;LTCMAPI*ltcm=nullptr;Memory*fixture=nullptr;std::unique_ptr<NetworkMemory>network;SFUAPI*sfu=nullptr;
  std::unique_ptr<HybridWeightCohort>weightShare;bool shareFinished=false,inputCacheValid=false,inputCacheTracking=false;uint64_t inputCacheGeneration=0;std::array<uint64_t,5>inputCacheKey{};
  PrefillInputCache inputTileCache;
  uint64_t inputCacheHandle=0;
  std::unique_ptr<WorkerAlu>alu;std::unique_ptr<ReuseWindowGemm>gemm;std::unique_ptr<ParallelNGemv>parallel;bool busy=false,done=false,vectorPending=false,replySent=false,fusedNormPhase=false;Task task;SFUVectorResult vr;
  LTCMManager* allocator=nullptr;
  LTCM* mappedMemory=nullptr;
  TaskStorage primaryStorage, secondaryStorage;
  uint64_t retainedA=0;
  LogitsLookahead logits;
  PrefillWeightLookahead prefillWeight;
  size_t prefillGemmCursor=0;
  uint64_t prefillKVTarget=UINT64_MAX;
  size_t prefillKVTile=0;
  std::array<uint64_t,2> prefillWeightFill{};
  uint64_t workspaceWaitTask=UINT64_MAX;
  uint64_t protectedConsumer=UINT64_MAX;
  size_t lastDeniedPages=SIZE_MAX,lastDeniedEntries=SIZE_MAX;
  LTCMManager::ReserveResult workspaceDenial=LTCMManager::ReserveResult::Busy;
  uint64_t start=0,submitted=0,computeEnd=0,r=0,w=0,generation=0;};
 Driver(ComponentId_t id,Params&p):Component(id),managers(p.find<uint32_t>("managers",1)){
  hbmNodeBytes=p.find<uint64_t>("hbm_node_bytes",128ull<<20);maxCycles=p.find<uint64_t>("max_cycles",100000000);
  real=p.find<int>("real_network",0)!=0;events.open(p.find<std::string>("events",p.find<std::string>("trace")+".events.csv"));events<<"event,step,cycle,worker\n";
  output=p.find<std::string>("output");const std::string tracePath=p.find<std::string>("trace");trace.open(tracePath);
  const char* profileEnv=std::getenv("GOLEM_LTCM_PROFILE");memoryProfileEnabled=profileEnv&&std::strcmp(profileEnv,"0")!=0;
  if(memoryProfileEnabled && p.find<int>("dynamic_ltcm",0)==0){memoryProfile.open(tracePath+".memory.csv");memoryProfile<<"event,cycle,worker,task,logical_address,physical_address,bytes,resident_bytes,resident_count,reclaimable_bytes,free_bytes\n";}
  trace<<"wave,worker,manager,mode,kind,job,step,start_cycle,worker_start_cycle,worker_end_cycle,end_cycle,hbm_read_bytes,hbm_write_bytes,reuse_windows,array_launches,decode_parallel_n,tu_group_max,weight_slot_high_water,tu_launch_mask,tu_completion_mask\n";
  std::ifstream f(p.find<std::string>("program"),std::ios::binary);uint64_t h[4];f.read((char*)h,sizeof(h));
  require(f.good()&&h[0]==0x4859425249443031ull&&h[1]==managers.workers(),"bad hybrid image/topology");
  require(h[2]<1000000&&h[3]<=4*hbmNodeBytes,"image exceeds first-version admission limits");
  HBM::data.resize(h[3]);f.read((char*)HBM::data.data(),h[3]);tasks.resize(h[2]);f.read((char*)tasks.data(),tasks.size()*sizeof(Task));require(f.good(),"short program image");
  taskCompletion=p.find<int>("attention_task_completion",0)!=0;
  qReuse=p.find<int>("attention_q_reuse",0)!=0;
  packedLocal=p.find<int>("attention_packed_local",0)!=0;
  kvCache=p.find<int>("attention_kv_cache",0)!=0;kvPrefetch=p.find<int>("attention_kv_prefetch",0)!=0;
  releasePrefillKV=p.find<int>("ltcm_prefill_kv_release",0)!=0;
  if(releasePrefillKV){
   require(p.find<int>("dynamic_ltcm",0)!=0 && kvCache &&
           std::none_of(tasks.begin(),tasks.end(),[](const Task& t){return t[2]!=0;}),
           "Prefill KV release requires dynamic LTCM and a pure Prefill request");
   planPrefillKVUses();
  }
  deep=p.find<int>("attention_deep",0)!=0;
  concurrent=p.find<int>("attention_concurrent",0)!=0;
  const char* pinEnv=std::getenv("GOLEM_FFN_PIN_INPUT_ACROSS_TASKS");ffnPinInput=pinEnv&&std::strcmp(pinEnv,"0")!=0;
  const char* pipelineEnv=std::getenv("GOLEM_FFN_PRODUCER_PIPELINE");ffnProducerPipeline=pipelineEnv&&std::strcmp(pipelineEnv,"0")!=0;
  optimized=p.find<int>("optimized_dataflow",0)!=0;
  if(optimized && p.find<int>("ltcm_timeline",0)){
   timeline.resize(tasks.size());
   taskTimeline.open(tracePath+".tasks.csv");
   admissionTimeline.open(tracePath+".admission.csv");
   require(taskTimeline.good() && admissionTimeline.good(),"cannot open LTCM timeline");
   taskTimeline<<"task,worker,mode,kind,operation,output_address,ready_cycle,last_dependency,"
       "grant_cycle,dispatch_cycle,worker_start_cycle,first_matrix_read_cycle,"
       "first_matrix_ack_cycle,worker_end_cycle,retire_cycle,lane_denials,cohort_denials,allocator_busy_denials\n";
   admissionTimeline<<"event,cycle,worker,task,path,result,page_headroom,directory_headroom,"
       "grant_cycle,requests,handles,occupied_frames,closing_entries,reclaimable_entries,"
       "pages_until_next_entry,activation_entries,weight_entries,accumulator_entries,score_entries,"
       "kv_entries,dma_entries,output_entries,cohort_entries,closing_handles,object_task,object_address,progress_requests,directory_limit\n";
  }
  dynamicLtcm=p.find<int>("dynamic_ltcm",0)!=0;
  parallelPrefillVRead=p.find<int>("ltcm_prefill_parallel_v_read",0)!=0;
  packedPrefillVSource=p.find<int>("ltcm_prefill_packed_v_source",0)!=0;
  coalescePrefillResidentIO=real && dynamicLtcm && p.find<int>("ltcm_prefill_coalesce_resident_io",1)!=0;
  if(p.find<int>("prefill_kv_trace",0)){
   kvEvents.open(tracePath+".kv_events.csv");
   kvFragments.open(tracePath+".kv_fragments.csv");
   kvLocalReads.open(tracePath+".kv_local_reads.csv");
   require(kvEvents.good() && kvFragments.good() && kvLocalReads.good(),"cannot open Prefill KV traces");
   kvEvents<<"cycle,worker,task,access,fill,event,address,bytes,operation,detail\n";
   kvFragments<<"worker,fill,fragment,landing,bytes,queued_cycle,selected_cycle,submitted_cycle,"
       "landed_observed_cycle,extracted_cycle\n";
   kvLocalReads<<"worker,fill,fragment,address,bytes,queued_cycle,ack_cycle\n";
  }
  const char* sampleOccupancy=std::getenv("GOLEM_LTCM_SAMPLE_OCCUPANCY");
  if(dynamicLtcm && sampleOccupancy && std::strcmp(sampleOccupancy,"0")!=0){
   occupancySamples.open(tracePath+".ltcm_samples.csv");
   require(occupancySamples.good(),"cannot open LTCM occupancy samples");
   occupancySamples<<"cycle,worker,published_resident_bytes,occupied_frames,closing_entries,"
       "reclaimable_entries,pages_until_next_entry,activation_entries,weight_entries,"
       "accumulator_entries,score_entries,kv_entries,dma_entries,output_entries,cohort_entries,closing_handles,"
       "activation_frames,weight_frames,accumulator_frames,score_frames,kv_frames,dma_frames,output_frames,cohort_frames\n";
   hbmWriteSamples.open(tracePath+".hbm_writes.csv");
   require(hbmWriteSamples.good(),"cannot open HBM write samples");
   hbmWriteSamples<<"cycle,worker,task,address,bytes\n";
  }
  directPrefillA=p.find<int>("ltcm_prefill_direct_a",0)!=0;
  precisePrefillA=p.find<int>("ltcm_prefill_precise_a",0)!=0;
  require(!precisePrefillA || directPrefillA,"precise A placement requires direct A staging");
  require(!directPrefillA || (dynamicLtcm && p.find<int>("ltcm_prefill_tile_stream",0) &&
          std::none_of(tasks.begin(),tasks.end(),[](const Task& t){return t[2]!=0;})),
          "direct A staging requires dynamic LTCM and pure Prefill tile streaming");
  const auto exchangeWindow=p.find<std::string>("ltcm_prefill_exchange_window","off");
  require(exchangeWindow=="off" || exchangeWindow=="estimated" || exchangeWindow=="reused",
          "invalid Prefill exchange window");
  estimateExchangeWindow=exchangeWindow!="off";
  requireExchangeReuse=exchangeWindow=="reused";
  require(!estimateExchangeWindow || (dynamicLtcm && p.find<int>("ltcm_prefill_delayed_exchanges",0)),
          "exchange window requires dynamic delayed exchanges");
  earlyPrefillRelease=p.find<int>("ltcm_prefill_early_release",0)!=0;
  if(earlyPrefillRelease){
   require(dynamicLtcm && std::none_of(tasks.begin(),tasks.end(),[](const Task& t){return t[2]!=0;}),
           "early release requires dynamic LTCM and pure Prefill");
   earlyScoreClosed.assign(tasks.size(),SIZE_MAX);
  }
  const bool reuseDmaLandings=p.find<int>("ltcm_dma_landing_reuse",0)!=0;
  require(!dynamicLtcm || (real && optimized), "dynamic LTCM requires real optimized Hybrid");
  require(!reuseDmaLandings || dynamicLtcm,"DMA landing reuse requires dynamic LTCM");
  if(dynamicLtcm){
   require(std::none_of(tasks.begin(),tasks.end(),[](const Task& t){return t[33]!=0;}),
           "dynamic LTCM has no K-stream carry contract");
   dynamicReportPath=tracePath+".ltcm.csv";
   if(memoryProfileEnabled){
    memoryProfile.close();
    dynamicOwnershipTrace=true;
   }
   memoryProfileEnabled=false;
   dynamicVerifyFrames=p.find<int>("ltcm_verify_frames",0)!=0;
   dynamicWorkerRelease=p.find<int>("ltcm_worker_release",0)!=0;
   dynamicDeadlinePrefetch=p.find<int>("ltcm_deadline_prefetch",0)!=0;
   dynamicBalance=p.find<int>("ltcm_balance_vectors",0)!=0;
   const auto policy=p.find<std::string>("ltcm_admission","existing");
   require(policy=="existing" || policy=="demand" || policy=="attention" || policy=="all",
           "invalid unified LTCM admission mode");
   demandAdmission=policy!="existing";
   chainAdmission=policy=="attention" || policy=="all";
   demandFfn=policy=="all";
   creditRetainedWorkspace=p.find<int>("ltcm_credit_retained_workspace",0)!=0;
   consumerAdmission=p.find<int>("ltcm_consumer_admission",0)!=0;
   splitCProtection=p.find<int>("ltcm_split_c_protection",0)!=0;
   directPackedWeights=p.find<int>("ltcm_direct_packed_weights",0)!=0;
   attentionTileLookahead=p.find<int>("ltcm_attention_tile_lookahead",0)!=0;
   logitsPrefetch=p.find<int>("ltcm_logits_prefetch",0)!=0;
   globalPrefillLookahead=p.find<int>("ltcm_prefill_global_lookahead",0)!=0;
   timedPrefillWeight=p.find<int>("ltcm_prefill_timed_weight",0)!=0;
   timedPrefillKV=p.find<int>("ltcm_prefill_timed_kv",0)!=0;
   coordinatePrefillLookahead=p.find<int>("ltcm_prefill_coordinate_lookahead",0)!=0;
   prefillTileScheduling=p.find<int>("ltcm_prefill_tile_scheduling",0)!=0;
   require(!coordinatePrefillLookahead || (timedPrefillKV && estimateExchangeWindow &&
           std::none_of(tasks.begin(),tasks.end(),[](const Task& task){return task[2]!=0;})),
           "coordinated lookahead requires timed Prefill weights, KV and exchanges");
   overlapDownReads=p.find<int>("ltcm_overlap_down_reads",0)!=0;
   prefillResidency=p.find<int>("ltcm_prefill_residency",0)!=0;
   prefillHandoff=p.find<int>("ltcm_prefill_handoff",0)!=0;
   adaptiveHandoff=p.find<int>("ltcm_adaptive_handoff",0)!=0;
   windowResidency=p.find<int>("ltcm_window_residency",0)!=0;
  }
  if(optimized){
   auto dir=p.find<std::string>("dataflow_dir");std::ifstream sf(dir+"/schedule.bin",std::ios::binary);
   uint64_t n=0;sf.read((char*)&n,8);require(n==tasks.size(),"bad DAG task count");
   successors.resize(n);remainingDeps.resize(n);taskFinished.assign(n,false);ready.resize(managers.workers());
   if(estimateExchangeWindow || timedPrefillWeight || timedPrefillKV){
    exchangePredecessors.resize(n);
    exchangeTaskSubmitted.resize(n);
    exchangePrimaryTask.resize(managers.workers());
    exchangeFillCycles.resize(managers.workers());
   }
   for(uint64_t i=0;i<n;++i){
    sf.read((char*)&remainingDeps[i],8);
    for(uint64_t j=0;j<remainingDeps[i];++j){
     uint64_t d;
     sf.read((char*)&d,8);
     require(d<i,"DAG not topological");
     successors[d].push_back(i);
     if(!exchangePredecessors.empty())exchangePredecessors[i].push_back(d);
    }
   }
   require(sf.good(),"short DAG metadata");
   for(uint64_t i=0;i<n;++i){if(tasks[i][2]==0)++prefillRemaining;if(tasks[i][3]!=7 && !remainingDeps[i])ready[tasks[i][1]].insert(i);}
   std::ifstream rf(dir+"/residency.bin",std::ios::binary);rf.read((char*)&n,8);
   const char* reuseEnv=std::getenv("GOLEM_LTCM_ONLINE_REUSE");
   onlineReuse=reuseEnv && std::strcmp(reuseEnv,"1")==0;
   require(!dynamicLtcm || !onlineReuse, "conflicting LTCM policies");
   std::ifstream objectFile;
   if(dynamicLtcm){
    consumerAttention=chainAdmission || p.find<std::string>("ltcm_attention_admission","off")=="consumer";
    objectFile.open(dir+"/ltcm_objects.bin",std::ios::binary);
    require(readReuseWord(objectFile)==1 && readReuseWord(objectFile)==n, "invalid LTCM object table");
    dynamicConsumers.resize(tasks.size());
    dynamicByProducer.resize(tasks.size());
   }
   std::ifstream reuseFile;
   if(onlineReuse){
    reuseReleaseDelay=reuseSetting("GOLEM_LTCM_RELEASE_DELAY_CYCLES",0,999999);
    reuseCreditWidth=reuseSetting("GOLEM_LTCM_CREDIT_WIDTH",0,65536);
   reuseHardwareAssist=reuseSetting("GOLEM_LTCM_HW_ASSIST",0,1)!=0;
   reuseCreditLatency=reuseSetting("GOLEM_LTCM_HW_CREDIT_LATENCY_CYCLES",1,999999);
    initReuseSoftware(tracePath);
    if(reuseCreditWidth){
     reuseCreditDepth=reuseSetting("GOLEM_LTCM_CREDIT_DEPTH",64,65536);
     require(reuseCreditDepth>0,"LTCM credit queue requires positive depth");
     reuseCreditQueues.resize(managers.workers());
     reuseCreditNextService.resize(managers.workers(),0);
     reuseCreditWaiting.resize(tasks.size(),false);
     if(memoryProfileEnabled){
      reuseCreditTrace.open(tracePath+".credits.csv");
      require(reuseCreditTrace.good(),"cannot open LTCM credit trace");
      reuseCreditTrace<<"worker,task,generation,completed_cycle,applied_cycle\n";
     }
    }
    reuseFile.open(dir+"/resident_reuse.bin",std::ios::binary);
    require(readReuseWord(reuseFile)==n,"resident reuse metadata count mismatch");
    reuseOutputs.resize(tasks.size());
    reuseCredits.resize(tasks.size());
    reuseWaiting.resize(tasks.size(),false);
    reuseActive.resize(managers.workers());
    reuseSpans.reserve(n);
   }
   for(uint64_t i=0;i<n;++i){
    std::array<uint64_t,9>x;rf.read((char*)x.data(),72);
    require(rf.good(),"short residency record");
    ResidentTensor t{x[0],x[1],x[2],x[3],x[4],x[5],x[6],x[7],x[8]};
    auto object=residency.emplace(t.task,t);
    if(dynamicLtcm){
     const auto readers=readReuseWord(objectFile);
     require(t.task<tasks.size() && readers && readers<tasks.size(), "invalid LTCM reader count");
     dynamicByProducer[t.task].push_back(dynamicOutputs.size());
     uint64_t prior=t.task;
     if(consumerAttention || prefillResidency)attentionOutputReaders.emplace_back();
     for(uint64_t r=0;r<readers;++r){
      const auto reader=readReuseWord(objectFile);
      require(reader>prior && reader<tasks.size() && tasks[reader][1]==tasks[t.task][1], "invalid LTCM reader");
      dynamicConsumers[reader].push_back(dynamicOutputs.size());
      if(consumerAttention || prefillResidency)attentionOutputReaders.back().push_back(reader);
      prior=reader;
     }
     dynamicOutputs.push_back({object,readers,false});
    }
    if(onlineReuse) loadReuseSpan(reuseFile,t);
   }
   require(rf.good(),"short residency plan");residentLive.resize(managers.workers());
   const auto admission=p.find<std::string>("ltcm_ffn_admission","off");
   require(admission=="off" || (dynamicLtcm && (admission=="headroom" || admission=="joint")),
       "invalid FFN LTCM admission mode");
   if(admission!="off"){
    jointFfnAdmission=admission=="joint";
    loadFfnGroups(dir+"/ltcm_ffn_groups.bin");
   }
   const auto attentionAdmission=p.find<std::string>("ltcm_attention_admission","off");
   require(attentionAdmission=="off" || (dynamicLtcm &&
       (attentionAdmission=="headroom" || attentionAdmission=="retry" ||
        attentionAdmission=="dma-credit" || attentionAdmission=="consumer")),
       "invalid Attention LTCM admission mode");
   if(dynamicLtcm){
    attentionHeadroom=attentionAdmission=="headroom" || attentionAdmission=="retry";
    attentionRetry=attentionAdmission=="retry";
    attentionDmaCredit=attentionAdmission=="dma-credit";
    attentionDirectoryHeadroom=p.find<unsigned>("ltcm_attention_directory_headroom",16);
    attentionRetryCycles=p.find<uint64_t>("ltcm_attention_retry_cycles",64);
    require(attentionDirectoryHeadroom<LTCMManager::slots,"invalid Attention directory headroom");
    loadAttentionContinuations(dir+"/ltcm_attention_continuations.bin");
    if(p.find<int>("ltcm_projection_groups",0))
     loadProjectionGroups(dir+"/ltcm_projection_groups.bin");
    if(prefillResidency)
     loadResidentGroups(dir+"/ltcm_resident_groups.bin");
    else if(p.find<int>("ltcm_swiglu_groups",0))
     loadResidentGroups(dir+"/ltcm_swiglu_groups.bin");
    if(windowResidency || p.find<int>("ltcm_required_residency",0))
     loadRequiredResidency(dir+"/ltcm_required_residency.bin",managers.workers());
    if(p.find<int>("ltcm_peer_activations",0))
     loadPeerActivations(dir+"/ltcm_peer_activations.bin");
    streamPeerDown=p.find<int>("ltcm_peer_down_stream",0)!=0;
    retryDownWindow=p.find<int>("ltcm_prefill_retry_down_window",0)!=0;
    downTrace=p.find<int>("ltcm_down_trace",0)!=0;
    downBReadOrder=p.find<int>("ltcm_down_b_read_order",0)!=0;
    downPrivateC=p.find<int>("ltcm_down_private_c",0)!=0;
    windowPeerA=p.find<int>("ltcm_prefill_a_window",0)!=0;
    deferWindowC=p.find<int>("ltcm_prefill_defer_window_c",0)!=0;
    require(!deferWindowC || windowPeerA,"deferred C requires Prefill A windows");
    require(!splitCProtection || (consumerAdmission && deferWindowC && downPrivateC),
            "Split C protection requires deferred C protection and TE private C");
    require(!windowPeerA || (streamPeerDown && reuseSetting("GOLEM_REUSE_WINDOW_K_TILES",32,32)==peerSegmentTiles &&
            std::none_of(tasks.begin(),tasks.end(),[](const Task& task){return task[2]!=0;})),
            "Prefill A windows require pure Prefill streaming with 32 K tiles");
    require(!(retryDownWindow || downTrace || downBReadOrder || downPrivateC) || streamPeerDown,
            "Peer Down policies require streaming");
    if(streamPeerDown){
     require(!peerByReader.empty() && concurrent && deep && ffnProducerPipeline,
             "Peer Down streaming requires peer activations and separate GEMM and SwiGLU lanes");
     loadPeerDownPrerequisites();
    }
    streamPrefillTiles=p.find<int>("ltcm_prefill_tile_stream",0)!=0;
    trackPrefillInputTiles=p.find<int>("ltcm_prefill_track_a_tiles",0)!=0;
    require(!trackPrefillInputTiles || streamPrefillTiles,"Prefill A tile tracking requires tiled input delivery");
    if(streamPrefillTiles){
     require(concurrent && deep && ffnProducerPipeline,
             "Prefill tile streaming requires concurrent TU and SFU lanes");
     loadGemmInputTiles(dir+"/ltcm_gemm_input_tiles.bin");
    }
    if(p.find<int>("ltcm_prefill_graph_a_reuse",0)){
     require(trackPrefillInputTiles && reuseSetting("GOLEM_REUSE_WINDOW_K_TILES",32,32)==PrefillInputCache::tiles,
             "DAG A reuse requires the tracked 32-tile window");
     planInputReuse();
    }
    protectPrefill=p.find<int>("ltcm_prefill_protect",0)!=0;
    delayedExchanges=p.find<int>("ltcm_prefill_delayed_exchanges",0)!=0;
    if(p.find<int>("ltcm_prefill_exchanges",0))
     loadExchanges(dir+"/ltcm_prefill_exchanges.bin");
    require(!protectPrefill || (!exchangeByReader.empty() && !peerByReader.empty()),
            "Prefill handoff protection requires exchange and peer metadata");
    require(!delayedExchanges || (protectPrefill &&
            std::none_of(tasks.begin(),tasks.end(),[](const auto& task){return task[2]!=0;})),
            "delayed exchanges require protected pure Prefill");
    require(!(globalPrefillLookahead || timedPrefillWeight || timedPrefillKV) || protectPrefill,
            "global Prefill lookahead requires handoff protection");
    if(protectPrefill)loadPrefillProtection();
    if(chainAdmission)loadAttentionPartners();
   }
   residentEvidence.open(dir+"/resident_observed.bin",std::ios::binary);
  }
  for(uint32_t i=0;i<managers.workers();++i){auto w=std::make_unique<Worker>();
   w->tu=getSubComponentSlotInfo("tile_unit",true)->create<TileUnitAPI>(i,ComponentInfo::SHARE_NONE,getTimeConverter("1ns"),new Event::Handler2<Driver,&Driver::tileUnitDone,uint32_t>(this,i));
   w->te=getSubComponentSlotInfo("tile_engine",true)->create<TileEngineAPI>(i,ComponentInfo::SHARE_NONE);
   w->ltcm=getSubComponentSlotInfo(real?"ltcm":"ltcm_interface",true)->create<GlobalMemoryAPI>(i,ComponentInfo::SHARE_NONE);
   if(real){
    if(dynamicLtcm){
     w->allocator=getSubComponentSlotInfo("ltcm_manager",true)->create<LTCMManager>(i,ComponentInfo::SHARE_NONE);
     w->mappedMemory=dynamic_cast<LTCM*>(w->ltcm);
     require(w->allocator && w->mappedMemory,"missing dynamic LTCM component");
     w->mappedMemory->bindManager(w->allocator);
     if(dynamicOwnershipTrace)w->allocator->enableTrace(tracePath+".ltcm.w"+std::to_string(i)+".csv");
    }
    w->network=std::make_unique<NetworkMemory>(w->ltcm,w->allocator,demandAdmission || logitsPrefetch,
                                             !timeline.empty(),reuseDmaLandings);
    if(kvFragments.is_open())w->network->enableKvTrace(kvFragments,kvLocalReads,i);
   }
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
     if(directPackedWeights){
      stagePackedWeight(i,owner,source,destination,std::move(done));
      return;
     }
     readMatrix(i,source,1,4096,8192,2,2,[this,i,destination,done](const Bytes&b){
      localWrite(i,offsetAddress(i,destination),b,[done]{done(true);});
     },owner);
    });
  }
  if(consumerAttention || demandAdmission || windowResidency || protectPrefill){
   attentionGemmFrontier.resize(workers.size());
   for(size_t id=0;id<tasks.size();++id)
    if(tasks[id][2]==0 && tasks[id][3]==1)attentionGemmFrontier[tasks[id][1]].push_back(id);
  }
  if(real)for(uint32_t g=0;g<workers.size()/4;++g){
   auto* gm=getSubComponentSlotInfo("manager_global_memory",true)->create<GlobalMemoryAPI>(g,ComponentInfo::SHARE_NONE);
   require(gm,"manager endpoint missing");gm->setControlMessageHandler([this,g](const ControlTransportMessage&m){inbox.push_back({uint32_t(workers.size()+g),m});});managerMemory.push_back(gm);
  }
  if (isPortConnected("prefill_submit"))
   prefillSubmit = configureLink("prefill_submit", "1ns",
       new Event::Handler2<Driver, &Driver::acceptPrefill>(this));
  registerClock("1GHz",new Clock::Handler2<Driver,&Driver::tick>(this));registerAsPrimaryComponent();primaryComponentDoNotEndSim();
 }
 void acceptPrefill(Event* request) {
  delete request;
  require(!prefillSubmitted, "duplicate guest Prefill submission");
  prefillSubmitted = true;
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
 uint64_t residentBytes(uint32_t worker)const{uint64_t bytes=0;if(worker<residentLive.size())for(const auto&r:residentLive[worker])bytes+=r.size();return bytes;}
 void memoryEvent(const char*name,uint32_t worker,uint64_t task=UINT64_MAX,uint64_t logical=0,uint64_t physical=0,uint64_t bytes=0){
  if(!memoryProfileEnabled)return;
  const uint64_t live=residentBytes(worker);const uint64_t count=worker<residentLive.size()?residentLive[worker].size():0;
  const uint64_t capacity=2ull*1024ull*1024ull;const uint64_t freeBytes=live<=capacity?capacity-live:0;
  // The current runtime has no block allocator yet; reclaimable_bytes stays
  // zero until real per-reader lifetime tracking is added.
  memoryProfile<<name<<','<<cycle<<','<<worker<<','<<task<<','<<logical<<','<<physical<<','<<bytes<<','<<live<<','<<count<<",0,"<<freeBytes<<'\n';
  memoryProfile.flush();
 }
 static uint64_t readReuseWord(std::ifstream& in){
  uint64_t value=0;
  require(bool(in.read(reinterpret_cast<char*>(&value),sizeof(value))),"short resident reuse metadata");
  return value;
 }
 static uint64_t reuseSetting(const char* name,uint64_t fallback,uint64_t maximum){
  const char* env=std::getenv(name);
  if(!env) return fallback;
  const std::string value(env);
  require(!value.empty() && value.find_first_not_of("0123456789")==std::string::npos,
          "LTCM reuse settings must be nonnegative integers");
  const auto result=std::stoull(value);
  require(result<=maximum,"LTCM reuse setting exceeds supported range");
  return result;
 }
 void initReuseSoftware(const std::string& tracePath){
  reuseMeasureSoftware=reuseSetting("GOLEM_LTCM_MEASURE_SOFTWARE",0,1)!=0;
  const char* costs=std::getenv("GOLEM_LTCM_SOFTWARE_COST_FILE");
  const char* rangeCosts=std::getenv("GOLEM_LTCM_SOFTWARE_RANGE_COST_FILE");
  require(!(costs&&rangeCosts),"LTCM software cost modes are mutually exclusive");
  require(!(reuseMeasureSoftware || costs || rangeCosts) || (!reuseCreditWidth && !reuseReleaseDelay &&
          !(reuseMeasureSoftware && (memoryProfileEnabled || costs))),
          "LTCM software measurement and timing modes require immediate reuse and separate profiling");
  if(reuseMeasureSoftware){
   reuseSoftwareSamples.reserve(tasks.size());
   reuseSoftwareTimerPath=tracePath+".software_timer.csv";
   reuseSoftwareTrace.open(tracePath+".software_host.csv");
   require(reuseSoftwareTrace.good(),"cannot open LTCM software measurement");
   reuseSoftwareTrace<<"updates,elapsed_host_ns\n";
  }
  if(costs||rangeCosts){
   const char* source=costs?costs:rangeCosts;
   reuseSoftwareRangeMode=rangeCosts!=nullptr;
   std::ifstream input(source);
   require(input.good(),"cannot open LTCM software cost file");
   uint64_t updates,cycles;
   while(input>>updates){
    require(bool(input>>cycles) && updates>0 && updates<=1000000 &&
            cycles>0 && cycles<1000000 &&
            reuseSoftwareCosts.emplace(updates,cycles).second,"invalid LTCM software batch cost");
   }
   require(input.eof() && !reuseSoftwareCosts.empty(),"invalid LTCM software cost file");
   reuseSoftwareManagers.resize(managers.workers()/4);
   if(memoryProfileEnabled){
    reuseSoftwareTrace.open(tracePath+".software_batches.csv");
    require(reuseSoftwareTrace.good(),"cannot open LTCM software batch trace");
    reuseSoftwareTrace<<"manager,worker,task,updates,ranges,arrival_cycle,start_cycle,finish_cycle\n";
   }
  }
 }
 size_t reuseRangeCount(const std::vector<size_t>& credits)const{
  std::vector<size_t> ordered=credits;
  std::sort(ordered.begin(),ordered.end(),[this](size_t a,size_t b){
   return reuseSpans[a].tensor.local<reuseSpans[b].tensor.local;
  });
  uint64_t end=0;size_t ranges=0;
  for(auto generation:ordered){
   const auto& tensor=reuseSpans[generation].tensor;
   const auto begin=tensor.local;
   const auto finish=begin+reuseSpans[generation].span;
   if(!ranges || begin!=end)++ranges;
   end=std::max(end,finish);
  }
  return ranges;
 }
 void loadReuseSpan(std::ifstream& in,const ResidentTensor& tensor){
  const auto generation=reuseSpans.size();
  require(tensor.task<tasks.size(),"invalid resident producer");
  const auto span=readReuseWord(in);
  const auto readers=readReuseWord(in);
  const auto prior=readReuseWord(in);
  require(span>=tensor.size() && span<=(2u<<20) && tensor.local<=(2u<<20)-span &&
          readers>0 && readers<tasks.size() && prior<=generation,"invalid resident reuse span");
  reuseSpans.push_back({tensor,span,readers+1,readers+1,{},false});
  auto& entry=reuseSpans.back();
  reuseOutputs[tensor.task].push_back(generation);
  reuseCredits[tensor.task].push_back(generation);
  uint64_t previous=tensor.task;
  for(uint64_t j=0;j<readers;++j){
   const auto reader=readReuseWord(in);
   require(reader>previous && reader<tasks.size() && tasks[reader][1]==tasks[tensor.task][1],
           "invalid private resident reader");
   reuseCredits[reader].push_back(generation);
   previous=reader;
  }
  for(uint64_t j=0;j<prior;++j){
   const auto predecessor=readReuseWord(in);
   require(predecessor<generation && reuseSpans[predecessor].tensor.task<tensor.task,
           "invalid prior resident generation");
   entry.prior.push_back(predecessor);
  }
 }
 bool reuseReady(uint64_t task)const{
  for(auto output:reuseOutputs[task])
   for(auto prior:reuseSpans[output].prior)
    if(reuseSpans[prior].credits || reuseSpans[prior].reserved) return false;
  return true;
 }
 bool reuseReadyWithoutCreditQueue(uint64_t task)const{
  for(auto output:reuseOutputs[task]){
   for(auto prior:reuseSpans[output].prior){
    const auto& entry=reuseSpans[prior];
    if(entry.outstandingCompletions || (!entry.credits && entry.reserved)) return false;
   }
  }
  return true;
 }
 void reserveReuse(uint32_t worker,uint64_t task){
  auto& active=reuseActive.at(worker);
  for(auto generation:reuseOutputs[task]){
   auto& entry=reuseSpans[generation];
   const auto& tensor=entry.tensor;
   auto following=active.lower_bound(tensor.local);
   require(!entry.reserved && reuseReady(task) &&
           (following==active.end() || tensor.local+entry.span<=following->first) &&
           (following==active.begin() ||
            std::prev(following)->first+reuseSpans[std::prev(following)->second].span<=tensor.local),
           "overlapping resident reservation");
   active.emplace(tensor.local,generation);
   entry.reserved=true;
   ++reuseReservations;
   if(!entry.prior.empty()) ++reuseReservationsWithPrior;
   memoryEvent("reuse_reserve",worker,task,tensor.address,tensor.local,entry.span);
  }
 }
 void releaseReuse(uint32_t worker,size_t generation){
  auto& entry=reuseSpans[generation];
  require(entry.reserved && !entry.credits,"invalid resident release");
  const auto& tensor=entry.tensor;
  auto& live=residentLive[worker];
  const auto it=std::find_if(live.begin(),live.end(),[&](const ResidentTensor& current){
   return current.task==tensor.task && current.address==tensor.address;
  });
  require(it!=live.end() && reuseActive.at(worker).erase(tensor.local)==1,
          "completed resident was not published and reserved");
  memoryEvent("resident_release",worker,tensor.task,tensor.address,tensor.local,tensor.size());
  live.erase(it);
  entry.reserved=false;
  ++reuseReleases;
 }
 void applyReuseCredit(uint32_t worker,size_t generation){
  auto& entry=reuseSpans[generation];
  require(entry.reserved && entry.credits,"resident completion credit without owner");
  if(--entry.credits) return;
  if(reuseReleaseDelay) pendingReuseReleases.emplace_back(cycle+reuseReleaseDelay,generation);
  else releaseReuse(worker,generation);
 }
 void fillReuseCreditQueue(ReuseCreditQueue& queue){
  while(!queue.completedTasks.empty() && queue.notifications.size()<reuseCreditDepth){
   auto& batch=queue.completedTasks.front();
   const auto& credits=reuseCredits[batch.task];
   queue.notifications.push_back({batch.task,credits.at(batch.next++),batch.completedCycle});
   if(batch.next==credits.size()) queue.completedTasks.pop_front();
  }
  queue.peak=std::max(queue.peak,queue.notifications.size());
 }
 void applyReuseBatch(uint32_t worker,const std::vector<size_t>& credits){
  for(auto generation:credits) applyReuseCredit(worker,generation);
 }
 void completeReuse(uint32_t worker,uint64_t task){
  const auto& credits=reuseCredits[task];
  if(tasks[task][2]==0 && !credits.empty()){
   if(!reuseSoftwareManagers.empty()){
    auto& manager=reuseSoftwareManagers.at(worker/4);
    const auto key=reuseSoftwareRangeMode?reuseRangeCount(credits):credits.size();
    const auto cost=reuseSoftwareCosts.find(key);
    require(cost!=reuseSoftwareCosts.end(),"missing LTCM software cost for batch size");
    const auto start=std::max(cycle,manager.available);
    manager.available=start+cost->second;
    manager.pending.push_back({worker,task,manager.available});
    ++reuseSoftwarePending;
    if(reuseSoftwareTrace.is_open())
     reuseSoftwareTrace<<worker/4<<','<<worker<<','<<task<<','<<credits.size()<<','<<key<<','<<cycle<<','
                       <<start<<','<<manager.available<<'\n';
    return;
   }
   if(reuseMeasureSoftware){
    const auto begin=std::chrono::steady_clock::now();
    applyReuseBatch(worker,credits);
    const auto elapsed=std::chrono::steady_clock::now()-begin;
    reuseSoftwareSamples.emplace_back(credits.size(),
        std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
    return;
   }
  }
  if(!reuseCreditWidth){
   applyReuseBatch(worker,credits);
   return;
  }
  if(credits.empty()) return;
  for(auto generation:credits){
   auto& entry=reuseSpans[generation];
   require(entry.reserved && entry.outstandingCompletions,"invalid resident completion");
   --entry.outstandingCompletions;
  }
  auto& queue=reuseCreditQueues[worker];
  // The main and SFU lanes can each have one task in flight. Admission stops
  // while either lane has a completed task with notifications still to enqueue.
  require(queue.completedTasks.size()<2,"resident completion staging overflow");
  queue.completedTasks.push_back({task,0,cycle});
  queue.arrived+=credits.size();
  reuseCreditsPending+=credits.size();
  fillReuseCreditQueue(queue);
  queue.peakCompletedTasks=std::max(queue.peakCompletedTasks,queue.completedTasks.size());
 }
 void serviceReuseSoftware(){
  for(auto& manager:reuseSoftwareManagers){
   while(!manager.pending.empty() && manager.pending.front().due<=cycle){
    const auto batch=manager.pending.front();
    manager.pending.pop_front();
    --reuseSoftwarePending;
    applyReuseBatch(batch.worker,reuseCredits[batch.task]);
    lastProgress=cycle;
   }
  }
 }
 void serviceReuseCredits(){
  for(uint32_t worker=0;worker<reuseCreditQueues.size();++worker){
   auto& queue=reuseCreditQueues[worker];
   if(reuseHardwareAssist && cycle<reuseCreditNextService[worker]) continue;
   uint64_t serviced=0;
   for(uint64_t n=0;n<reuseCreditWidth && !queue.notifications.empty();++n){
    const auto credit=queue.notifications.front();
    queue.notifications.pop_front();
    ++queue.applied;
    --reuseCreditsPending;
    if(memoryProfileEnabled)
     reuseCreditTrace<<worker<<','<<credit.task<<','<<credit.generation<<','<<credit.completedCycle<<','<<cycle<<'\n';
    applyReuseCredit(worker,credit.generation);
    fillReuseCreditQueue(queue);
    lastProgress=cycle;
    ++serviced;
   }
   if(reuseHardwareAssist && serviced) reuseCreditNextService[worker]=cycle+reuseCreditLatency;
  }
 }
 struct ReadFragment {
  uint64_t address,offset,bytes;
  bool local;
 };

 void readResidentMatrix(uint32_t worker,ResidentTensor view,uint64_t a,uint64_t rs,uint64_t cs,
                         MatrixTransferOrder order,Memory::Read cb,uint64_t traceFill,
                         size_t pageBytes) {
  auto data=std::make_shared<Bytes>(order.rows*order.cols*order.elem);
  auto next=std::make_shared<size_t>(0);
  auto pump=std::make_shared<Memory::Done>();
  const auto limit=workers[worker]->ltcm->localMaxRequestBytes();
  *pump=[=]{
   const auto first=*next;
   const auto source=view.local+view.offset(a+order.row(first)*rs+order.column(first)*cs);
   const auto maxBytes=pageBytes?std::min(limit,pageBytes-source%pageBytes):limit;
   const auto count=view.contiguousElements(order,a,rs,cs,first,maxBytes);
   localRead(worker,source,count*order.elem,[=](const Bytes& part){
    order.unpack(part.data(),first*order.elem,part.size(),data->data());
    *next+=count;
    if(*next<order.rows*order.cols)(*pump)();
    else{*pump={};lastProgress=cycle;residentReadBytes+=data->size();cb(*data);}
   },traceFill);
  };
  (*pump)();
 }

 void readFragments(uint32_t worker,uint64_t owner,size_t bytes,
                    std::shared_ptr<std::vector<ReadFragment>> pieces,Memory::Read cb,
                    NetworkMemory::Traffic traffic,uint64_t kvTrace=0,MatrixTransferOrder order={},
                    size_t window=8) {
  struct Gather {
   Bytes data;
   size_t next=0,inFlight=0,localInFlight=0;
  };
  auto gather=std::make_shared<Gather>();
  gather->data.resize(bytes);
  const auto vSourceFill=kvTrace && tasks[owner][16]==2?kvTrace:0;
  auto pump=std::make_shared<Memory::Done>();
  *pump=[=]{
   auto& network=*workers[worker]->network;
   const auto localWindow=adaptiveHandoff?network.residentReadWindow(window):window;
   while(gather->inFlight<window && gather->next<pieces->size()){
    if(pieces->at(gather->next).local && gather->localInFlight>=localWindow){
     ++adaptiveHandoffDeferrals;
     break;
    }
    const auto part=pieces->at(gather->next++);
    ++gather->inFlight;
    if(part.local){
     ++gather->localInFlight;
     if(adaptiveHandoff)++adaptiveWindows[localWindow];
    }
    auto done=[=](const Bytes& b){
     order.unpack(b.data(),part.offset,b.size(),gather->data.data());
     if(part.local){
      residentReadBytes+=b.size();
      --gather->localInFlight;
     }
     --gather->inFlight;
     if(gather->inFlight==0 && gather->next==pieces->size()){
      *pump={};
      lastProgress=cycle;
      cb(gather->data);
     }else (*pump)();
    };
    if(part.local)localRead(worker,part.address,part.bytes,done,vSourceFill);
    else {
     taskTraffic[owner].first+=part.bytes;
     // Fragment lengths are even for both FP16 and FP32 and are copied as raw bytes.
     workers[worker]->network->readMatrix(part.address,1,part.bytes/2,part.bytes,2,
                                          2,std::move(done),traffic,kvTrace);
    }
   }
  };
  (*pump)();
 }

 void readMatrix(uint32_t i,uint64_t a,uint64_t rows,uint64_t cols,uint64_t rs,uint64_t cs,uint64_t elem,Memory::Read cb,uint64_t owner=UINT64_MAX,
                 NetworkMemory::Traffic traffic={},bool requiredLocal=false,uint64_t kvTrace=0){
  if(owner==UINT64_MAX)owner=workers[i]->task[39];
  const auto vSourceFill=kvTrace && tasks[owner][16]==2?kvTrace:0;
  if(!timeline.empty() && owner<timeline.size()){
   auto& entry=timeline[owner];
   if(entry.dispatched && !entry.firstRead){
    entry.firstRead=cycle;
    cb=[this,owner,done=std::move(cb)](const Bytes& bytes){
     timeline[owner].firstAck=cycle;
     done(bytes);
    };
   }
  }
  if(optimized){
   for(const auto& t:residentLive[i])if(t.covers(a,rows,cols,rs,cs,elem)){
    const bool coalesced=coalescePrefillResidentIO;
    const MatrixTransferOrder rowOrder{rows,cols,elem,false};
    const bool contiguous=packedLocal&&(cols==1||t.offset(a+cs)==t.offset(a)+elem)&&
                          (rows==1||t.offset(a+rs)==t.offset(a)+cols*elem)&&
                          (!coalesced||t.contiguousElements(rowOrder,a,rs,cs,0,rows*cols*elem)==rows*cols);
    const auto limit=workers[i]->ltcm->localMaxRequestBytes();
    const bool contiguousRows=cols==1 || t.offset(a+cs)==t.offset(a)+elem;
    if(prefillHandoff && owner<tasks.size() && tasks[owner][2]==0 && contiguousRows &&
        (!coalesced || contiguous) &&
        (contiguous?rows*cols*elem>limit:rows>1)){
     auto pieces=std::make_shared<std::vector<ReadFragment>>();
     const auto spans=contiguous?1:rows;
     const auto spanBytes=rows*cols*elem/spans;
     for(size_t row=0;row<spans;++row)
      for(size_t start=0;start<spanBytes;start+=limit)
       pieces->push_back({t.local+t.offset(a+row*rs)+start,row*spanBytes+start,
                          std::min<size_t>(limit,spanBytes-start),true});
     ++pipelinedLocalReads;
     readFragments(i,owner,rows*cols*elem,pieces,std::move(cb),{},kvTrace);
     return;
    }
    if(contiguous){
     localRead(i,t.local+t.offset(a),rows*cols*elem,[this,cb](const Bytes&b){lastProgress=cycle;residentReadBytes+=b.size();cb(b);},vSourceFill);return;
    }
    const bool columns=coalesced && t.contiguousColumns(a,rows,cols,rs,cs);
    const bool packedV=packedPrefillVSource && owner<tasks.size() && tasks[owner][2]==0 &&
                       tasks[owner][16]==2 && t.packedTranspose(a,rows,cols,rs,cs);
    if(columns || packedV || coalesced){
     if(coalesced)++residentReadPlans[columns?1:0];
     const auto page=coalesced?workers[i]->allocator->allocationPageBytes():0;
     readResidentMatrix(i,t,a,rs,cs,{rows,cols,elem,columns||packedV},std::move(cb),vSourceFill,page);
     return;
    }
    auto data=std::make_shared<Bytes>(rows*cols*elem);auto row=std::make_shared<uint64_t>(0);auto pump=std::make_shared<Memory::Done>();
    *pump=[=]{uint64_t r=*row;uint64_t first=t.offset(a+r*rs),last=t.offset(a+r*rs+(cols-1)*cs)+elem;
     localRead(i,t.local+first,last-first,[=](const Bytes& b){for(uint64_t c=0;c<cols;++c)std::memcpy(data->data()+(r*cols+c)*elem,b.data()+t.offset(a+r*rs+c*cs)-first,elem);
      if(++*row<rows)(*pump)();else{*pump={};lastProgress=cycle;residentReadBytes+=data->size();cb(*data);}},vSourceFill);
    };(*pump)();return;
   }
  }
  if(optimized){
   const uint64_t end=a+(rows-1)*rs+(cols-1)*cs+elem;bool overlap=false;
   for(const auto& t:residentLive[i])if(a<t.address+(t.rows-1)*t.rs+(t.cols-1)*t.cs+t.elem && t.address<end){overlap=true;break;}
   if(overlap){
    auto pieces=std::make_shared<std::vector<ReadFragment>>();bool any=false;
    const MatrixTransferOrder order{rows,cols,elem,coalescePrefillResidentIO && rs==elem && cs!=elem};
    const auto localLimit=prefillHandoff?workers[i]->ltcm->localMaxRequestBytes():UINT64_MAX;
    const auto page=order.byColumn?workers[i]->allocator->allocationPageBytes():0;
    for(size_t index=0;index<rows*cols;++index){
     uint64_t logical=a+order.row(index)*rs+order.column(index)*cs,source=logical;bool local=false;
     for(const auto& t:residentLive[i])if(t.covers(logical,1,1,elem,elem,elem)){source=t.local+t.offset(logical);local=true;any=true;break;}
     uint64_t offset=index*elem;
     if(!pieces->empty() && pieces->back().local==local &&
        (!local || (pieces->back().bytes<localLimit && (!page || source%page))) &&
        pieces->back().address+pieces->back().bytes==source &&
        pieces->back().offset+pieces->back().bytes==offset)pieces->back().bytes+=elem;
     else pieces->push_back({source,offset,elem,local});
    }
    const bool overlapFragments=owner<tasks.size() && ((prefillResidency && tasks[owner][2]==0) ||
                                (overlapDownReads && tasks[owner][3]==1 &&
                                 tasks[owner][16]==0 && tasks[owner][9]>2048));
    if(any && (overlapFragments || order.byColumn)){
     if(requiredLocal)
      require(std::all_of(pieces->begin(),pieces->end(),[](const ReadFragment& part){return part.local;}),
          "incomplete required LTCM input");
     if(prefillResidency && overlapFragments)++pipelinedMixedReads;
     if(order.byColumn)++residentReadPlans[2];
     readFragments(i,owner,rows*cols*elem,pieces,std::move(cb),std::move(traffic),kvTrace,
                   order,overlapFragments?8:1);
     return;
    }
    if(any){auto data=std::make_shared<Bytes>(rows*cols*elem);auto next=std::make_shared<size_t>(0);auto pump=std::make_shared<Memory::Done>();
     *pump=[=]{auto part=pieces->at(*next);auto done=[=](const Bytes& b){std::copy(b.begin(),b.end(),data->begin()+part.offset);if(part.local)residentReadBytes+=b.size();if(++*next<pieces->size())(*pump)();else{*pump={};lastProgress=cycle;cb(*data);}};
      if(part.local)localRead(i,part.address,part.bytes,done,vSourceFill);else readMatrix(i,part.address,1,part.bytes/elem,part.bytes,elem,elem,done,owner,traffic,false,kvTrace);
     };(*pump)();return;
    }
   }
  }
  require(!requiredLocal,"required input reached HBM");
  auto progress=[this,cb=std::move(cb)](const Bytes& bytes){lastProgress=cycle;cb(bytes);};
  taskTraffic[owner].first+=rows*cols*elem;
  auto&w=*workers[i];if(real)w.network->readMatrix(a,rows,cols,rs,cs,elem,std::move(progress),std::move(traffic),kvTrace);else w.fixture->readMatrix(a,rows,cols,rs,cs,elem,std::move(progress));
 }

 void writeResidentMatrix(uint32_t worker,ResidentTensor view,uint64_t a,uint64_t rs,uint64_t cs,
                          MatrixTransferOrder order,Bytes data,Memory::Done cb) {
  auto payload=std::make_shared<Bytes>(std::move(data));
  auto next=std::make_shared<size_t>(0);
  auto pump=std::make_shared<Memory::Done>();
  const auto limit=workers[worker]->ltcm->localMaxRequestBytes();
  *pump=[=]{
   const auto first=*next;
   const auto count=view.contiguousElements(order,a,rs,cs,first,limit);
   const auto destination=view.local+view.offset(a+order.row(first)*rs+order.column(first)*cs);
   Bytes part(count*order.elem);
   order.pack(payload->data(),first*order.elem,part.size(),part.data());
   localWrite(worker,destination,part,[=]{
    *next+=count;
    if(*next<order.rows*order.cols)(*pump)();
    else{*pump={};cb();}
   });
  };
  (*pump)();
 }

 void writeMatrix(uint32_t i,uint64_t a,uint64_t rows,uint64_t cols,uint64_t rs,uint64_t cs,uint64_t elem,Bytes b,Memory::Done cb,uint64_t owner=UINT64_MAX){
  if(owner==UINT64_MAX)owner=workers[i]->task[39];
  for(auto& worker:workers){auto& cache=*worker;
   if(cache.inputCacheTracking){const auto& k=cache.inputCacheKey;
    if(trackPrefillInputTiles && k[4]==2 && k[3]>=2*k[2]){
     cache.inputTileCache.invalidate(a,rows,cols,rs,cs,elem);
     cache.inputCacheValid &= cache.inputTileCache.complete();
     continue;
    }
    const uint64_t end=a+(rows-1)*rs+(cols-1)*cs+elem;
    const uint64_t cachedEnd=k[0]+(k[1]-1)*k[3]+(k[2]-1)*k[4]+2;
    if(a<cachedEnd&&k[0]<end){cache.inputCacheValid=false;++cache.inputCacheGeneration;}
   }
  }
  if(auto* handoff=peerGroup(peerByProducer,owner);handoff && handoff->state==PeerActivation::Local){
   require(a==tasks[owner][6] && rows==16 && cols==512 && elem==2,
           "unexpected peer activation write view");
   writePeerActivation(i,owner,std::move(b),std::move(cb));
   return;
  }
  if(auto* exchange=exchangeFor(owner);exchange && exchange->state==Exchange::Local){
   require(exchange->output.covers(a,rows,cols,rs,cs,elem) && cs==elem && rs==exchange->output.rs,
           "invalid Prefill exchange write view");
   writeExchange(i,*exchange,{owner,0,0,a,rows,cols,rs,cs,elem},std::move(b),std::move(cb));
   return;
  }
  if(optimized){
   const uint64_t id=owner;auto range=residency.equal_range(id);auto found=std::find_if(range.first,range.second,[&](const auto& entry){return entry.second.covers(a,rows,cols,rs,cs,elem);});
   if(found!=range.second && found->second.covers(a,rows,cols,rs,cs,elem)){
    auto t=found->second;auto& live=residentLive[i];
    const bool publishOnAck=residentGroupFor(id)!=nullptr ||
        (!requiredPools.empty() && dynamicByProducer[id].size()==1 &&
         dynamicOutputs[dynamicByProducer[id].front()].required);
    if(!onlineReuse&&!dynamicLtcm)live.erase(std::remove_if(live.begin(),live.end(),[&](const ResidentTensor& old){const bool overlap=old.task!=t.task && old.local<t.local+t.size() && t.local<old.local+old.size();if(overlap)memoryEvent("resident_release",i,old.task,old.address,old.local,old.size());return overlap;}),live.end());
    auto publish=[this,i,t]{
     auto& entries=residentLive[i];
     if(std::none_of(entries.begin(),entries.end(),[&](const ResidentTensor& old){
      return old.task==t.task && old.address==t.address;
     })){
      entries.push_back(t);
      memoryEvent("resident_acquire",i,t.task,t.address,t.local,t.size());
     }
    };
    if(!publishOnAck)publish();
    auto written=[this,id,a,rows,cols,rs,cs,elem,b,cb,publishOnAck,publish]{
     if(publishOnAck)publish();
     if(windowResidency && windowByProducer[id]!=SIZE_MAX){
      auto& window=consumerWindows[windowByProducer[id]];
      require(window.state==ConsumerWindow::Local,"publication outside a granted consumer window");
      window.lastPublication=cycle;
     }
     std::array<uint64_t,6>header{a,rows,cols,rs,cs,elem};
     residentEvidence.write((char*)header.data(),48);
     residentEvidence.write((char*)b.data(),b.size());
     residentEvidence.flush();
     residentWriteBytes+=b.size();
     lastProgress=cycle;
     cb();
    };
    const MatrixTransferOrder rowOrder{rows,cols,elem,false};
    if(packedLocal&&(cols==1||t.offset(a+cs)==t.offset(a)+elem)&&
       (rows==1||t.offset(a+rs)==t.offset(a)+cols*elem)&&
       (!coalescePrefillResidentIO||t.contiguousElements(rowOrder,a,rs,cs,0,b.size())==rows*cols)){
     localWrite(i,t.local+t.offset(a),b,std::move(written));return;
    }
    if(coalescePrefillResidentIO){
     const bool columns=t.contiguousColumns(a,rows,cols,rs,cs);
     ++residentWritePlans[columns?1:0];
     writeResidentMatrix(i,t,a,rs,cs,{rows,cols,elem,columns},std::move(b),std::move(written));
     return;
    }
    auto row=std::make_shared<uint64_t>(0);auto pump=std::make_shared<Memory::Done>();
    *pump=[=]{uint64_t r=*row;uint64_t first=t.offset(a+r*rs);Bytes packed(b.begin()+r*cols*elem,b.begin()+(r+1)*cols*elem);
     localWrite(i,t.local+first,packed,[=]{if(++*row<rows)(*pump)();else{*pump={};written();}});
    };(*pump)();return;
   }
  }
  writeHbm(i,a,rows,cols,rs,cs,elem,std::move(b),std::move(cb),owner);
 }

 void writeHbm(uint32_t i,uint64_t a,uint64_t rows,uint64_t cols,uint64_t rs,uint64_t cs,
               uint64_t elem,Bytes b,Memory::Done cb,uint64_t owner){
  taskTraffic[owner].second+=rows*cols*elem;
  if(hbmWriteSamples.is_open())
   hbmWriteSamples<<cycle<<','<<i<<','<<owner<<','<<a<<','<<rows*cols*elem<<'\n';
  auto&w=*workers[i];if(real){auto mirror=b;w.network->writeMatrix(a,rows,cols,rs,cs,elem,std::move(b),[=]{
   for(uint64_t r=0;r<rows;++r)for(uint64_t c=0;c<cols;++c)std::memcpy(HBM::data.data()+a+r*rs+c*cs,mirror.data()+(r*cols+c)*elem,elem);
   cb();});}else w.fixture->writeMatrix(a,rows,cols,rs,cs,elem,std::move(b),std::move(cb));
 }
 bool verifyDynamicFrames() {
  if(!dynamicVerifyFrames)return true;
  auto& w=*workers[0];
  using Use=LTCMManager::Use;
  constexpr size_t capacity=LTCMManager::capacity;
  const Bytes first{0x4a}, last(64,0xa4);
  if(dynamicProbeStage==0 || dynamicProbeStage==3){
   if(!w.allocator->empty())return false;
   std::vector<uint64_t> handles;
   uint64_t grant=0;
   if(!w.allocator->reserve({{capacity,dynamicProbeStage==0?Use::Activation:Use::DMA}},0,handles,grant))return false;
   dynamicProbeHandle=handles.front();
   ++dynamicProbeStage;
  }
  if((dynamicProbeStage==1 || dynamicProbeStage==4) && w.allocator->ready(dynamicProbeHandle)){
   const bool firstPass=dynamicProbeStage==1;
   const auto handle=dynamicProbeHandle;
   dynamicProbeStage=2;
   w.network->localWrite(handle,first,[this,&w,handle,first,last,firstPass]{
    w.network->localWrite(handle+capacity-last.size(),last,[this,&w,handle,first,last,firstPass]{
     // The real DMA path used to update state words within the final data page.
     w.ltcm->dma_read_from_host_to_globalmem(physicalAddress(0),64,handle+4096,
      [this,&w,handle,first,last,firstPass](bool ok){
       require(ok,"full LTCM probe DMA failed");
       w.network->localRead(handle,1,[this,&w,handle,first,last,firstPass](const Bytes& data){
        require(data==first,"LTCM page zero payload was corrupted");
        w.network->localRead(handle+capacity-last.size(),last.size(),[this,&w,handle,last,firstPass](const Bytes& tail){
         require(tail==last,"LTCM final page payload was corrupted");
         w.allocator->close(handle);
         dynamicProbeStage=firstPass?3:5;
        });
       });
      });
    });
   });
  }
  if(dynamicProbeStage==5 && w.allocator->empty()){
   std::printf("[LTCM_FULL_CAPACITY] frames=512 first_and_last_byte_verified=1 reallocated=1 cycle=%llu\n",
      (unsigned long long)cycle);
   dynamicVerifyFrames=false;
   return true;
  }
  lastProgress=cycle;
  return false;
 }
 static constexpr size_t dmaHeadroom=16;
 // Allow a consumer to enter while previously published tensors are live.
 // This threshold restricts optional admission, with no fixed frame addresses.
 static constexpr size_t dynamicHeadroom=160;
 uint64_t localAddress(uint32_t worker,uint64_t address) const {
  return address&LTCMManager::handleBit?address:workers[worker]->ltcm->getBaseAddr()+address;
 }
 uint64_t offsetAddress(uint32_t worker,uint64_t address) const {
  return address&LTCMManager::handleBit?address:address-workers[worker]->ltcm->getBaseAddr();
 }
 uint64_t scratchA(uint32_t i) const {return dynamicLtcm?workers[i]->primaryStorage.a:0x10000;}
 uint64_t scratchB(uint32_t i) const {return dynamicLtcm?workers[i]->primaryStorage.b:0x90000;}
 uint64_t kvAddress(uint32_t i,uint32_t slot) const {
  return dynamicLtcm?kvSlots.at(i)[slot].handle:0x160000+slot*8192;
 }
 TaskStorage& storageFor(uint32_t i,const Task& t) {
  return secondary(t)?workers[i]->secondaryStorage:workers[i]->primaryStorage;
 }
 void closeRetained(Worker& worker) {
  if(worker.retainedA){
   // A currently in use belongs to primaryStorage until its owner retires.
   if(worker.retainedA!=worker.primaryStorage.a)worker.allocator->close(worker.retainedA);
   worker.retainedA=0;
  }
 }
 void loadFfnGroups(const std::string& path) {
  std::ifstream input(path,std::ios::binary);
  require(readReuseWord(input)==1,"bad FFN LTCM group version");
  const auto count=readReuseWord(input);
  require(count<=tasks.size()/2,"invalid FFN LTCM group count");
  ffnGroupByTask.assign(tasks.size(),SIZE_MAX);
  for(uint64_t i=0;i<count;++i){
   const auto first=readReuseWord(input), second=readReuseWord(input), readers=readReuseWord(input);
   require(first<second && second<tasks.size() && readers>0 &&
       tasks[first][1]==tasks[second][1] && ffnGroupByTask[first]==SIZE_MAX &&
       ffnGroupByTask[second]==SIZE_MAX && dynamicByProducer[first].size()==1 &&
       dynamicByProducer[second].size()==1,"invalid FFN LTCM producer pair");
   const auto a=dynamicByProducer[first].front(), b=dynamicByProducer[second].front();
   require(dynamicOutputs[a].readers==readers && dynamicOutputs[b].readers==readers,
       "inconsistent FFN LTCM consumer count");
   uint64_t previous=second;
   for(uint64_t j=0;j<readers;++j){
    const auto user=readReuseWord(input);
    require(user>previous && user<tasks.size() && tasks[user][3]==2 && tasks[user][16]==6 &&
        tasks[user][1]==tasks[first][1],"invalid FFN LTCM consumer");
    const auto& reads=dynamicConsumers[user];
    require(std::find(reads.begin(),reads.end(),a)!=reads.end() &&
        std::find(reads.begin(),reads.end(),b)!=reads.end(),"missing FFN LTCM dependency");
    previous=user;
   }
   ffnGroupByTask[first]=ffnGroupByTask[second]=ffnGroups.size();
   ffnGroups.push_back({first,second});
  }
  require(input.peek()==std::ifstream::traits_type::eof(),"trailing FFN LTCM group records");
 }

 struct DynamicOutput {
  std::multimap<uint64_t,ResidentTensor>::iterator record;
  uint64_t readers;
  bool allocated;
  bool grouped=false;
  bool required=false;
 };

 struct RequiredPool {
  size_t bytes=0;
  uint64_t handle=0;
  uint64_t lastReader=0;
  std::vector<std::pair<size_t,size_t>> placements;
 };

 struct ConsumerWindow {
  enum State {Pending, Local, HBM, Closed} state=Pending;
  size_t bytes=0;
  uint64_t reader=0, handle=0, firstDenied=UINT64_MAX;
  uint64_t granted=0, lastPublication=0, closed=0, freed=0;
  TaskStorage workspace;
  std::vector<std::pair<size_t,size_t>> placements;
 };

 PeerActivation* peerGroup(const std::vector<size_t>& byTask,uint64_t id) {
  if(byTask.empty() || id>=byTask.size() || byTask[id]==SIZE_MAX)return nullptr;
  return &peerActivations[byTask[id]];
 }

 Exchange* exchangeFor(uint64_t producer) {
  if(exchangeByProducer.empty() || producer>=exchangeByProducer.size() ||
     exchangeByProducer[producer]==SIZE_MAX)return nullptr;
  return &exchanges[exchangeByProducer[producer]];
 }

 void loadExchanges(const std::string& path) {
  std::ifstream input(path,std::ios::binary);
  require(input.good() && readReuseWord(input)==1,"invalid Prefill exchange metadata");
  const auto count=readReuseWord(input);
  require(count<=tasks.size(),"invalid Prefill exchange count");
  exchangeByProducer.assign(tasks.size(),SIZE_MAX);
  exchangeByReader.resize(tasks.size());
  exchangePages.resize(managers.workers());
  exchangeEntries.resize(managers.workers());
  if(delayedExchanges){
   deferredCandidates.resize(managers.workers());
   deferredFilling.resize(managers.workers());
   exchangeReaderDispatched.resize(tasks.size());
  }
  for(size_t index=0;index<count;++index){
   Exchange exchange;
   auto& view=exchange.output;
   view.task=readReuseWord(input);
   view.address=readReuseWord(input);
   view.rows=readReuseWord(input);
   view.cols=readReuseWord(input);
   view.rs=readReuseWord(input);
   view.cs=readReuseWord(input);
   view.elem=readReuseWord(input);
   exchange.keepHbm=readReuseWord(input)!=0;
   require(view.task<tasks.size() && exchangeByProducer[view.task]==SIZE_MAX &&
           !tasks[view.task][2] && dynamicByProducer[view.task].empty() && view.rows && view.cols &&
           (view.elem==2 || view.elem==4) && view.cs==view.elem && view.cols<=view.rs/view.elem &&
           view.rows<=LTCMManager::capacity/view.rs && view.address==tasks[view.task][6],
           "invalid Prefill exchange producer");
   exchangeByProducer[view.task]=index;
   const auto destinations=readReuseWord(input);
   require(destinations && destinations<=managers.workers(),"invalid Prefill exchange destination count");
   std::set<uint32_t> workersSeen;
   for(size_t d=0;d<destinations;++d){
    const auto worker=readReuseWord(input), row=readReuseWord(input), rowEnd=readReuseWord(input);
    const auto col=readReuseWord(input), colEnd=readReuseWord(input), readers=readReuseWord(input);
    require(worker<managers.workers() && workersSeen.insert(worker).second && row<rowEnd &&
            rowEnd<=view.rows && col<colEnd && colEnd<=view.cols && readers && readers<tasks.size(),
            "invalid Prefill exchange replica");
    auto local=view;
    if(worker!=tasks[view.task][1]){
     local.address+=row*view.rs+col*view.elem;
     local.rows=rowEnd-row;
     local.cols=colEnd-col;
    }
    uint64_t previous=view.task;
    std::vector<uint64_t> readerTasks;
    if(delayedExchanges)readerTasks.reserve(readers);
    for(size_t r=0;r<readers;++r){
     const auto reader=readReuseWord(input);
     require(reader>previous && reader<tasks.size() && !tasks[reader][2] && tasks[reader][1]==worker,
             "invalid Prefill exchange reader");
     exchangeByReader[reader].push_back({index,d});
     if(delayedExchanges)readerTasks.push_back(reader);
     previous=reader;
    }
    exchange.destinations.push_back({local,static_cast<uint32_t>(worker),readers,previous,std::move(readerTasks)});
   }
   exchanges.push_back(std::move(exchange));
  }
  require(input.peek()==std::ifstream::traits_type::eof(),"trailing Prefill exchange metadata");
 }

 unsigned peerSide(const PeerActivation& group,uint32_t worker) const {
  if(tasks[group.readers[0]][1]==worker)return 0;
  require(tasks[group.readers[1]][1]==worker,"unexpected peer activation worker");
  return 1;
 }

 void loadPeerActivations(const std::string& path) {
  std::ifstream input(path,std::ios::binary);
  require(input.good(),"missing peer activation metadata");
  const auto version=readReuseWord(input);
  require(version==1 || version==2,"invalid peer activation metadata");
  const auto count=readReuseWord(input);
  require(count<=tasks.size(),"invalid peer activation group count");
  peerByReader.assign(tasks.size(),SIZE_MAX);
  peerByProducer.assign(tasks.size(),SIZE_MAX);
  for(size_t index=0;index<count;++index){
   PeerActivation group;
   if(version==2){
    const auto readers=readReuseWord(input);
    require(readers==1 || readers==2,"invalid peer activation reader count");
    group.readerCount=readers;
   }
   for(unsigned side=0;side<group.readerCount;++side){
    auto& reader=group.readers[side];
    reader=readReuseWord(input);
    require(reader<tasks.size() && peerByReader[reader]==SIZE_MAX && tasks[reader][3]==1 &&
            !tasks[reader][2] && !tasks[reader][16] && !tasks[reader][31] &&
            tasks[reader][7]==peerRows && tasks[reader][9]==peerCols,"invalid peer Down task");
    peerByReader[reader]=index;
   }
   require(group.readerCount==1 || (tasks[group.readers[0]][1]!=tasks[group.readers[1]][1] &&
           tasks[group.readers[0]][4]==tasks[group.readers[1]][4] &&
           tasks[group.readers[0]][10]==tasks[group.readers[1]][10]),"mismatched peer Down inputs");
   const auto members=readReuseWord(input);
   require(members==peerRows/peerPieceRows*peerCols/peerPieceCols,"incomplete peer activation group");
   uint64_t coverage=0;
   for(size_t member=0;member<members;++member){
    const auto id=readReuseWord(input);
    const auto firstReader=*std::min_element(group.readers.begin(),group.readers.begin()+group.readerCount);
    require(id<firstReader && peerByProducer[id]==SIZE_MAX,
            "invalid peer activation task ID");
    const auto& task=tasks[id];
    const auto& reader=tasks[group.readers[0]];
    require(task[3]==2 && task[16]==6 && !task[2] && task[7]==peerPieceRows &&
            task[8]==peerPieceCols && task[6]>=reader[4] && task[14]==reader[10] && task[15]==2,
            "invalid peer activation producer");
    const auto offset=task[6]-reader[4], row=offset/task[14], col=offset%task[14];
    require(row<peerRows && row%peerPieceRows==0 && col<peerCols*2 && col%(peerPieceCols*2)==0,
            "invalid peer activation bounds");
    const auto bit=uint64_t{1}<<(row/peerPieceRows*(peerCols/peerPieceCols)+col/(peerPieceCols*2));
    require(!(coverage&bit),"overlapping peer activation pieces");
    coverage|=bit;
    const auto side=peerSide(group,task[1]);
    group.firstProducer[side]=std::min(group.firstProducer[side],id);
    peerByProducer[id]=index;
   }
   peerActivations.push_back(group);
  }
  require(input.peek()==std::ifstream::traits_type::eof(),"trailing peer activation metadata");
 }

 void loadPrefillProtection() {
  const auto count=managers.workers();
  protectedPeerGroups.resize(count);
  protectedAttention.resize(count);
  protectedAttentionCursor.resize(count);
  for(size_t index=0;index<peerActivations.size();++index){
   const auto& group=peerActivations[index];
   for(unsigned side=0;side<group.readerCount;++side)
    protectedPeerGroups[tasks[group.readers[side]][1]].push_back(index);
  }
  for(uint64_t id=0;id<tasks.size();++id){
   const auto& task=tasks[id];
   const auto worker=task[1];
   if(attentionHandoff(task) && !dynamicByProducer[id].empty())
    protectedAttention[worker].push_back(id);
   if(task[2] || task[3]!=1 || task[16])continue;
   for(const auto child:successors[id]){
    if(peerByProducer[child]==SIZE_MAX || tasks[child][1]!=worker)continue;
    auto& group=peerActivations[peerByProducer[child]];
    auto& first=group.firstProducer[peerSide(group,worker)];
    first=std::min(first,id);
   }
  }
 }

 void loadPeerDownPrerequisites() {
  // Keep the original DAG edges for retirement. Before starting either Down,
  // finish the external prerequisites so all remaining SwiGLU can run on the
  // secondary lanes while Down occupies the GEMM lanes.
  peerDownPrerequisiteGroups.resize(tasks.size());
  for(size_t id=0;id<tasks.size();++id){
   auto& groups=peerDownPrerequisiteGroups[id];
   for(auto child:successors[id]){
    for(auto group:{peerByProducer[child],peerByReader[child]})
     if(group!=SIZE_MAX && peerByProducer[id]!=group)groups.push_back(group);
   }
   std::sort(groups.begin(),groups.end());
   groups.erase(std::unique(groups.begin(),groups.end()),groups.end());
   for(auto group:groups)++peerActivations[group].pendingPrerequisites;
  }
 }

 bool peerDownCanStart(const PeerActivation& group) const {
  return group.state==PeerActivation::Local && !group.pendingPrerequisites &&
      group.destinations[0].written[0]==peerTileRowsReady &&
      (group.readerCount==1 || group.destinations[1].written[0]==peerTileRowsReady);
 }

 void enqueuePeerDown(PeerActivation& group) {
  if(!peerDownCanStart(group))return;
  for(unsigned side=0;side<group.readerCount;++side){
   const auto reader=group.readers[side];
   if(!group.destinations[side].dispatched)ready[tasks[reader][1]].insert(reader);
  }
 }

 void loadGemmInputTiles(const std::string& path) {
  std::ifstream input(path,std::ios::binary);
  require(input.good(),"missing GEMM input tile metadata");
  const auto version=readReuseWord(input);
  require(version==1 || version==2,"invalid GEMM input tile metadata");
  gemmInputTiles.resize(tasks.size());
  gemmInputDependencies.resize(tasks.size());
  if(timedPrefillWeight)prefillFirstTileProducers.resize(tasks.size());
  const size_t readers=readReuseWord(input);
  require(readers<=tasks.size(),"invalid GEMM input reader count");
  for(size_t index=0;index<readers;++index){
   const uint64_t reader=readReuseWord(input),barriers=readReuseWord(input),tiles=readReuseWord(input);
   require(reader<tasks.size() && tiles && tiles==(tasks[reader][9]+63)/64 &&
           barriers<=reader && gemmInputTiles[reader].pendingWriters.empty(),
           "invalid GEMM input tile reader");
   auto& entry=gemmInputTiles[reader];
   entry.barriers=barriers;
   entry.pendingWriters.resize(tiles);
   auto readDependencies=[&](uint32_t tile,size_t count){
    require(count<=reader,"invalid GEMM input dependencies");
    for(size_t position=0;position<count;++position){
     const auto dependency=readReuseWord(input);
     require(dependency<reader,"out-of-order GEMM input dependency");
     gemmInputDependencies[dependency].push_back({reader,tile});
     if(timedPrefillWeight && (!tile || tile==gemmLaunchBarrier))
      prefillFirstTileProducers[reader].emplace_back(dependency,tile==gemmLaunchBarrier);
    }
   };
   readDependencies(gemmLaunchBarrier,barriers);
   for(uint32_t tile=0;tile<tiles;++tile){
    const auto writers=readReuseWord(input);
    readDependencies(tile,writers);
    entry.pendingWriters[tile]=writers;
   }
  }
  if(version==2){
   normTileWriter.resize(tasks.size());
   normPublishedTiles.resize(tasks.size());
   const auto count=readReuseWord(input);
   require(count<=tasks.size(),"invalid RMSNorm tile writer count");
   for(uint64_t i=0;i<count;++i){
    const auto id=readReuseWord(input);
    require(id<tasks.size() && !normTileWriter[id] && !tasks[id][2] && tasks[id][3]==2 &&
            tasks[id][16]==2 && tasks[id][8]==2048 && tasks[id][15]==2,
            "invalid RMSNorm tile writer");
    normTileWriter[id]=true;
   }
  }
  require(input.peek()==std::ifstream::traits_type::eof(),"trailing GEMM input metadata");
 }

 bool gemmInputCanStart(uint64_t task) const {
  if(gemmInputTiles.empty())return false;
  const auto& input=gemmInputTiles[task];
  return !input.pendingWriters.empty() && !input.barriers && !input.pendingWriters.front();
 }

 void completeGemmInputDependency(uint64_t producer,uint32_t begin=0,uint32_t end=gemmLaunchBarrier) {
  if(gemmInputDependencies.empty())return;
  for(const auto& dependency:gemmInputDependencies[producer]){
   if(dependency.tile<begin || (end!=gemmLaunchBarrier && dependency.tile>=end))continue;
   auto& input=gemmInputTiles[dependency.reader];
   auto& pending=dependency.tile==gemmLaunchBarrier?input.barriers:input.pendingWriters[dependency.tile];
   require(pending>0,"GEMM input dependency underflow");
   --pending;
   if(!input.dispatched && gemmInputCanStart(dependency.reader)){
    ready[tasks[dependency.reader][1]].insert(dependency.reader);
    if(prefillTileScheduling && delayedExchanges)
     for(const auto& [index,side]:exchangeByReader[dependency.reader])offerDeferredReplica(index,side);
   }
  }
 }

 void loadRequiredResidency(const std::string& path,size_t workerCount) {
  std::ifstream input(path,std::ios::binary);
  require(input.good() && readReuseWord(input)==1,"invalid required residency metadata");
  if(windowResidency){
   windowByProducer.assign(tasks.size(),SIZE_MAX);
   windowByReader.assign(tasks.size(),SIZE_MAX);
   closingWindows.resize(workerCount);
  }else requiredPools.resize(workerCount);
  requiredReaders.resize(tasks.size());
  requiredChains=readReuseWord(input);
  require(requiredChains<=tasks.size(),"invalid required residency chain count");
  for(size_t chain=0;chain<requiredChains;++chain){
   const auto worker=readReuseWord(input), reader=readReuseWord(input);
   const auto bytes=readReuseWord(input), count=readReuseWord(input);
   require(worker<workerCount && reader<tasks.size() && !requiredReaders[reader] &&
       tasks[reader][1]==worker && tasks[reader][3]==1 && tasks[reader][2]==0 &&
       tasks[reader][16]==0 && !tasks[reader][31] && count>0 &&
       bytes==tasks[reader][7]*tasks[reader][9]*2 &&
       bytes<=(windowResidency?LTCMManager::capacity:LTCMManager::capacity/2),
       "invalid required LTCM reader");
   ConsumerWindow window;
   window.bytes=bytes;
   window.reader=reader;
   RequiredPool* pool=windowResidency?nullptr:&requiredPools[worker];
   size_t offset=0;
   for(size_t i=0;i<count;++i){
    const auto producer=readReuseWord(input);
    require(producer<reader && (!pool || pool->placements.empty() || producer>pool->lastReader) &&
        dynamicByProducer[producer].size()==1 && tasks[producer][1]==worker &&
        (tasks[producer][3]==2 || tasks[producer][3]==3),"invalid required LTCM producer");
    const auto index=dynamicByProducer[producer].front();
    auto& output=dynamicOutputs[index];
    require(!output.required && attentionOutputReaders[index]==std::vector<uint64_t>{reader},
        "invalid required LTCM reader set");
    if(windowResidency){
     require(windowByProducer[producer]==SIZE_MAX,"duplicate consumer window producer");
     windowByProducer[producer]=consumerWindows.size();
     window.placements.emplace_back(index,offset);
    }else{
     output.required=true;
     pool->placements.emplace_back(index,offset);
    }
    offset+=output.record->second.size();
   }
   require(offset==bytes,"required LTCM input size mismatch");
   if(windowResidency){
    require(windowByReader[reader]==SIZE_MAX,"duplicate consumer window reader");
    windowByReader[reader]=consumerWindows.size();
    consumerWindows.push_back(std::move(window));
   }else{
    pool->bytes=std::max<size_t>(pool->bytes,bytes);
    pool->lastReader=reader;
    requiredReaders[reader]=true;
   }
  }
  require(input.peek()==std::ifstream::traits_type::eof(),"trailing required residency metadata");
 }

 bool reserveRequiredPools() {
  if(requiredPoolsReady)return true;
  bool ready=true;
  for(size_t worker=0;worker<requiredPools.size();++worker){
   auto& pool=requiredPools[worker];
   if(!pool.bytes)continue;
   auto& allocator=*workers[worker]->allocator;
   if(!pool.handle){
    // Keep room for the largest supported GEMM workspace and the DMA issue window.
    std::vector<uint64_t> handles;
    uint64_t grant=0;
    require(allocator.reserveDetailed({{pool.bytes,LTCMManager::Use::Output}},
         0,0,handles,grant)==LTCMManager::ReserveResult::Granted,"required LTCM pool reservation failed");
    pool.handle=handles.front();
    for(const auto& [index,offset]:pool.placements){
     auto& output=dynamicOutputs[index];
     output.record->second.local=pool.handle+offset;
     output.allocated=true;
    }
    lastProgress=cycle;
   }
   ready&=allocator.ready(pool.handle);
  }
  requiredPoolsReady=ready;
  return ready;
 }

 void checkRequiredPools() const {
  using Manager=LTCMManager;
  for(size_t id=0;id<tasks.size();++id){
   const auto& task=tasks[id];
   const auto& pool=requiredPools[task[1]];
   if(!pool.bytes || task[3]!=1)continue;
   const auto requests=gemmWorkspace(task[1],task,id,false);
   const auto& allocator=*workers[task[1]]->allocator;
   const auto pageBytes=allocator.allocationPageBytes();
   size_t pages=(pool.bytes+pageBytes-1)/pageBytes;
   // Allow the full DMA window and an overlapping Attention score buffer.
   pages+=(NetworkMemory::slots+4)*Manager::pageBytes/pageBytes;
   for(const auto& [binding,request]:requests)
    pages+=(request.bytes+pageBytes-1)/pageBytes;
   require(pages<=Manager::capacity/pageBytes &&
       2+requests.size()+NetworkMemory::slots<=allocator.directoryEntries(),
       "required LTCM pool leaves insufficient GEMM workspace");
  }
 }

 struct ResidentGroup {
  uint64_t handle=0;
  unsigned liveMembers=0;
 };

 void loadResidentGroups(const std::string& path) {
  std::ifstream input(path,std::ios::binary);
   require(input.good(),"missing resident group metadata");
   const auto version=readReuseWord(input);
   require(version==1 || (version==2 && prefillResidency),"invalid resident group metadata");
  const auto count=readReuseWord(input);
  require(count<=tasks.size()/2,"invalid resident group count");
  residentGroupByProducer.assign(tasks.size(),SIZE_MAX);
  residentGroups.resize(count);
  for(size_t group=0;group<count;++group){
   const auto reader=readReuseWord(input), members=readReuseWord(input);
   require(reader<tasks.size() && members>=2 && members<=4 && tasks[reader][2]==0,
       "invalid resident group reader");
    auto firstReader=UINT64_MAX;
   const ResidentTensor* prior=nullptr;
   const std::vector<uint64_t>* readers=nullptr;
   for(size_t i=0;i<members;++i){
    const auto producer=readReuseWord(input);
    require(producer<reader && residentGroupByProducer[producer]==SIZE_MAX &&
        tasks[producer][1]==tasks[reader][1] && tasks[producer][2]==0 &&
        dynamicByProducer[producer].size()==1, "invalid resident group producer");
    const auto index=dynamicByProducer[producer].front();
    const auto& output=dynamicOutputs[index];
    const auto& view=output.record->second;
     auto memberReader=reader;
    if(prefillResidency){
     const auto& current=attentionOutputReaders[index];
      memberReader=current.front();
      if(readers && *readers!=current){
       require(version==2 && current.size()>1 && tasks[producer][3]==2 &&
           tasks[producer][16]==3 && tasks[prior->task][3]==2 && tasks[prior->task][16]==3 &&
           std::equal(current.begin(),current.end(),readers->begin(),readers->end(),
               [this](uint64_t a,uint64_t b){return tasks[a][3]==tasks[b][3] && tasks[a][16]==tasks[b][16];}),
           "mismatched resident group readers");
      }
      if(!readers)readers=&current;
    }else require(output.readers==1,"invalid SwiGLU group reader count");
     firstReader=std::min(firstReader,memberReader);
     const auto& inputs=dynamicConsumers[memberReader];
    require(std::find(inputs.begin(),inputs.end(),index)!=inputs.end() &&
        view.size()>0 && view.size()%LTCMManager::pageBytes==0 &&
        (!prior || ((prior->address+prior->cols*prior->elem==view.address ||
                     prior->address+prior->rows*prior->rs==view.address) &&
                    prior->rows==view.rows && prior->rs==view.rs && prior->cs==view.cs &&
                    prior->cols==view.cols && prior->elem==view.elem)), "invalid resident group output");
    residentGroupByProducer[producer]=group;
    prior=&view;
   }
    require(firstReader==reader,"invalid resident group first reader");
  }
  require(input.peek()==std::ifstream::traits_type::eof(),"trailing resident group metadata");
 }

 ResidentGroup* residentGroupFor(uint64_t producer) {
  if(residentGroupByProducer.empty() || residentGroupByProducer[producer]==SIZE_MAX)return nullptr;
  return &residentGroups[residentGroupByProducer[producer]];
 }

 void bindGroupedOutput(DynamicOutput& output, ResidentGroup& group, uint64_t local) {
  const auto handle=local & ~LTCMManager::offsetMask;
  require(!group.handle || group.handle==handle,"resident group handle mismatch");
  if(group.handle)++residentExtensions;
  else group.handle=handle;
  ++group.liveMembers;
  output.grouped=true;
 }

 struct ProjectionGroup {
  enum State {Pending,Local,HBM} state=Pending;
  std::vector<uint64_t> producers;
  std::array<uint64_t,3> readers{};
  size_t remaining=readers.size();
  uint64_t grant=0;
  TaskStorage workspace;
 };

 void loadProjectionGroups(const std::string& path) {
  std::ifstream input(path,std::ios::binary);
  require(input.good() && readReuseWord(input)==1,"missing or invalid LTCM projection groups");
  const auto count=readReuseWord(input);
  require(count<=tasks.size()/4,"invalid LTCM projection group count");
  projectionByProducer.assign(tasks.size(),SIZE_MAX);
  projectionByReader.assign(tasks.size(),SIZE_MAX);
  for(size_t index=0;index<count;++index){
   ProjectionGroup group;
   auto n=readReuseWord(input);
   require(n && n<=LTCMManager::slots,"invalid LTCM projection producer count");
   while(n--){
    const auto id=readReuseWord(input);
    require(id<tasks.size() && (group.producers.empty() || group.producers.back()<id) &&
        projectionByProducer[id]==SIZE_MAX && dynamicByProducer[id].size()==1 &&
        tasks[id][2]==0 && tasks[id][3]==2 && tasks[id][16]==2,"invalid LTCM projection producer");
    if(!group.producers.empty())
     require(tasks[id][1]==tasks[group.producers.front()][1],"cross-worker LTCM projection producer");
    projectionByProducer[id]=index;
    group.producers.push_back(id);
   }
   auto prior=group.producers.back();
   for(auto& id:group.readers){
    id=readReuseWord(input);
    require(id>prior && id<tasks.size() && projectionByReader[id]==SIZE_MAX &&
        tasks[id][1]==tasks[group.producers.front()][1] &&
        tasks[id][2]==0 && tasks[id][3]==1 && !tasks[id][16] && !tasks[id][31],
        "invalid LTCM projection reader");
    for(const auto producer:group.producers){
     const auto output=dynamicByProducer[producer].front();
     const auto& inputs=dynamicConsumers[id];
     require(dynamicOutputs[output].readers==group.readers.size() &&
         std::find(inputs.begin(),inputs.end(),output)!=inputs.end(),"missing LTCM projection dependency");
    }
    projectionByReader[id]=index;
    prior=id;
   }
   projectionGroups.push_back(std::move(group));
  }
  require(input.peek()==std::ifstream::traits_type::eof(),"trailing LTCM projection records");
 }

 using WorkspaceBinding = std::pair<uint64_t TaskStorage::*, LTCMManager::Request>;
 bool prefillKWindowOrder(uint64_t id) const {
  if(!windowPeerA)return false;
  const auto sameWorker=[this](uint64_t task){
   return peerByReader[task]!=SIZE_MAX && peerActivations[peerByReader[task]].readerCount==1;
  };
  if(sameWorker(id))return true;
  const auto peers=sharedPeers.find(id);
  return peers!=sharedPeers.end() && std::any_of(peers->second.begin(),peers->second.end(),sameWorker);
 }

 std::vector<WorkspaceBinding> gemmWorkspace(uint32_t worker,const Task& t,uint64_t id,
                                            bool retainedInput) const {
  using Use=LTCMManager::Use;
  if(t[31])return {{&TaskStorage::a,{128,Use::Activation}}, {&TaskStorage::b,{4*8192,Use::Weight}}};
  const auto kTiles=(t[9]+63)/64;
  const auto nTiles=(t[8]+63)/64;
  const size_t window=reuseSetting("GOLEM_REUSE_WINDOW_K_TILES",32,32);
  require(window>0,"invalid K window");
  const bool kWindowOrder=prefillKWindowOrder(id);
  const bool pinFirst=!kWindowOrder && !t[16] && kTiles>window && nTiles>4 &&
      reuseSetting("GOLEM_REUSE_WINDOW_PIN_FIRST_A_WINDOW",0,1);
  std::vector<WorkspaceBinding> workspace;
  if(!retainedInput)
   workspace.push_back({&TaskStorage::a,{std::min(kTiles,window)*t[7]*128*(pinFirst?2:1),Use::Activation}});
  workspace.push_back({&TaskStorage::b,{reuseSetting("GOLEM_REUSE_WINDOW_PREFETCH_SLOTS",4,4)*8192,Use::Weight}});
  workspace.push_back({&TaskStorage::c,{(kWindowOrder?nTiles:std::min<uint64_t>(4,nTiles))*t[7]*256,Use::Accumulator}});
  const auto peers=sharedPeers.find(id);
  if(peers!=sharedPeers.end() && worker%peers->second.size()==0)
   workspace.push_back({&TaskStorage::cohort,{4*8192,Use::Cohort}});
  return workspace;
 }

 bool admitPeerActivation(PeerActivation& group,uint64_t producer) {
  using Manager=LTCMManager;
  if(group.state==PeerActivation::Pending){
   for(unsigned side=0;side<group.readerCount;++side)
    if(!workers[tasks[group.readers[side]][1]]->allocator->canReserve())return false;
   for(unsigned side=0;side<group.readerCount;++side){
    const auto reader=group.readers[side];
    const auto worker=tasks[reader][1];
    auto workspace=gemmWorkspace(worker,tasks[reader],reader,true);
    auto& destination=group.destinations[side];
    destination.windowed=windowPeerA && group.readerCount==1;
    if(deferWindowC && destination.windowed)
     workspace.erase(std::remove_if(workspace.begin(),workspace.end(),[](const auto& entry){
      return entry.first==&TaskStorage::c;
     }),workspace.end());
    const size_t bytes=destination.windowed?peerInputBytes/peerSegments:peerInputBytes;
    std::vector<Manager::Request> requests{{bytes,Manager::Use::Output}};
    for(const auto& item:workspace)requests.push_back(item.second);
    std::vector<uint64_t> handles;
    uint64_t grant=cycle;
    const bool protect=consumerAdmission && deferWindowC && destination.windowed;
    const auto tileBytes=tasks[reader][7]*256;
    const auto totalCTiles=(tasks[reader][8]+63)/64;
    const auto privateTiles=ReuseWindowGemm::privatePartialCapacity/tileBytes;
    if(protect && splitCProtection && privateTiles && privateTiles<totalCTiles &&
       workers[worker]->te->beginProjectionPartialBuffer(privateTiles*tileBytes))
     destination.privateCTiles=privateTiles;
    auto progress=protect?std::vector<Manager::Request>{
        {(totalCTiles-destination.privateCTiles)*tileBytes,Manager::Use::Accumulator}}:
        followingWorkspace(worker,producer,true);
    const auto result=reserveTask(worker,producer,"peer_activation",requests,1,1,handles,grant,
                                  progress,protect?Manager::Progress::Protect:Manager::Progress::Check);
    if(result!=Manager::ReserveResult::Granted){
     if(destination.privateCTiles){
      workers[worker]->te->endProjectionPartialBuffer();
      destination.privateCTiles=0;
     }
     if(side){
      auto& allocator=*workers[tasks[group.readers[0]][1]]->allocator;
      for(auto handle:group.destinations[0].handles)if(handle)allocator.close(handle);
      for(const auto& item:gemmWorkspace(tasks[group.readers[0]][1],tasks[group.readers[0]],
                                         group.readers[0],true))
       allocator.close(group.workspace[0].*item.first);
      group.destinations[0].handles={};
     }
     group.state=PeerActivation::HBM;
     return true;
    }
    if(protect){
     workers[worker]->protectedConsumer=reader;
     if(destination.privateCTiles)++splitCProtections;
    }
    destination.handles.front()=handles.front();
    auto& storage=group.workspace[side];
    storage.task=reader;
    storage.grant=grant;
    for(size_t slot=0;slot<workspace.size();++slot)
     storage.*workspace[slot].first=handles[slot+1];
    group.grant=std::max(group.grant,grant);
   }
   group.state=PeerActivation::Local;
  }
  return group.state==PeerActivation::HBM || group.grant<=cycle;
 }

 static size_t exchangeFrames(const ResidentTensor& view) {
  return (view.size()+LTCMManager::pageBytes-1)/LTCMManager::pageBytes;
 }

 void closeExchangeReplica(uint32_t worker,ResidentTensor& view) {
  require(view.local && exchangePages[worker]>=exchangeFrames(view) && exchangeEntries[worker],
          "invalid Prefill exchange page accounting");
  workers[worker]->allocator->close(view.local);
  exchangePages[worker]-=exchangeFrames(view);
  --exchangeEntries[worker];
  view.local=0;
 }

 uint64_t peerProtection(uint32_t worker,uint64_t producer,uint64_t lastReader) const {
  for(auto index:protectedPeerGroups[worker]){
   const auto& group=peerActivations[index];
   if(group.state!=PeerActivation::Pending)continue;
   const auto side=peerSide(group,worker);
   if(producer<group.readers[side] && lastReader>=group.firstProducer[side])
    return group.readers[side];
  }
  return UINT64_MAX;
 }

 uint64_t protectAttention(uint32_t worker,uint64_t producer,uint64_t lastReader,
                           std::vector<LTCMManager::Request>& progress) {
  using Use=LTCMManager::Use;
  auto& cursor=protectedAttentionCursor[worker];
  const auto& frontier=protectedAttention[worker];
  while(cursor<frontier.size() && taskFinished[frontier[cursor]])++cursor;
  std::set<uint64_t> stages;
  uint64_t first=UINT64_MAX;
  unsigned pending=0;
  // Sample two upcoming local stages and the immediate handoffs they will unblock.
  for(size_t i=cursor;i<frontier.size() && pending<2;++i){
   const auto id=frontier[i];
   if(id>lastReader)break;
   if(id==producer || taskFinished[id] || dynamicFallbackTasks.count(id))continue;
   first=std::min(first,id);
   ++pending;
   stages.insert(id);
   for(auto index:dynamicByProducer[id])
    for(auto reader:attentionOutputReaders[index])
     if(reader<=lastReader && tasks[reader][1]==worker && attentionHandoff(tasks[reader]))
      stages.insert(reader);
  }
  size_t scoreScratch=0;
  for(auto id:stages){
   if(id==producer || taskFinished[id] || dynamicFallbackTasks.count(id))continue;
   const auto& task=tasks[id];
   // Once admitted, a stage may have removed the local record for an HBM output.
   if(storageFor(worker,task).task==id)continue;
   for(auto index:dynamicByProducer[id]){
    const auto& output=dynamicOutputs[index];
    if(!output.allocated)progress.push_back({output.record->second.size(),Use::Output});
   }
   if(task[3]==4)
    scoreScratch=std::max<size_t>(scoreScratch,task[7]*task[8]*4);
  }
  if(scoreScratch)progress.push_back({scoreScratch,Use::Score});
  return first;
 }

 bool admitExchange(Exchange& exchange,size_t producer) {
  using Manager=LTCMManager;
  if(exchange.state!=Exchange::Pending)return exchange.grant<=cycle;
  const uint32_t source=tasks[producer][1];
  struct Allocation {uint32_t worker; ResidentTensor* view; uint64_t lastReader;};
  std::vector<Allocation> allocations{{source,&exchange.output,producer}};
  for(auto& destination:exchange.destinations){
   if(destination.worker==source)allocations.front().lastReader=destination.lastReader;
   else allocations.push_back({destination.worker,&destination.view,destination.lastReader});
  }
  auto fallback=[&](const char* reason){
   for(const auto& [worker,view,lastReader]:allocations)
    if(view->local)closeExchangeReplica(worker,*view);
   exchange.rejection=reason;
   exchange.state=delayedExchanges?Exchange::Deferred:Exchange::HBM;
   exchange.grant=cycle;
   return true;
  };
  if(delayedExchanges){
   for(const auto& destination:exchange.destinations)
    for(auto reader:destination.readerTasks)
     if(remainingDeps[reader]>2)return fallback("not_near_consumer");
  }
  for(const auto& [worker,view,lastReader]:allocations){
   if(protectPrefill){
    const auto protectedReader=peerProtection(worker,producer,lastReader);
    if(protectedReader!=UINT64_MAX){
     exchange.protectedTask=protectedReader;
     return fallback("ffn_commitment");
    }
   }
   if(exchangePages[worker]+exchangeFrames(*view)>exchangePageBudget ||
      exchangeEntries[worker]>=exchangeEntryBudget)return fallback("replica_budget");
   if(!workers[worker]->allocator->canReserve())return fallback("busy");
  }
  for(const auto& [worker,view,lastReader]:allocations){
   auto& w=*workers[worker];
   std::vector<uint64_t> handles;
   uint64_t grant=cycle;
   const auto headroom=std::max<size_t>(1,w.network->demandLandingHeadroom());
   auto progress=followingWorkspace(worker,producer,true);
   const auto normalProgress=progress.size();
   const auto protectedTask=protectPrefill?protectAttention(worker,producer,lastReader,progress):UINT64_MAX;
   const auto result=w.allocator->reserveDetailed({{view->size(),Manager::Use::Output}},
       headroom,headroom,handles,grant,progress);
   if(result!=Manager::ReserveResult::Granted){
    static constexpr const char* reasons[]={"","busy","directory","pages","segments"};
    if(protectedTask!=UINT64_MAX && progress.size()>normalProgress){
     exchange.protectedTask=protectedTask;
     static constexpr const char* protectedReasons[]={
         "","busy","attention_commitment_directory","attention_commitment_pages","attention_commitment_segments"};
     return fallback(protectedReasons[static_cast<unsigned>(result)]);
    }
    return fallback(reasons[static_cast<unsigned>(result)]);
   }
   view->local=handles.front();
   exchangePages[worker]+=exchangeFrames(*view);
   ++exchangeEntries[worker];
   exchange.grant=std::max(exchange.grant,grant);
  }
  for(auto& destination:exchange.destinations)
   if(destination.worker==source)destination.view.local=exchange.output.local;
  exchange.state=Exchange::Local;
  return exchange.grant<=cycle;
 }

 void offerDeferredReplica(size_t index,size_t side) {
  auto& exchange=exchanges[index];
  if(exchange.state!=Exchange::Deferred || !taskFinished[exchange.output.task])return;
  auto& replica=exchange.destinations[side];
  if(replica.grant || replica.dispatched==replica.readerTasks.size())return;
  if(!replica.offer)replica.offer=cycle;
  deferredCandidates[replica.worker].insert({index,side});
 }

 void offerDeferredOutputs(uint64_t producer) {
  auto* exchange=exchangeFor(producer);
  if(!exchange || exchange->state!=Exchange::Deferred)return;
  for(size_t side=0;side<exchange->destinations.size();++side){
   const auto& replica=exchange->destinations[side];
   if(std::any_of(replica.readerTasks.begin(),replica.readerTasks.end(),
       [this](uint64_t reader){return replicaConsumerReady(reader);}))
    offerDeferredReplica(exchangeByProducer[producer],side);
  }
 }

 bool replicaConsumerReady(uint64_t reader) const {
  return remainingDeps[reader]<=1 || (prefillTileScheduling && gemmInputCanStart(reader));
 }

 void recordExchangeDispatch(uint64_t reader) {
  exchangeReaderDispatched[reader]=true;
  for(const auto& [index,side]:exchangeByReader[reader]){
   if(exchanges[index].state!=Exchange::Deferred)continue;
   auto& replica=exchanges[index].destinations[side];
   ++replica.dispatched;
   if(!replica.firstDispatch)replica.firstDispatch=cycle;
   if(replica.publish){
    ++replica.available;
    if(!replica.firstAvailable)replica.firstAvailable=cycle;
   }
   if(replica.dispatched==replica.readerTasks.size())
    deferredCandidates[replica.worker].erase({index,side});
  }
 }

 void closeDeferredReplica(ExchangeDestination& replica) {
  auto& live=residentLive[replica.worker];
  const auto entry=std::find_if(live.begin(),live.end(),[&](const auto& view){
   return view.local==replica.view.local;
  });
  require(entry!=live.end(),"missing deferred Prefill replica");
  live.erase(entry);
  closeExchangeReplica(replica.worker,replica.view);
  replica.closed=cycle;
 }

 static size_t exchangeTaskClass(const Task& task) {
  if(task[3]==1){
   if(task[16])return 10+std::min<uint64_t>(task[16],2);
   return task[9]>2048?13:14;
  }
  if(task[3]==2)return 16+std::min<uint64_t>(task[16],7);
  return std::min<uint64_t>(task[3],9);
 }

 static void updateExchangeCycles(uint64_t& estimate,uint64_t sample) {
  estimate=estimate?(7*estimate+sample+4)/8:sample;
 }

 uint64_t exchangeTaskDuration(uint64_t id) const {
  const auto& task=tasks[id];
  const auto observed=exchangeTaskCycles[exchangeTaskClass(task)];
  if(observed)return observed;
  if(task[3]==1)return 256+64*((task[9]+63)/64)*((task[8]+63)/64);
  return 128+(task[7]*task[8]+15)/16;
 }

 uint64_t exchangeTaskRemaining(uint64_t id) const {
  const auto elapsed=cycle-exchangeTaskSubmitted[id];
  const auto estimate=exchangeTaskDuration(id);
  // Account for a still-busy lane even when a task runs longer than its mean.
  return elapsed<estimate?estimate-elapsed:std::max<uint64_t>(64,estimate/2);
 }

 uint64_t estimateExchangeDelay(uint32_t worker,uint64_t reader,uint64_t lead) const {
  uint64_t dependencyDelay=0;
  if(remainingDeps[reader] && !(prefillTileScheduling && gemmInputCanStart(reader))){
   for(auto producer:exchangePredecessors[reader]){
    if(taskFinished[producer])continue;
    if(!exchangeTaskSubmitted[producer])return UINT64_MAX;
    dependencyDelay=std::max(dependencyDelay,exchangeTaskRemaining(producer));
   }
  }
  const auto& task=tasks[reader];
  const bool sfuLane=secondary(task);
  const auto primary=exchangePrimaryTask[worker];
  const auto sfu=asyncSoftmax.find(worker);
  uint64_t dispatchDelay=0;
  if(workers[worker]->busy && (!sfuLane || !teAttention(tasks[primary])))
   dispatchDelay=exchangeTaskRemaining(primary);
  if(sfu!=asyncSoftmax.end() && sfu->second.active && (sfuLane || !teAttention(task)))
   dispatchDelay=std::max(dispatchDelay,exchangeTaskRemaining(sfu->second.task[39]));
  unsigned examined=0;
  for(auto earlier:ready[worker]){
   if(earlier>=reader)break;
   if(++examined>4)return UINT64_MAX;
   if(secondary(tasks[earlier])==sfuLane)dispatchDelay+=exchangeTaskDuration(earlier);
   if(dispatchDelay>lead)return dispatchDelay;
  }
  return std::max(dependencyDelay,dispatchDelay);
 }

 static std::array<uint64_t,6> prefillTaskShape(const Task& task) {
  return {task[3],task[16],task[7],task[8],task[9],task[31]};
 }

 uint64_t prefillRemainingCycles(uint64_t id,uint64_t lead) const {
  if(taskFinished[id])return 0;
  if(!exchangeTaskSubmitted[id])return UINT64_MAX;
  const auto& task=tasks[id];
  const auto measured=prefillTaskDurations.find(prefillTaskShape(task));
  if(measured==prefillTaskDurations.end())return UINT64_MAX;
  const auto& w=*workers[task[1]];
  const auto duration=measured->second;
  const auto elapsed=cycle-exchangeTaskSubmitted[id];
  uint64_t delay=elapsed<duration?duration-elapsed:std::min(duration/4,lead);
  if(task[3]==1 && w.busy && w.task[39]==id && (w.gemm->active() || w.parallel->active())){
   const auto launches=task[31]?w.parallel->launches():w.gemm->launches();
   const auto total=((task[8]+63)/64)*((task[9]+63)/64);
   if(launches<total)delay=std::max(delay,duration*(total-launches)/total);
  }
  return delay;
 }

 uint64_t prefillConsumerDelay(uint32_t worker,uint64_t id,uint64_t lead) {
  const auto& w=*workers[worker];
  uint64_t delay=w.busy?prefillRemainingCycles(exchangePrimaryTask[worker],lead):0;
  const auto sfu=asyncSoftmax.find(worker);
  if(sfu!=asyncSoftmax.end() && sfu->second.active && !teAttention(tasks[id]))
   delay=std::max(delay,prefillRemainingCycles(sfu->second.task[39],lead));
  if(!ready[worker].empty() && *ready[worker].begin()<id &&
     !secondary(tasks[*ready[worker].begin()]))return UINT64_MAX;
  if(!remainingDeps[id] || gemmInputCanStart(id))return delay;
  if(streamPeerDown){
   const auto* peer=peerGroup(peerByReader,id);
   if(peer && peerDownCanStart(*peer))return delay;
  }
  // Streaming consumers can use first-tile ACKs in place of producer retirement.
  if(!prefillFirstTileProducers.empty() && !prefillFirstTileProducers[id].empty()){
   for(const auto& [producer,barrier]:prefillFirstTileProducers[id]){
    if(!barrier && !normPublishedTiles.empty() && normPublishedTiles[producer])continue;
    delay=std::max(delay,prefillRemainingCycles(producer,lead));
   }
  }else for(auto producer:exchangePredecessors[id])
   delay=std::max(delay,prefillRemainingCycles(producer,lead));
  return delay;
 }

 enum class PrefillLookaheadKind : size_t {KV, Replica, Weight, Activation};
 static constexpr size_t prefillLookaheadKinds=4;
 struct PrefillLookahead {
  int64_t slack=0;
  uint64_t bytes=0,task=0;
  std::function<bool()> admit;
 };
 using PrefillOffers=std::vector<std::array<PrefillLookahead,prefillLookaheadKinds>>;

 void offerPrefillLookahead(PrefillOffers* offers, uint32_t worker, PrefillLookaheadKind kind,
                          uint64_t task,uint64_t delay,uint64_t fill,uint64_t bytes,
                          std::function<bool()> admit) {
  if(!offers){admit();return;}
  (*offers)[worker][static_cast<size_t>(kind)]={int64_t(delay)-int64_t(fill),bytes,task,std::move(admit)};
 }

 void serviceCoordinatedLookahead() {
  PrefillOffers offers(workers.size());
  serviceDeferredExchanges(&offers);
  serviceTimedPrefillKV(&offers);
  if(timedPrefillWeight)servicePrefillWeights(&offers);
  if(prefillTileScheduling)offerPeerWindows(offers);
  for(auto& workerOffers:offers){
   std::array<size_t,prefillLookaheadKinds> order{0,1,2,3};
   std::sort(order.begin(),order.end(),[&](size_t a,size_t b){
    const auto& x=workerOffers[a];
    const auto& y=workerOffers[b];
    return std::make_tuple(!x.admit,x.slack,x.bytes,x.task,a)<
           std::make_tuple(!y.admit,y.slack,y.bytes,y.task,b);
   });
   const auto count=std::count_if(workerOffers.begin(),workerOffers.end(),
                                   [](const auto& offer){return bool(offer.admit);});
   if(count>1)++contendedPrefillOffers;
   for(auto index:order){
    auto& offer=workerOffers[index];
    if(!offer.admit)break;
    ++prefillOfferAttempts[index];
    if(offer.admit()){
     ++prefillOfferGrants[index];
     break;
    }
   }
  }
 }

 static size_t exchangeFillClass(const ResidentTensor& view) {
  const auto frames=exchangeFrames(view);
  if(frames==1)return 0;
  if(frames==2)return 1;
  return frames<=8?2:3;
 }

 LTCMManager::ReserveResult reservePrefillLookahead(uint32_t worker,uint64_t first,uint64_t last,
      const LTCMManager::Request& request,std::vector<uint64_t>& handles,uint64_t& grant) {
  auto& w=*workers[worker];
  if(w.workspaceWaitTask!=UINT64_MAX || !w.network->prefetchHeadroom())
   return LTCMManager::ReserveResult::Busy;
  auto progress=followingWorkspace(worker,first-1,true);
  protectAttention(worker,first-1,last,progress);
  const auto headroom=std::max<size_t>(1,w.network->demandLandingHeadroom());
  return w.allocator->reserveDetailed({request},headroom,headroom,handles,grant,progress);
 }

 void serviceDeferredExchanges(PrefillOffers* offers=nullptr) {
  if(estimateExchangeWindow && cycle%32)return;
  for(uint32_t worker=0;worker<workers.size();++worker){
   auto& candidates=deferredCandidates[worker];
   auto& w=*workers[worker];
   if(candidates.empty() || deferredFilling[worker] || !w.network->prefetchHeadroom() ||
      !w.allocator->canReserve() || w.workspaceWaitTask!=UINT64_MAX)continue;
   auto chosen=candidates.end();
   uint64_t first=UINT64_MAX;
   uint64_t predictedDelay=0,fillLead=0,fillCost=0;
   for(auto it=candidates.begin();it!=candidates.end();++it){
    auto& replica=exchanges[it->first].destinations[it->second];
    if(replica.retry>cycle)continue;
    if(requireExchangeReuse && replica.readerTasks.size()-replica.dispatched<2){
     replica.denial="one_reader_remaining";
     continue;
    }
    const auto upcoming=std::find_if(replica.readerTasks.begin(),replica.readerTasks.end(),
        [this](uint64_t reader){return !exchangeReaderDispatched[reader] && replicaConsumerReady(reader);});
    if(upcoming==replica.readerTasks.end() || *upcoming>=first)continue;
    if(estimateExchangeWindow){
     const auto measured=exchangeFillCycles[worker][exchangeFillClass(replica.view)];
     const auto fill=measured?measured:512+replica.view.size()/16;
     const auto lead=fill+fill/2+32;
     const auto delay=estimateExchangeDelay(worker,*upcoming,lead);
     if(delay>lead){
      replica.denial="outside_window";
      continue;
     }
     predictedDelay=delay;
     fillLead=lead;
     fillCost=fill;
    }
    first=*upcoming;
    chosen=it;
   }
   if(chosen==candidates.end())continue;
   const auto [index,side]=*chosen;
   const auto bytes=exchanges[index].destinations[side].view.size();
   offerPrefillLookahead(offers,worker,PrefillLookaheadKind::Replica,
       first,predictedDelay,fillCost,bytes,[=]{
    return fillDeferredReplica(worker,index,side,first,predictedDelay,fillLead);
   });

  }
 }

 bool fillDeferredReplica(uint32_t worker,size_t index,size_t side,
                         uint64_t first,uint64_t predictedDelay,uint64_t fillLead) {
   using Manager=LTCMManager;
   auto& w=*workers[worker];
   auto& exchange=exchanges[index];
   auto& replica=exchange.destinations[side];
   auto& view=replica.view;
   replica.retry=cycle+64;
   if(peerProtection(worker,exchange.output.task,replica.lastReader)!=UINT64_MAX){
    replica.denial="ffn_commitment";
    return false;
   }
   if(exchangePages[worker]+exchangeFrames(view)>exchangePageBudget ||
      exchangeEntries[worker]>=exchangeEntryBudget){
    replica.denial="replica_budget";
    return false;
   }
   std::vector<uint64_t> handles;
   const auto request=Manager::Request{view.size(),Manager::Use::Output};
   const auto result=reservePrefillLookahead(worker,first,replica.lastReader,request,handles,replica.grant);
   if(result!=Manager::ReserveResult::Granted){
    static constexpr const char* reasons[]={"","busy","directory","pages","segments"};
    replica.denial=reasons[static_cast<unsigned>(result)];
    replica.grant=0;
    return false;
   }
   deferredCandidates[worker].erase({index,side});
   view.local=handles.front();
   exchangePages[worker]+=exchangeFrames(view);
   ++exchangeEntries[worker];
   deferredFilling[worker]=true;
   replica.denial="";
   replica.decision=cycle;
   replica.predictedDelay=predictedDelay;
   replica.fillLead=fillLead;
   taskTraffic[first].first+=view.size();
   auto traffic=std::make_shared<NetworkMemory::Priority>(NetworkMemory::Priority::Prefetch);
   w.network->readMatrix(view.address,view.rows,view.cols,view.rs,view.cs,view.elem,
       [this,worker,index,side,handle=view.local](const Bytes& bytes){
        localWrite(worker,handle,bytes,[this,worker,index,side]{
         auto& readyReplica=exchanges[index].destinations[side];
         readyReplica.publish=lastProgress=cycle;
         if(estimateExchangeWindow)
          updateExchangeCycles(exchangeFillCycles[worker][exchangeFillClass(readyReplica.view)],
                               cycle-readyReplica.decision);
         deferredFilling[worker]=false;
         residentLive[worker].push_back(readyReplica.view);
         if(!readyReplica.readers)closeDeferredReplica(readyReplica);
        });
       },std::move(traffic));
   return true;
 }

 void sendExchangeSpan(uint64_t producer) {
  auto& transfer=exchangeTransfers.at(producer);
  if(transfer.next==transfer.spans.size()){
   auto complete=std::move(transfer.complete);
   exchangeTransfers.erase(producer);
   complete();
   return;
  }
  const auto& span=transfer.spans[transfer.next];
  const auto source=tasks[producer][1];
  localRead(source,span.source,span.bytes,[this,producer,source](const Bytes& bytes){
   const auto& transfer=exchangeTransfers.at(producer);
   const auto& span=transfer.spans[transfer.next];
   ControlTransportMessage message;
   message.kind=ControlTransportMessageKind::HybridExchangeData;
   message.jobId=producer;
   message.tag=transfer.next;
   message.ownerCore=source;
   message.workerCore=span.worker;
   message.tensorPayload=bytes;
   require(workers[source]->ltcm->sendControlMessage(span.worker,message),"Prefill exchange send failed");
  });
 }

 void receiveExchange(uint32_t receiver,const ControlTransportMessage& message) {
  auto& transfer=exchangeTransfers.at(message.jobId);
  const auto& span=transfer.spans.at(transfer.next);
  require(message.tag==transfer.next && message.ownerCore==tasks[message.jobId][1] &&
          message.workerCore==span.worker,"invalid Prefill exchange message");
  if(message.kind==ControlTransportMessageKind::HybridExchangeData){
   require(receiver==span.worker && !transfer.receiving && message.tensorPayload.size()==span.bytes,
           "invalid Prefill exchange data");
   transfer.receiving=true;
   ControlTransportMessage ack;
   ack.kind=ControlTransportMessageKind::HybridExchangeAck;
   ack.jobId=message.jobId;
   ack.tag=message.tag;
   ack.ownerCore=message.ownerCore;
   ack.workerCore=receiver;
   localWrite(receiver,span.destination,message.tensorPayload,[this,receiver,ack]{
    require(workers[receiver]->ltcm->sendControlMessage(ack.ownerCore,ack),"Prefill exchange ACK failed");
   });
   return;
  }
  require(receiver==message.ownerCore && transfer.receiving && message.tensorPayload.empty(),
          "invalid Prefill exchange ACK");
  exchangeFor(message.jobId)->sent+=span.bytes;
  lastProgress=cycle;
  transfer.receiving=false;
  ++transfer.next;
  sendExchangeSpan(message.jobId);
 }

 void publishExchange(Exchange& exchange,uint32_t source) {
  exchange.published=lastProgress=cycle;
  bool localReader=false;
  for(const auto& destination:exchange.destinations){
   residentLive[destination.worker].push_back(destination.view);
   localReader|=destination.worker==source;
  }
  if(!localReader)closeExchangeReplica(source,exchange.output);
 }

 void writeExchange(uint32_t worker,Exchange& exchange,const ResidentTensor& piece,
                    Bytes data,Memory::Done complete) {
  require(piece.size()==data.size() && exchange.written+piece.size()<=exchange.output.size(),
          "invalid Prefill exchange write size");
  const auto& output=exchange.output;
  const auto producer=output.task;
  const auto elem=output.elem;
  const uint64_t offset=piece.address-output.address;
  const uint64_t firstRow=offset/output.rs, firstColumn=offset%output.rs/elem;
  ExchangeTransfer transfer;
  for(const auto& destination:exchange.destinations){
   if(destination.worker==worker)continue;
   const auto& view=destination.view;
   const auto start=view.address-output.address;
   const auto row0=std::max(firstRow,start/output.rs);
   const auto row1=std::min(firstRow+piece.rows,start/output.rs+view.rows);
   const auto col0=std::max(firstColumn,start%output.rs/elem);
   const auto col1=std::min(firstColumn+piece.cols,start%output.rs/elem+view.cols);
   if(row0>=row1 || col0>=col1)continue;
   const auto limit=workers[worker]->ltcm->localMaxRequestBytes();
   for(auto row=row0;row<row1;++row){
    const auto address=output.address+row*output.rs+col0*elem;
    auto source=output.local+output.offset(address);
    auto target=view.local+view.offset(address);
    auto length=(col1-col0)*elem;
    if(!transfer.spans.empty()){
     auto& last=transfer.spans.back();
     if(last.worker==destination.worker && last.source+last.bytes==source &&
        last.destination+last.bytes==target && last.bytes+length<=limit){
      last.bytes+=length;
      continue;
     }
    }
    while(length){
     const auto bytes=std::min<uint64_t>(limit,length);
     transfer.spans.push_back({destination.worker,source,target,bytes});
     source+=bytes;target+=bytes;length-=bytes;
    }
   }
  }
  auto payload=std::make_shared<Bytes>(std::move(data));
  transfer.complete=[this,worker,producer,piece,payload,complete=std::move(complete)]{
   auto& exchange=*exchangeFor(producer);
   exchange.written+=piece.size();
   if(exchange.written==exchange.output.size())publishExchange(exchange,worker);
   if(exchange.keepHbm){
    writeHbm(worker,piece.address,piece.rows,piece.cols,piece.rs,piece.cs,piece.elem,
             std::move(*payload),complete,producer);
    return;
   }
   const std::array<uint64_t,6> record{piece.address,piece.rows,piece.cols,piece.rs,piece.cs,piece.elem};
   residentEvidence.write(reinterpret_cast<const char*>(record.data()),sizeof(record));
   residentEvidence.write(reinterpret_cast<const char*>(payload->data()),payload->size());
   residentEvidence.flush();
   residentWriteBytes+=piece.size();
   lastProgress=cycle;
   complete();
  };
  require(exchangeTransfers.emplace(producer,std::move(transfer)).second,"overlapping Prefill exchange writes");
  const auto base=output.local+output.offset(piece.address);
  if(piece.cols==output.cols || piece.rows==1){
   localWrite(worker,base,*payload,[this,producer]{sendExchangeSpan(producer);});
   return;
  }
  const auto rowBytes=piece.cols*elem;
  auto row=std::make_shared<size_t>(0);
  auto pump=std::make_shared<Memory::Done>();
  *pump=[this,worker,producer,piece,payload,base,rowBytes,row,pump,stride=output.cols*elem]{
   const auto begin=payload->begin()+*row*rowBytes;
   localWrite(worker,base+*row*stride,Bytes(begin,begin+rowBytes),[this,producer,piece,row,pump]{
    if(++*row<piece.rows){(*pump)();return;}
    *pump={};
    sendExchangeSpan(producer);
   });
  };
  (*pump)();
 }

 uint64_t peerChunkAddress(const PeerActivation& group,unsigned side,uint64_t id,unsigned chunk) const {
  const auto& task=tasks[id];
  const uint64_t offset=task[6]-tasks[group.readers[0]][4];
  const uint64_t row=offset/task[14], kTile=offset%task[14]/128+chunk;
  return peerTileAddress(group.destinations[side],kTile)+row*128;
 }

 size_t peerTileSegment(const PeerDestination& destination,uint32_t kt) const {
  return destination.windowed?kt/peerSegmentTiles:0;
 }

 uint64_t peerTileAddress(const PeerDestination& destination,uint32_t kt) const {
  const auto segment=peerTileSegment(destination,kt);
  require(destination.handles[segment] && !destination.closeCycles[segment],
          "access to released peer Down activation");
  return destination.handles[segment]+(kt-segment*peerSegmentTiles)*peerRows*128;
 }

 void offerPeerWindows(PrefillOffers& offers) {
  using Manager=LTCMManager;
  for(uint32_t worker=0;worker<workers.size();++worker){
   auto& w=*workers[worker];
   if(w.secondaryStorage.task!=UINT64_MAX || w.workspaceWaitTask!=UINT64_MAX ||
      !w.allocator->canReserve() || !w.network->prefetchHeadroom())continue;
   for(auto producer:ready[worker]){
    if(remainingDeps[producer] || !secondary(tasks[producer]))continue;
    auto* group=peerGroup(peerByProducer,producer);
    if(!group || group->state!=PeerActivation::Local || !group->destinations[0].windowed)continue;
    auto& destination=group->destinations[0];
    const auto& task=tasks[producer];
    const auto kt=(task[6]-tasks[group->readers[0]][4])%task[14]/128;
    const auto window=peerTileSegment(destination,kt);
    if(window!=destination.currentWindow+1 || destination.handles[window] ||
       destination.written[destination.currentWindow*peerSegmentTiles]!=peerTileRowsReady)continue;
    const auto reclaimed=w.allocator->reclaimedFrames();
    const auto consumer=group->readers[0];
    const auto bytes=peerInputBytes/peerSegments;
    const auto windowPages=bytes/w.allocator->allocationPageBytes();
    // A failed speculative scan occupies the same allocator that producers need.
    // Retry on a different ready producer or a window's worth of reclamation.
    if(destination.earlyWindowProducer==producer &&
       reclaimed-destination.earlyWindowReclaimedFrames<windowPages)continue;
    const auto tilesRead=destination.finalReads[destination.currentWindow];
    // The first ready producer needs storage now. An active consumer brings
    // the next window closer as it completes reads from the current one.
    const auto delay=destination.dispatched?64*(peerSegmentTiles-tilesRead):0;
    offerPrefillLookahead(&offers,worker,PrefillLookaheadKind::Activation,consumer,
        delay,bytes/256,bytes,[this,worker,producer,window,reclaimed,group,consumer,bytes]{
     auto& target=group->destinations[0];
     target.earlyWindowProducer=producer;
     target.earlyWindowReclaimedFrames=reclaimed;
     const auto& workerState=*workers[worker];
     const auto frontier=workerState.busy?workerState.task[39]:producer-1;
     auto progress=followingWorkspace(worker,std::min(frontier,producer-1),true);
     if(deferWindowC && !group->workspace[0].c && !target.dispatched){
      const auto& down=tasks[consumer];
      progress.push_back({((down[8]+63)/64)*down[7]*256,Manager::Use::Accumulator});
     }
     std::vector<uint64_t> handles;
     uint64_t grant=cycle;
     const auto result=reserveTask(worker,producer,"peer_a_tile_lookahead",
         {{bytes,Manager::Use::Output}},1,1,handles,grant,progress);
     if(result!=Manager::ReserveResult::Granted)return false;
     target.handles[window]=handles.front();
     target.nextWindowGrant=grant;
     std::printf("[PREFILL_TILE_WINDOW] worker=%u producer=%llu consumer=%llu window=%zu cycle=%llu grant=%llu remaining_prerequisites=%zu\n",
         worker,(unsigned long long)producer,(unsigned long long)consumer,window,
         (unsigned long long)cycle,(unsigned long long)grant,group->pendingPrerequisites);
     return true;
    });
    break;
   }
  }
 }

 bool peerWindowWritable(PeerActivation& group,uint64_t producer,uint32_t worker) {
  using Manager=LTCMManager;
  auto& destination=group.destinations[0];
  const auto& task=tasks[producer];
  const auto kt=(task[6]-tasks[group.readers[0]][4])%task[14]/128;
  const auto window=peerTileSegment(destination,kt);
  if(window==destination.currentWindow)return true;
  if(window!=destination.currentWindow+1)return false;
  // Upstream GEMMs still need the allocator while their SwiGLU outputs wait
  // for the following window. Defer lookahead until those prerequisites
  // retire, then let the live window advance if the optional request fails.
  const auto reclaimed=workers[worker]->allocator->reclaimedFrames();
  const bool capacityChanged=retryDownWindow && reclaimed!=destination.lastWindowReclaimedFrames;
  if(!destination.handles[window] && !group.pendingPrerequisites &&
     (destination.lastWindowAttempt!=window || capacityChanged)){
   if(consumerAdmission && !destination.dispatched)return false;
   destination.lastWindowAttempt=window;
   destination.lastWindowReclaimedFrames=reclaimed;
   std::vector<uint64_t> handles;
   uint64_t grant=cycle;
   bool retiresBeforeFollowing=false;
   if(consumerAdmission){
    // The optional window is consumed within the active primary task.
    // If a second buffer does not fit, the current window is recycled.
    const auto& w=*workers[worker];
    const auto available=w.allocator->available();
    const auto page=w.allocator->allocationPageBytes();
    const auto dma=w.network->demandLandingHeadroom();
    if(available.pages<(peerInputBytes/peerSegments+dma*LTCMManager::pageBytes)/page ||
       available.entries<1+dma){
     if(destination.lastBudgetDeferredWindow!=window){
      destination.lastBudgetDeferredWindow=window;
      ++peerWindowBudgetDeferrals;
     }
     return false;
    }
    retiresBeforeFollowing=true;
   }
   const auto progress=retiresBeforeFollowing?std::vector<Manager::Request>{}:
                                            followingWorkspace(worker,group.readers[0]);
   const auto result=reserveTask(worker,producer,"peer_a_lookahead",
       {{peerInputBytes/peerSegments,Manager::Use::Output}},1,1,handles,grant,progress,
       Manager::Progress::Check,retiresBeforeFollowing);
   if(result==LTCMManager::ReserveResult::Granted){
    destination.handles[window]=handles.front();
    destination.nextWindowGrant=grant;
   }
  }
  return destination.handles[window] && cycle>=destination.nextWindowGrant;
 }

 void advancePeerInput(uint32_t worker,PeerDestination& destination,size_t window) {
  auto& allocator=*workers[worker]->allocator;
  const auto handle=destination.handles[window];
  require(destination.currentWindow==window,"invalid Prefill A window advance");
  const auto next=window+1;
  const bool recycle=next<peerSegments && !destination.handles[next];
  if(recycle)destination.handles[next]=handle;
  else allocator.close(handle);
  destination.closeCycles[window]=cycle;
  destination.currentWindow=next;
  std::printf("[PREFILL_A_WINDOW] worker=%u window=%zu cycle=%llu recycled=%u\n",
              worker,window,(unsigned long long)cycle,recycle?1:0);
 }

 void peerChunkWritten(uint64_t id,unsigned side,unsigned chunk) {
  if(!streamPeerDown && timeline.empty())return;
  auto& group=*peerGroup(peerByProducer,id);
  const auto& task=tasks[id];
  const uint64_t offset=task[6]-tasks[group.readers[0]][4];
  const auto kt=offset%task[14]/128+chunk;
  const auto row=offset/task[14]/peerPieceRows;
  auto& destination=group.destinations[side];
  const auto bit=1u<<row;
  require(!(destination.written[kt]&bit),"duplicate peer tile write ACK");
  destination.written[kt]|=bit;
  if(destination.written[kt]==peerTileRowsReady){
   destination.tileWriteAck[kt]=cycle;
   if(streamPeerDown && kt==0)enqueuePeerDown(group);
  }
 }

 void pumpPeerActivation(uint64_t id) {
  auto& group=*peerGroup(peerByProducer,id);
  auto& transfer=peerTransfers.at(id);
  const auto source=tasks[id][1];
  const auto side=peerSide(group,source);
  const bool sameWorker=group.readerCount==1;
  const auto destination=sameWorker?source:tasks[group.readers[1-side]][1];
  const unsigned credits=sameWorker?1:4;
  while(transfer.issued<peerChunks && transfer.issued-__builtin_popcount(transfer.acked)<credits){
   const auto chunk=transfer.issued++;
   const auto address=peerChunkAddress(group,side,id,chunk);
   Bytes data(peerChunkBytes);
   for(size_t row=0;row<peerPieceRows;++row)
    std::copy_n(transfer.data.begin()+row*peerPieceCols*2+chunk*128,128,data.begin()+row*128);
   localWrite(source,address,data,[this,id,side,chunk,address,source,destination,sameWorker]{
    peerChunkWritten(id,side,chunk);
    auto& handoff=*peerGroup(peerByProducer,id);
    if(!handoff.firstRead)handoff.firstRead=cycle;
    if(sameWorker){
     completePeerChunk(handoff,id,chunk);
     return;
    }
    localRead(source,address,peerChunkBytes,[this,id,chunk,source,destination](const Bytes& bytes){
     auto& observed=peerTransfers.at(id).data;
     for(size_t row=0;row<peerPieceRows;++row)
      std::copy_n(bytes.begin()+row*128,128,observed.begin()+row*peerPieceCols*2+chunk*128);
     ControlTransportMessage message;
     message.kind=ControlTransportMessageKind::HybridActivationData;
     message.jobId=id;
     message.tag=chunk;
     message.ownerCore=source;
     message.workerCore=destination;
     message.tensorPayload=bytes;
     require(workers[source]->ltcm->sendControlMessage(destination,message),"peer activation send failed");
    });
   });
  }
 }

 void writePeerActivation(uint32_t worker,uint64_t id,Bytes bytes,Memory::Done complete) {
  require(tasks[id][1]==worker && bytes.size()==peerPieceRows*peerPieceCols*2,
          "invalid peer activation payload");
  require(peerTransfers.emplace(id,PeerTransfer{std::move(bytes),std::move(complete)}).second,
          "duplicate peer activation transfer");
  pumpPeerActivation(id);
 }

 void receivePeerActivation(uint32_t receiver,const ControlTransportMessage& message) {
  const auto id=message.jobId;
  auto* group=peerGroup(peerByProducer,id);
  require(group && group->state==PeerActivation::Local && message.tag<peerChunks,
          "invalid peer activation message");
  auto& transfer=peerTransfers.at(id);
  const auto source=tasks[id][1];
  const auto side=peerSide(*group,source);
  const auto destination=tasks[group->readers[1-side]][1];
  const auto bit=1u<<message.tag;
  require(source==message.ownerCore && destination==message.workerCore,"wrong peer activation endpoints");
  if(message.kind==ControlTransportMessageKind::HybridActivationData){
   require(receiver==destination && message.tensorPayload.size()==peerChunkBytes &&
           !(transfer.received&bit),"invalid peer activation data");
   transfer.received|=bit;
   const auto address=peerChunkAddress(*group,1-side,id,message.tag);
   localWrite(receiver,address,message.tensorPayload,[this,id,side,source,destination,chunk=message.tag]{
    peerChunkWritten(id,1-side,chunk);
    ControlTransportMessage ack;
    ack.kind=ControlTransportMessageKind::HybridActivationAck;
    ack.jobId=id;
    ack.tag=chunk;
    ack.ownerCore=source;
    ack.workerCore=destination;
    require(workers[destination]->ltcm->sendControlMessage(source,ack),"peer activation ACK send failed");
   });
   return;
  }
  require(receiver==source && message.tensorPayload.empty() && (transfer.received&bit) &&
          !(transfer.acked&bit),"invalid peer activation ACK");
  completePeerChunk(*group,id,message.tag);
 }

 void completePeerChunk(PeerActivation& group,uint64_t id,unsigned chunk) {
  auto& transfer=peerTransfers.at(id);
  transfer.acked|=1u<<chunk;
  group.transferBytes+=peerChunkBytes;
  group.lastAck=lastProgress=cycle;
  if(transfer.acked!=((1u<<peerChunks)-1)){
   pumpPeerActivation(id);
   return;
  }
  const auto& task=tasks[id];
  const std::array<uint64_t,6> header{task[6],task[7],task[8],task[14],task[15],2};
  residentEvidence.write(reinterpret_cast<const char*>(header.data()),sizeof(header));
  residentEvidence.write(reinterpret_cast<const char*>(transfer.data.data()),transfer.data.size());
  residentEvidence.flush();
  residentWriteBytes+=transfer.data.size();
  auto complete=std::move(transfer.complete);
  peerTransfers.erase(id);
  complete();
 }

 bool reserveConsumerWindow(uint32_t worker,uint64_t producer,size_t index,TaskStorage& storage) {
  using Manager=LTCMManager;
  using Result=Manager::ReserveResult;
  auto& window=consumerWindows[index];
  if(window.state==ConsumerWindow::Pending){
   const auto workspace=gemmWorkspace(worker,tasks[window.reader],window.reader,false);
   std::vector<Manager::Request> requests{{window.bytes,Manager::Use::Output}};
   auto& allocator=*workers[worker]->allocator;
   const auto pageBytes=allocator.allocationPageBytes();
   size_t pages=(window.bytes+pageBytes-1)/pageBytes;
   for(const auto& binding:workspace){
    requests.push_back(binding.second);
    pages+=(binding.second.bytes+pageBytes-1)/pageBytes;
   }
   // An intervening GEMM must be able to launch while this input is filled.
   auto progress=followingWorkspace(worker,producer);
   const auto& frontier=attentionGemmFrontier[worker];
   const auto next=std::upper_bound(frontier.begin(),frontier.end(),producer);
   if(next==frontier.end() || *next>=window.reader)progress.clear();
   for(const auto& request:progress)pages+=(request.bytes+pageBytes-1)/pageBytes;
   std::vector<uint64_t> handles;
   uint64_t grant=cycle;
   const auto result=pages<Manager::capacity/pageBytes?
       reserveTask(worker,producer,"consumer_window",requests,1,1,handles,grant,progress):
       Result::Pages;
   if(result==Result::Busy)return false;
   if(result!=Result::Granted){
    if(window.firstDenied==UINT64_MAX)window.firstDenied=cycle;
    if(cycle-window.firstDenied<64 && allocator.hasReclaimableObject())return false;
    window.state=ConsumerWindow::HBM;
    for(const auto& [outputIndex,offset]:window.placements){
     residency.erase(dynamicOutputs[outputIndex].record);
     ++dynamicFallbacks;
    }
   }else{
    window.state=ConsumerWindow::Local;
    window.granted=grant;
    window.handle=handles.front();
    window.workspace.task=window.reader;
    window.workspace.grant=grant;
    for(size_t j=0;j<workspace.size();++j)window.workspace.*workspace[j].first=handles[j+1];
    requiredReaders[window.reader]=true;
    for(const auto& [outputIndex,offset]:window.placements){
     auto& output=dynamicOutputs[outputIndex];
     output.required=output.allocated=true;
     output.record->second.local=window.handle+offset;
    }
   }
  }
  require(window.state!=ConsumerWindow::Closed,"consumer window producer after retirement");
  storage.task=producer;
  storage.grant=std::max(cycle,window.granted);
  return storage.grant<=cycle;
 }

 std::vector<WorkspaceBinding> projectionWorkspace(uint32_t worker,const ProjectionGroup& group) const {
  auto workspace=gemmWorkspace(worker,tasks[group.readers.front()],group.readers.front(),false);
  for(auto id:group.readers){
   for(const auto& item:gemmWorkspace(worker,tasks[id],id,false)){
    auto found=std::find_if(workspace.begin(),workspace.end(),
        [&](const auto& current){return current.first==item.first;});
    if(found==workspace.end())workspace.push_back(item);
    else found->second.bytes=std::max(found->second.bytes,item.second.bytes);
   }
  }
  return workspace;
 }

 bool reserveProjectionGroup(uint32_t worker,uint64_t id,ProjectionGroup& group,TaskStorage& storage) {
  using Result=LTCMManager::ReserveResult;
  if(group.state==ProjectionGroup::Pending){
   std::vector<LTCMManager::Request> requests,progress;
   std::vector<std::pair<size_t,size_t>> placements;
   std::map<ResidentGroup*,size_t> groupedRequests;
   for(auto producer:group.producers){
    const auto& output=dynamicOutputs[dynamicByProducer[producer].front()];
    if(auto* shared=residentGroupFor(producer)){
     auto [it,inserted]=groupedRequests.try_emplace(shared,requests.size());
     if(!inserted){
      auto& request=requests[it->second];
      placements.emplace_back(it->second,request.bytes);
      request.bytes+=output.record->second.size();
      continue;
     }
    }
    placements.emplace_back(requests.size(),0);
    requests.push_back({output.record->second.size(),LTCMManager::Use::Output});
   }
   for(const auto& item:projectionWorkspace(worker,group))progress.push_back(item.second);
   std::vector<uint64_t> handles;
   uint64_t grant=cycle;
   const auto result=reserveTask(worker,id,"projection_group",requests,1,1,handles,grant,
                                 progress,LTCMManager::Progress::Protect);
   if(result==Result::Busy)return false;
   group.state=result==Result::Granted?ProjectionGroup::Local:ProjectionGroup::HBM;
   group.grant=grant;
   for(size_t j=0;j<group.producers.size();++j){
    auto& output=dynamicOutputs[dynamicByProducer[group.producers[j]].front()];
    output.allocated=group.state==ProjectionGroup::Local;
    if(output.allocated){
     const auto [index,offset]=placements[j];
     output.record->second.local=handles[index]+offset;
     if(auto* shared=residentGroupFor(group.producers[j]))
      bindGroupedOutput(output,*shared,output.record->second.local);
    }
    else {residency.erase(output.record);++dynamicFallbacks;}
   }
  }
  storage.task=id;
  storage.grant=group.grant;
  return storage.grant<=cycle;
 }

 bool reserveProjectionWorkspace(uint32_t worker,uint64_t id,ProjectionGroup& group,
                                 TaskStorage& storage) {
  if(group.workspace.task==UINT64_MAX){
   const auto bindings=projectionWorkspace(worker,group);
   std::vector<LTCMManager::Request> requests;
   for(const auto& item:bindings)requests.push_back(item.second);
   std::vector<uint64_t> handles;
   uint64_t grant=cycle;
   if(reserveTask(worker,id,"projection_workspace",requests,0,0,handles,grant,{},
                  LTCMManager::Progress::Claim)!=
       LTCMManager::ReserveResult::Granted)return false;
   for(size_t j=0;j<bindings.size();++j)group.workspace.*bindings[j].first=handles[j];
   group.workspace.task=id;
   group.workspace.grant=grant;
  }
  if(group.workspace.grant>cycle)return false;
  storage=group.workspace;
  storage.task=id;
  // Only expose the cohort view to a GEMM that is the cohort's leader.
  const auto peers=sharedPeers.find(id);
  if(peers==sharedPeers.end() || worker%peers->second.size()!=0)storage.cohort=0;
  return storage.grant<=cycle;
 }

 bool retryFfn(FfnGroup& group,const LTCMManager& allocator,LTCMManager::ReserveResult result) {
  using Result=LTCMManager::ReserveResult;
  if(result==Result::Busy)return true;
  if(result==Result::Directory)++ffnDirectoryRejects;
  else if(result==Result::Pages)++ffnPageRejects;
  else if(result==Result::Segments)++ffnSegmentRejects;
  constexpr uint64_t retryWindow=64;
  if(group.firstBlocked==UINT64_MAX)group.firstBlocked=cycle;
  if(cycle-group.firstBlocked>=retryWindow || !allocator.hasReclaimableObject())return false;
  ++ffnJointRetries;
  return true;
 }

 void loadAttentionContinuations(const std::string& path) {
  std::ifstream input(path,std::ios::binary);
  if(!input){require(!attentionHeadroom,"missing Attention continuation metadata");return;}
  require(readReuseWord(input)==1,"bad Attention continuation version");
  const auto count=readReuseWord(input);
  require(count<=tasks.size(),"invalid Attention continuation count");
  attentionByProducer.assign(tasks.size(),SIZE_MAX);
  attentionByConsumer.assign(tasks.size(),SIZE_MAX);
  for(uint64_t i=0;i<count;++i){
   const auto producer=readReuseWord(input), consumer=readReuseWord(input);
   require(producer<consumer && consumer<tasks.size() &&
       attentionByProducer[producer]==SIZE_MAX && attentionByConsumer[consumer]==SIZE_MAX &&
       dynamicByProducer[producer].size()==1,"invalid Attention continuation pair");
   const auto& from=tasks[producer];
   const auto& to=tasks[consumer];
   const auto index=dynamicByProducer[producer].front();
   const auto& output=dynamicOutputs[index];
   const auto& inputs=dynamicConsumers[consumer];
   require(from[1]==to[1] && from[2]==0 && to[2]==0 && from[3]==2 && from[16]==3 &&
       to[3]==2 && to[16]==4 && output.readers==1 && from[6]==to[4] &&
       std::find(inputs.begin(),inputs.end(),index)!=inputs.end(),"invalid Attention state reader");
   attentionByProducer[producer]=attentionByConsumer[consumer]=attentionContinuations.size();
   attentionContinuations.push_back({producer,consumer});
  }
  require(input.peek()==std::ifstream::traits_type::eof(),"trailing Attention continuation records");
 }

 auto* attentionFor(const std::vector<size_t>& byTask,uint64_t id) {
  if(byTask.empty() || id>=byTask.size() || byTask[id]==SIZE_MAX)
   return static_cast<AttentionContinuation*>(nullptr);
  return &attentionContinuations[byTask[id]];
 }

 LTCMManager::ReserveResult reserveTask(uint32_t worker,uint64_t id,const char* path,
     std::vector<LTCMManager::Request> requests,size_t pages,size_t entries,
     std::vector<uint64_t>& handles,uint64_t& grant,
     const std::vector<LTCMManager::Request>& progress={},
     LTCMManager::Progress mode=LTCMManager::Progress::Check,bool retiresBeforeFollowing=false) {
  auto& w=*workers[worker];
  auto& allocator=*w.allocator;
  const bool unified=demandAdmission && (demandFfn || std::strcmp(path,"ffn_joint")!=0);
  std::vector<LTCMManager::Request> nextWorkspace;
  const bool auxiliary=std::strcmp(path,"kv")==0 || std::strcmp(path,"logits_prefetch")==0;
  const bool consumerWindow=std::strcmp(path,"consumer_window")==0;
  const bool mandatory=std::strcmp(path,"workspace")==0 || std::strcmp(path,"peer_window_c")==0 ||
                       mode==LTCMManager::Progress::Claim;
  if(consumerAdmission && mode==LTCMManager::Progress::Protect &&
     allocator.available().progressPending)return LTCMManager::ReserveResult::Directory;
  if(consumerWindow){
   pages=entries=std::max<size_t>(1,w.network->demandLandingHeadroom());
  }else if(unified){
   pages=entries=mode==LTCMManager::Progress::Claim?0:w.network->demandLandingHeadroom();
   if(mandatory)pages=entries=std::min<size_t>(entries,1);
   if(!mandatory && progress.empty() && !retiresBeforeFollowing){
    const bool creditHandoff=creditRetainedWorkspace &&
        (std::strcmp(path,"ffn_joint")==0 || std::strcmp(path,"outputs")==0) &&
        tasks[id][3]==1 && (w.retainedA || std::any_of(requests.begin(),requests.end(),
          [](const auto& request){return request.use==LTCMManager::Use::Activation;}));
    nextWorkspace=followingWorkspace(worker,id,false,creditHandoff,
                                      consumerAdmission && creditHandoff?&requests:nullptr);
   }
  }
  const auto& guarded=nextWorkspace.empty()?progress:nextWorkspace;
  if(consumerAdmission && std::strcmp(path,"peer_activation")==0 &&
     mode==LTCMManager::Progress::Protect)pages=entries=std::max<size_t>(1,pages);
  const auto available=consumerAdmission?allocator.available():LTCMManager::Available{};
  const auto retryPages=mode==LTCMManager::Progress::Claim?available.borrowablePages:available.pages;
  if(consumerAdmission && mandatory && w.workspaceWaitTask==id){
   using Result=LTCMManager::ReserveResult;
   if((w.workspaceDenial==Result::Pages && retryPages<=w.lastDeniedPages) ||
      (w.workspaceDenial==Result::Directory && available.entries<=w.lastDeniedEntries) ||
      (w.workspaceDenial==Result::Segments && available.pages<=w.lastDeniedPages))
    return Result::Busy;
  }
  // A local prerequisite retires before the protected consumer can claim C.
  // Only its private scratch may use the protected frames.
  if(available.borrowablePages && mode==LTCMManager::Progress::Check &&
     w.protectedConsumer!=UINT64_MAX && tasks[id][1]==worker && tasks[id][3]==1 &&
     !peerDownPrerequisiteGroups.empty() && std::binary_search(peerDownPrerequisiteGroups[id].begin(),
         peerDownPrerequisiteGroups[id].end(),peerByReader[w.protectedConsumer]) &&
     (mandatory || std::strcmp(path,"ffn_joint")==0 || std::strcmp(path,"outputs")==0)){
   using Use=LTCMManager::Use;
   const auto page=allocator.allocationPageBytes();
   const auto countPages=[page](size_t bytes){return (bytes+page-1)/page;};
   auto required=countPages(std::max<size_t>(1,pages)*LTCMManager::pageBytes);
   for(const auto& request:requests)required+=countPages(request.bytes);
   for(const auto& request:guarded)required+=countPages(request.bytes);
   auto borrowable=available.borrowablePages;
   for(auto& request:requests){
    if(required<=available.pages)break;
    const auto frames=countPages(request.bytes);
    if(frames>borrowable || request.extendHandle || (request.use!=Use::Weight &&
       request.use!=Use::Accumulator && request.use!=Use::Cohort))continue;
    request.borrow=true;
    borrowable-=frames;
    required-=frames;
   }
  }
  const auto result=allocator.reserveDetailed(requests,pages,entries,handles,grant,guarded,mode);
  if(consumerAdmission && mandatory &&
     (w.workspaceWaitTask==UINT64_MAX || w.workspaceWaitTask==id)){
   w.workspaceDenial=result;
   w.lastDeniedPages=retryPages;
   w.lastDeniedEntries=available.entries;
  }
  if(mandatory && result!=LTCMManager::ReserveResult::Granted &&
     result!=LTCMManager::ReserveResult::Busy)w.network->releaseIdleLandings();
  if(!timeline.empty()){
   using Result=LTCMManager::ReserveResult;
   static constexpr const char* resultNames[]={"granted","busy","directory","pages","segments"};
   if(result==Result::Granted && !auxiliary)timeline[id].grant=grant;
   if(!requests.empty()){
    admissionTimeline<<"reserve,"<<cycle<<','<<worker<<','<<id<<','<<path<<','
        <<resultNames[static_cast<unsigned>(result)]<<','<<pages<<','<<entries<<','<<grant<<',';
    const char* separator="";
    for(const auto& request:requests){
     admissionTimeline<<separator<<(static_cast<unsigned>(request.use)+(request.borrow?8:0))<<':'<<request.bytes;
     separator="|";
    }
    admissionTimeline<<',';
    separator="";
    for(auto handle:handles){admissionTimeline<<separator<<handle;separator="|";}
    admissionTimeline<<',';
    allocator.directorySnapshot(admissionTimeline);
    admissionTimeline<<",,,";
    separator="";
    for(const auto& request:guarded){
     admissionTimeline<<separator<<static_cast<unsigned>(request.use)<<':'<<request.bytes;
     separator="|";
    }
    admissionTimeline<<',';
    if(result==Result::Directory){
     static constexpr const char* reasons[]={"physical","workspace","headroom"};
     const auto limit=allocator.directoryLimit();
     admissionTimeline<<(unified && limit==LTCMManager::DirectoryLimit::Headroom?
         "dma":reasons[static_cast<unsigned>(limit)]);
    }
    admissionTimeline<<'\n';
   }
  }
  return result;
 }

 void satisfySuccessors(uint64_t id,const char* failure) {
  for(auto child:successors[id]){
   require(remainingDeps[child],failure);
   --remainingDeps[child];
   if(delayedExchanges && remainingDeps[child]<=1)
    for(const auto& [index,side]:exchangeByReader[child])offerDeferredReplica(index,side);
   if(remainingDeps[child] || tasks[child][3]==7)continue;
   if(!timeline.empty()){
    timeline[child].ready=cycle;
    timeline[child].lastDependency=id;
   }
   const auto* group=streamPeerDown?peerGroup(peerByReader,child):nullptr;
   if((gemmInputTiles.empty() || !gemmInputTiles[child].dispatched) &&
      (!group || !group->destinations[peerSide(*group,tasks[child][1])].dispatched))
    ready[tasks[child][1]].insert(child);
  }
  completeGemmInputDependency(id,normPublishedTiles.empty()?0:normPublishedTiles[id]);
  if(streamPeerDown)for(auto index:peerDownPrerequisiteGroups[id]){
   auto& group=peerActivations[index];
   require(group.pendingPrerequisites>0,"peer Down prerequisite underflow");
   if(!--group.pendingPrerequisites)enqueuePeerDown(group);
  }
  if(delayedExchanges)offerDeferredOutputs(id);
 }

 void recordRetire(const Task& t,uint64_t submitted,uint64_t start,uint64_t end) {
  if(estimateExchangeWindow)
   updateExchangeCycles(exchangeTaskCycles[exchangeTaskClass(t)],cycle-submitted);
  if(t[2]==0 && (timedPrefillWeight || timedPrefillKV))
   updateExchangeCycles(prefillTaskDurations[prefillTaskShape(t)],cycle-submitted);
  if(timeline.empty())return;
  const auto id=t[39];
  const auto& entry=timeline[id];
  taskTimeline<<id<<','<<t[1]<<','<<t[2]<<','<<t[3]<<','<<t[16]<<','<<t[6]<<','
      <<entry.ready<<','<<entry.lastDependency<<','<<entry.grant<<','<<submitted<<','
      <<start<<','<<entry.firstRead<<','<<entry.firstAck<<','<<end<<','<<cycle<<','
      <<entry.laneDenials<<','<<entry.cohortDenials<<','<<entry.busyDenials<<'\n';
 }

 void loadAttentionPartners() {
  attentionPartner.assign(tasks.size(),UINT64_MAX);
  attentionPairGrant.assign(tasks.size(),0);
  for(size_t consumer=0;consumer<tasks.size();++consumer){
   const auto& task=tasks[consumer];
   if(task[2]!=0 || task[3]!=2 || task[16]!=3)continue;
   uint64_t pv=UINT64_MAX,old=UINT64_MAX;
   for(auto index:dynamicConsumers[consumer]){
    const auto producer=dynamicOutputs[index].record->second.task;
    const auto& from=tasks[producer];
    if(dynamicByProducer[producer].size()!=1 || attentionOutputReaders[index].size()!=1)continue;
    if(from[3]==1 && from[16]==2)pv=producer;
    if(from[3]==2 && from[16]==4)old=producer;
   }
   if(pv!=UINT64_MAX && old!=UINT64_MAX){
    attentionPartner[pv]=old;
    attentionPartner[old]=pv;
   }
  }
 }

 std::vector<LTCMManager::Request> followingWorkspace(uint32_t worker,uint64_t id,
                                                      bool countRetainedInput=false,
                                                      bool creditHandoff=false,
                                                      const std::vector<LTCMManager::Request>* retiring=nullptr) const {
  std::vector<LTCMManager::Request> next;
  const auto& front=attentionGemmFrontier[worker];
  auto candidate=std::upper_bound(front.begin(),front.end(),id);
  while(candidate!=front.end() && taskFinished[*candidate])++candidate;
  if(candidate!=front.end()){
   if(windowResidency && requiredReaders[*candidate])return next;
   // A projection group already holds its next reader's workspace.
   if(!projectionByReader.empty() && projectionByReader[*candidate]!=SIZE_MAX &&
       projectionGroups[projectionByReader[*candidate]].state==ProjectionGroup::Local)return next;
   const auto& task=tasks[*candidate];
   const auto& w=*workers[worker];
   if(consumerAdmission && w.primaryStorage.task==*candidate)return next;
   const auto* peer=consumerAdmission && !peerByReader.empty() && peerByReader[*candidate]!=SIZE_MAX?
                    &peerActivations[peerByReader[*candidate]]:nullptr;
   if(peer && peer->state==PeerActivation::Local){
    const auto side=peerSide(*peer,worker);
    if(deferWindowC && peer->destinations[side].windowed && !peer->workspace[side].c &&
       w.protectedConsumer!=*candidate)
     next.push_back({((task[8]+63)/64)*task[7]*256,LTCMManager::Use::Accumulator});
    return next;
   }
   const std::array<uint64_t,5> key{task[4],task[7],task[9],task[10],task[11]};
   const bool retaining=w.retainedA && w.inputCacheValid;
   const bool loading=w.busy && w.primaryStorage.a && cacheablePrefillInput(w.task,w.task[39]);
   const bool reuse=countRetainedInput && (retaining || loading) && w.inputCacheTracking &&
       cacheablePrefillInput(task,*candidate) && key==w.inputCacheKey;
   const auto& current=tasks[id];
   // A planned handoff joins adjacent primary GEMMs with the same read-only
   // input. The current reservation either supplies A or already owns it.
   const bool handoff=creditHandoff && !graphInputReuse.empty() &&
       (graphInputReuse[id]&2) && (graphInputReuse[*candidate]&1) &&
       key==std::array<uint64_t,5>{current[4],current[7],current[9],current[10],current[11]};
   for(const auto& [member,request]:gemmWorkspace(worker,task,*candidate,reuse || handoff)){
    // The two primary GEMMs run serially on this worker. Non-retained
    // scratch from the first is closed before the handoff can reserve.
    if(handoff && retiring && member!=&TaskStorage::a &&
       std::any_of(retiring->begin(),retiring->end(),[&](const auto& current){
        return current.use==request.use && current.bytes>=request.bytes;
       }))continue;
    next.push_back(request);
   }
  }
  return next;
 }

 static bool attentionHandoff(const Task& task) {
  return task[2]==0 && ((task[3]==1 && (task[16]==1 || task[16]==2)) ||
         task[3]==4 || (task[3]==2 && task[16]==3));
 }

 // The producer itself is still missing while admission is being decided.
 std::pair<size_t,uint64_t> handoffPriority(uint64_t id) const {
  size_t missing=SIZE_MAX;
  uint64_t bytes=0;
  for(auto index:dynamicByProducer[id]){
   const auto& readers=attentionOutputReaders[index];
   for(auto reader:readers)missing=std::min(missing,size_t(remainingDeps[reader]));
   bytes+=dynamicOutputs[index].record->second.size()*(1+readers.size());
  }
  return {missing,UINT64_MAX-bytes};
 }

 std::vector<LTCMManager::Request> attentionProgress(uint32_t worker,uint64_t id,
                                                     size_t scoreScratch) const {
  using Use=LTCMManager::Use;
  auto progress=followingWorkspace(worker,id);
  if(scoreScratch)progress.push_back({scoreScratch,Use::Score});
  // A long-lived cross-tile output may share the directory with work from
  // another query on this worker. Keep space for the best runnable handoff.
  if(tasks[id][3]==2 && tasks[id][16]==3){
   auto best=UINT64_MAX;
   const auto currentPriority=handoffPriority(id);
   for(uint64_t candidate:ready[worker]){
    const auto& task=tasks[candidate];
    if(candidate==id || task[3]==2 || !attentionHandoff(task) ||
        dynamicByProducer[candidate].empty() || dynamicFallbackTasks.count(candidate) ||
        (secondary(task)?workers[worker]->secondaryStorage:workers[worker]->primaryStorage).task==candidate)continue;
    const auto priority=handoffPriority(candidate);
    if(priority.first>1 || priority>currentPriority)continue;
    if(best==UINT64_MAX || priority<handoffPriority(best))best=candidate;
   }
   if(best!=UINT64_MAX)
    for(auto index:dynamicByProducer[best])
     progress.push_back({dynamicOutputs[index].record->second.size(),Use::Output});
  }
  return progress;
 }

 bool reserveDynamic(uint32_t worker,const Task& t,uint64_t id) {
  auto& w=*workers[worker];
  auto& storage=storageFor(worker,t);
  if(storage.task!=UINT64_MAX)return storage.task==id && storage.grant<=cycle;
  auto& allocator=*w.allocator;
  auto* attention=attentionFor(attentionByProducer,id);
  if(!allocator.canReserve()){
   if(!timeline.empty())++timeline[id].busyDenials;
   if(attention && !dynamicFallbackTasks.count(id))++attention->busy;
   return false;
  }
  if(auto* group=peerGroup(peerByProducer,id)){
   if(!admitPeerActivation(*group,id))return false;
   if(group->readerCount==1 && group->state==PeerActivation::Local){
    if(group->destinations[0].windowed && !peerWindowWritable(*group,id,worker))return false;
    storage.task=id;
    storage.grant=group->grant;
    return true;
   }
  }
  if(auto* exchange=exchangeFor(id);exchange && !admitExchange(*exchange,id))return false;
  using Use=LTCMManager::Use;
  std::vector<LTCMManager::Request> requests;
  std::vector<uint64_t*> bindings;
  auto add=[&](uint64_t& handle,size_t bytes,Use use) {
   requests.push_back({bytes,use});
   bindings.push_back(&handle);
  };
  if(!projectionByProducer.empty() && projectionByProducer[id]!=SIZE_MAX)
   return reserveProjectionGroup(worker,id,projectionGroups[projectionByProducer[id]],storage);
  if(windowResidency && windowByProducer[id]!=SIZE_MAX)
   return reserveConsumerWindow(worker,id,windowByProducer[id],storage);
  if(auto* group=peerGroup(peerByReader,id);group && group->state==PeerActivation::Local){
   closeRetained(w);
   const auto side=peerSide(*group,worker);
   auto& workspace=group->workspace[side];
   if(deferWindowC && group->destinations[side].windowed && !workspace.c){
    std::vector<uint64_t> handles;
    uint64_t grant=cycle;
    const size_t bytes=((t[8]+63)/64-group->destinations[side].privateCTiles)*t[7]*256;
    const auto mode=w.protectedConsumer==id?LTCMManager::Progress::Claim:LTCMManager::Progress::Check;
    const auto result=reserveTask(worker,id,"peer_window_c",{{bytes,Use::Accumulator}},
                                  1,1,handles,grant,{},mode);
    if(result!=LTCMManager::ReserveResult::Granted){
     if(w.workspaceWaitTask==UINT64_MAX)w.workspaceWaitTask=id;
     for(auto& slot:kvSlots[worker])if(slot.valid && !slot.loading && !slot.users){
      closeKV(worker,slot);
      break;
     }
     return false;
    }
    if(mode==LTCMManager::Progress::Claim)w.protectedConsumer=UINT64_MAX;
    workspace.c=handles.front();
    workspace.grant=std::max(workspace.grant,grant);
    if(w.workspaceWaitTask==id)w.workspaceWaitTask=UINT64_MAX;
    return false;
   }
   storage=workspace;
   return reserveProjectionOutput(worker,id,storage);
  }
  if(t[3]==1){
   const std::array<uint64_t,5> key{t[4],t[7],t[9],t[10],t[11]};
   if(w.retainedA && (!w.inputCacheValid || !cacheablePrefillInput(t,id) || key!=w.inputCacheKey)){
    closeRetained(w);w.inputCacheValid=false;
   }
   if(windowResidency && requiredReaders[id]){
    require(!w.retainedA,"unexpected retained A at consumer window launch");
    auto& window=consumerWindows[windowByReader[id]];
    storage=window.workspace;
    return reserveProjectionOutput(worker,id,storage);
   }
   if(!projectionByReader.empty() && projectionByReader[id]!=SIZE_MAX){
    auto& group=projectionGroups[projectionByReader[id]];
    if(group.state==ProjectionGroup::Local){
     if(!graphInputReuse.empty())closeRetained(w);
     if(!reserveProjectionWorkspace(worker,id,group,storage))return false;
     return reserveProjectionOutput(worker,id,storage);
    }
   }
   if(!t[31])storage.a=w.retainedA;
   for(const auto& [member,request]:gemmWorkspace(worker,t,id,storage.a!=0))
    add(storage.*member,request.bytes,request.use);
  }else if(t[3]==4){
   bool direct=false;
   if(t[2]==0&&t[38])for(const auto& r:residentLive[worker])
    direct|=r.address==t[4]&&r.rows==t[7]&&r.cols==t[8]&&r.elem==4;
   if(!direct)add(storage.score,t[7]*t[8]*4,Use::Score);
  }

  const auto& optional=dynamicByProducer[id];
  if(optional.size()==1 && dynamicOutputs[optional.front()].required){
   require(requests.empty(),"required LTCM producer unexpectedly needs a workspace");
   storage.task=id;
   storage.grant=cycle;
   return true;
  }
  FfnGroup* group=nullptr;
  if(!ffnGroupByTask.empty() && ffnGroupByTask[id]!=SIZE_MAX)
   group=&ffnGroups[ffnGroupByTask[id]];
  using Result=LTCMManager::ReserveResult;
  std::vector<uint64_t> handles;
  uint64_t grant=cycle;

  if(jointFfnAdmission && group && id==group->first && !group->jointRejected){
   auto& first=dynamicOutputs[optional.front()];
   auto& second=dynamicOutputs[dynamicByProducer[group->second].front()];
   add(first.record->second.local,first.record->second.size(),Use::Output);
   add(second.record->second.local,second.record->second.size(),Use::Output);
   const auto result=reserveTask(worker,id,"ffn_joint",requests,dynamicHeadroom,dmaHeadroom,handles,grant);
   if(result==Result::Granted){
    for(size_t i=0;i<handles.size();++i)*bindings[i]=handles[i];
    first.allocated=second.allocated=true;
    group->jointGranted=true;
    ++ffnJointGrants;
    storage.task=id;storage.grant=grant;
    return grant<=cycle;
   }
   storage={};
   if(retryFfn(*group,allocator,result))return false;
   group->jointRejected=true;
   ++ffnJointFallbacks;
   return false;
  }

  const bool paired=chainAdmission && attentionPairGrant[id]!=0;
  if(paired && attentionPairGrant[id]>cycle)return false;
  if(chainAdmission && !paired && !attentionAttempted.count(id) &&
     !dynamicFallbackTasks.count(id) && attentionPartner[id]!=UINT64_MAX){
   const auto peer=attentionPartner[id];
   const auto& work=workers[worker]->primaryStorage;
   if(!taskFinished[peer] && remainingDeps[peer]<=1 && work.task!=peer &&
       !dynamicFallbackTasks.count(peer) && !attentionAttempted.count(peer)){
    auto& a=dynamicOutputs[optional.front()];
    auto& b=dynamicOutputs[dynamicByProducer[peer].front()];
    auto pair=requests;
    pair.push_back({a.record->second.size(),Use::Output});
    pair.push_back({b.record->second.size(),Use::Output});
    auto progress=followingWorkspace(worker,std::min(id,peer));
    const auto result=reserveTask(worker,id,"attention_pair",pair,1,1,handles,grant,progress);
    if(result==Result::Granted){
     for(size_t j=0;j<bindings.size();++j)*bindings[j]=handles[j];
     a.record->second.local=handles[requests.size()];
     b.record->second.local=handles.back();
     a.allocated=b.allocated=true;
     attentionPairGrant[id]=attentionPairGrant[peer]=grant;
     storage.task=id;storage.grant=grant;
     return grant<=cycle;
    }
    attentionAttempted.insert(id);
    if(!allocator.canReserve())return false;
   }
   attentionAttempted.insert(id);
  }
  const bool pregranted=paired || (group && group->jointGranted);
  const bool admitOutputs=!optional.empty() && !pregranted && !dynamicFallbackTasks.count(id);
  const bool onlyP=attentionPOnly.count(id);
  auto* sharedOutput=residentGroupFor(id);
  if(admitOutputs){
   for(auto index:optional){
    auto& entry=dynamicOutputs[index];
    if(onlyP && entry.record->second.address!=t[6])continue;
    add(entry.record->second.local,entry.record->second.size(),Use::Output);
   }
   size_t directoryHeadroom=group?dmaHeadroom:24;
   if(attention && attentionHeadroom)directoryHeadroom=attentionDirectoryHeadroom;
   if(attention && attentionDmaCredit){
    const auto live=allocator.liveDmaEntries();
    require(live<=NetworkMemory::slots,"DMA entries exceed the issue window");
    directoryHeadroom=8+NetworkMemory::slots-live;
   }
   const bool handoff=consumerAttention && attentionHandoff(t);
   const auto progress=handoff?attentionProgress(worker,id,t[3]==4?0:t[7]*std::min<uint64_t>(t[8],64)*4):
                               std::vector<LTCMManager::Request>{};
   if(sharedOutput){
    require(optional.size()==1 && !onlyP,"invalid resident group allocation");
    if(sharedOutput->handle)requests.back().extendHandle=sharedOutput->handle;
   }
   const auto result=reserveTask(worker,id,sharedOutput && sharedOutput->handle?
                                 (prefillResidency?"resident_extend":"swiglu_extend"):"outputs",
                                 requests,handoff?1:dynamicHeadroom,
                                 handoff?1:directoryHeadroom,handles,grant,progress);
   if(result!=Result::Granted){
    storage={};
    if(consumerAttention && t[3]==4 && !onlyP && optional.size()>1 &&
        result!=Result::Busy && std::any_of(optional.begin(),optional.end(),[&](auto index){
           return dynamicOutputs[index].record->second.address==t[6];
        })){
     attentionPOnly.insert(id);
     return false;
    }
    if(attention){
     if(result==Result::Directory)++attention->directory;
     if(result==Result::Pages)++attention->pages;
     if(result==Result::Segments)++attention->segments;
     if(result==Result::Busy)++attention->busy;
     if(attention->firstDenied==UINT64_MAX)attention->firstDenied=cycle;
     if(attentionRetry && cycle-attention->firstDenied<attentionRetryCycles &&
         allocator.hasReclaimableObject()){
      ++attention->retries;
      return false;
     }
    }
    dynamicFallbackTasks.insert(id);
    return false;
   }
  }else if(reserveTask(worker,id,"workspace",requests,
            consumerAttention && attentionHandoff(t)?1:dmaHeadroom,
            consumerAttention && attentionHandoff(t)?1:dmaHeadroom,handles,grant)!=Result::Granted){
   if((attentionDmaCredit || demandAdmission) && w.workspaceWaitTask==UINT64_MAX)w.workspaceWaitTask=id;
   for(auto& slot:kvSlots[worker])if(slot.valid&&!slot.loading&&!slot.users){
    closeKV(worker,slot);break;
   }
   storage={};
   return false;
  }
  if(w.workspaceWaitTask==id)w.workspaceWaitTask=UINT64_MAX;
  if(attention){
   attention->local=admitOutputs;
   if(attention->firstDenied!=UINT64_MAX)attention->denialCycles=cycle-attention->firstDenied;
  }
  for(size_t i=0;i<handles.size();++i)*bindings[i]=handles[i];
  if(!pregranted)for(auto index:optional){
   auto& output=dynamicOutputs[index];
   output.allocated=admitOutputs && (!onlyP || output.record->second.address==t[6]);
   if(output.allocated && sharedOutput)bindGroupedOutput(output,*sharedOutput,output.record->second.local);
   if(!output.allocated){
    residency.erase(output.record);
    ++dynamicFallbacks;
   }
  }
  dynamicFallbackTasks.erase(id);
  if(onlyP)attentionPOnly.erase(id);
  storage.task=id;storage.grant=grant;
  return grant<=cycle;
 }
 bool reserveProjectionOutput(uint32_t worker,uint64_t id,TaskStorage& storage) {
  const auto& optional=dynamicByProducer[id];
  if(!optional.empty()){
   std::vector<LTCMManager::Request> requests;
   for(auto index:optional)requests.push_back({dynamicOutputs[index].record->second.size(),LTCMManager::Use::Output});
   auto* shared=residentGroupFor(id);
   if(shared && shared->handle)requests.front().extendHandle=shared->handle;
   uint64_t grant=cycle;
   std::vector<uint64_t> handles;
   const auto result=reserveTask(worker,id,"outputs",requests,dynamicHeadroom,24,handles,grant);
   if(result==LTCMManager::ReserveResult::Busy){storage={};return false;}
   for(size_t j=0;j<optional.size();++j){
    auto& output=dynamicOutputs[optional[j]];
    output.allocated=result==LTCMManager::ReserveResult::Granted;
    if(output.allocated)output.record->second.local=handles[j];
    else {residency.erase(output.record);++dynamicFallbacks;}
    if(output.allocated && shared)bindGroupedOutput(output,*shared,handles[j]);
   }
   storage.grant=std::max(storage.grant,grant);
  }
  require(storage.task==id,"missing reserved consumer workspace");
  return storage.grant<=cycle;
 }

 void completeDynamic(uint32_t i,const Task& t) {
  auto& w=*workers[i];
  auto& storage=storageFor(i,t);
  auto& allocator=*w.allocator;
  require(storage.task==t[39],"missing LTCM task workspace");
  if(!projectionByReader.empty() && projectionByReader[t[39]]!=SIZE_MAX){
   auto& group=projectionGroups[projectionByReader[t[39]]];
   if(group.state==ProjectionGroup::Local){
    require(group.remaining>0,"duplicate LTCM projection completion");
    if(--group.remaining==0){
     if(w.inputCacheHandle==group.workspace.a)w.inputCacheValid=false;
     for(auto handle:{group.workspace.a,group.workspace.b,group.workspace.c,group.workspace.cohort})
      if(handle)allocator.close(handle);
     group.workspace={};
    }
    storage={};
    if(!dynamicWorkerRelease)closeReaders(i,t);
    return;
   }
  }
  if(storage.a){
   if(retainPrefillInput(t)&&w.inputCacheValid)w.retainedA=storage.a;
   else {
    if(w.retainedA==storage.a)w.retainedA=0;
    allocator.close(storage.a);
   }
  }
  for(auto handle:{storage.b,storage.c,storage.score,storage.cohort})if(handle)allocator.close(handle);
  storage={};
  if(!dynamicWorkerRelease)closeReaders(i,t);
 }
 bool movableVector(uint64_t id) const {
  const auto& t=tasks[id];
  return t[2]==0 && t[3]==2 && (t[16]==1 || t[16]==2) &&
         dynamicByProducer[id].empty() && dynamicConsumers[id].empty() &&
         (exchangeByReader.empty() || (exchangeByProducer[id]==SIZE_MAX && exchangeByReader[id].empty()));
 }
 void balanceVectors() {
  if(!dynamicBalance || decodeMode)return;
  for(uint32_t source=0;source<workers.size();++source){
   if(!workers[source]->busy && !asyncSoftmax[source].active)continue;
   if(ready[source].empty())continue;
   auto from=std::find_if(ready[source].begin(),ready[source].end(),
       [this](uint64_t id){return movableVector(id);});
   if(from==ready[source].end())continue;
   const uint64_t id=*from;
   // Prefer an idle worker on the same manager to keep control ownership
   // local. Ordinary dispatch and completion still use the real NoC.
   const uint32_t begin=(source/4)*4;
   for(uint32_t target=begin;target<begin+4;++target){
    const auto& worker=*workers[target];
    if(target==source || worker.busy || asyncSoftmax[target].active || !ready[target].empty() ||
       worker.primaryStorage.task!=UINT64_MAX || worker.secondaryStorage.task!=UINT64_MAX)
     continue;
    auto task=tasks[id];
    task.f[1]=target;
    task.f[39]=id;
    if(!reserveDynamic(target,task,id))continue;
    ready[source].erase(from);
    if(secondary(task))dispatchSoftmax(task);else dispatch(task);
    ++dynamicMovedVectors;
    break;
   }
  }
 }
 void closeDynamicOutputReader(uint32_t i,uint64_t reader,size_t index) {
   auto& allocator=*workers[i]->allocator;
   auto& output=dynamicOutputs[index];
   require(output.readers>0,"duplicate LTCM reader completion");
   if(--output.readers || !output.allocated)return;
   const auto& record=output.record->second;
   auto& live=residentLive[i];
   const auto pos=std::find_if(live.begin(),live.end(),
       [&](const ResidentTensor& r){return r.local==record.local;});
   require(pos!=live.end(),"LTCM output retired without publication");
   memoryEvent("resident_release",i,record.task,record.address,record.local,record.size());
   if(!timeline.empty()){
    admissionTimeline<<"reader_close,"<<cycle<<','<<i<<','<<reader<<",output,,,,,,"
        <<record.local<<',';
    allocator.directorySnapshot(admissionTimeline);
    admissionTimeline<<','<<record.task<<','<<record.address<<",,\n";
   }
   live.erase(pos);
   if(output.required)return;
   auto* group=output.grouped?residentGroupFor(record.task):nullptr;
   if(!group)allocator.close(record.local);
   else {
    require(group->liveMembers && group->handle==(record.local & ~LTCMManager::offsetMask),
        "invalid resident group close");
    if(--group->liveMembers==0){
     allocator.close(group->handle);
     group->handle=0;
    }
   }
 }

 void releaseScratch(uint32_t worker,uint64_t task,uint64_t& handle,const char* role) {
  if(!handle)return;
  std::printf("[PREFILL_EARLY_RELEASE] worker=%u task=%llu handle=%llu cycle=%llu role=%s\n",
              worker,(unsigned long long)task,(unsigned long long)handle,(unsigned long long)cycle,role);
  workers[worker]->allocator->close(handle);
  handle=0;
 }

 void releaseGemmWorkspace(uint32_t worker,const Task& task) {
  if(!earlyPrefillRelease || task[2])return;
  const auto id=task[39];
  if(windowResidency && requiredReaders[id])return;
  if(!projectionByReader.empty() && projectionByReader[id]!=SIZE_MAX &&
     projectionGroups[projectionByReader[id]].state==ProjectionGroup::Local)return;
  auto& storage=workers[worker]->primaryStorage;
  require(storage.task==id,"early release of a foreign GEMM workspace");
  if(!retainPrefillInput(task))releaseScratch(worker,id,storage.a,"gemm_a");
  releaseScratch(worker,id,storage.b,"gemm_b");
  releaseScratch(worker,id,storage.c,"gemm_c");
 }

 void releaseSoftmaxScore(uint32_t worker,const Task& task,uint64_t score) {
  if(!earlyPrefillRelease || task[2])return;
  auto& storage=storageFor(worker,task);
  if(score==storage.score){
   releaseScratch(worker,task[39],storage.score,"score_scratch");
   return;
  }
  for(auto index:dynamicConsumers[task[39]]){
   const auto& output=dynamicOutputs[index];
   if(!output.allocated || output.required || output.grouped ||
      output.record->second.local!=score || output.record->second.address!=task[4])continue;
   if(output.readers==1)
    std::printf("[PREFILL_EARLY_RELEASE] worker=%u task=%llu handle=%llu cycle=%llu role=score_resident\n",
                worker,(unsigned long long)task[39],(unsigned long long)score,(unsigned long long)cycle);
   earlyScoreClosed[task[39]]=index;
   closeDynamicOutputReader(worker,task[39],index);
   return;
  }
 }

 void closeReaders(uint32_t i,const Task& t) {
  auto& allocator=*workers[i]->allocator;
  if(!exchangeByReader.empty())for(const auto& [index,side]:exchangeByReader[t[39]]){
   auto& exchange=exchanges[index];
   if(exchange.state==Exchange::HBM)continue;
   auto& replica=exchange.destinations[side];
   if(exchange.state==Exchange::Deferred){
    require(replica.readers && replica.worker==i,"invalid deferred Prefill reader retirement");
    if(!--replica.readers && replica.publish)closeDeferredReplica(replica);
    continue;
   }
   require(replica.readers && replica.worker==i && exchange.published,"invalid Prefill exchange retirement");
   if(--replica.readers)continue;
   auto& live=residentLive[i];
   auto entry=std::find_if(live.begin(),live.end(),[&](const ResidentTensor& view){
    return view.local==replica.view.local && view.task==exchange.output.task;
   });
   require(entry!=live.end(),"missing Prefill exchange replica");
   live.erase(entry);
   if(i==tasks[exchange.output.task][1])exchange.output.local=0;
   closeExchangeReplica(i,replica.view);
   exchange.closed=cycle;
  }
  if(auto* group=peerGroup(peerByReader,t[39]);group && group->state==PeerActivation::Local){
   const unsigned side=peerSide(*group,i);
   auto& destination=group->destinations[side];
   require(group->transferBytes==peerInputBytes && destination.handles.front(),
           "incomplete peer activation at reader close");
   if(destination.windowed)
    require(std::all_of(destination.closeCycles.begin(),destination.closeCycles.end(),
                        [](uint64_t closed){return closed!=0;}),"peer Down segment missing its final read");
   else {
    allocator.close(destination.handles.front());
    destination.closeCycles.front()=cycle;
   }
   ++group->retired;
  }
  for(auto index:dynamicConsumers[t[39]])
   if(earlyScoreClosed.empty() || earlyScoreClosed[t[39]]!=index)
    closeDynamicOutputReader(i,t[39],index);
  if(!requiredReaders.empty() && requiredReaders[t[39]] && windowResidency){
   auto& window=consumerWindows[windowByReader[t[39]]];
   require(window.state==ConsumerWindow::Local && window.handle,"closing invalid consumer window");
   allocator.close(window.handle);
   window.closed=cycle;
   window.state=ConsumerWindow::Closed;
   closingWindows[i].push_back(windowByReader[t[39]]);
  }else if(!requiredReaders.empty() && requiredReaders[t[39]]){
   auto& pool=requiredPools[i];
   ++requiredReadersCompleted;
   if(t[39]==pool.lastReader){
    allocator.close(pool.handle);
    pool.handle=0;
   }
  }
 }

 void recordWindowReleases(uint32_t worker,uint64_t now) {
  auto& pending=closingWindows[worker];
  pending.erase(std::remove_if(pending.begin(),pending.end(),[&](size_t index){
   auto& window=consumerWindows[index];
   if(workers[worker]->allocator->allocated(window.handle))return false;
   window.freed=now;
   return true;
  }),pending.end());
 }
 bool drainDynamic() {
  bool empty=true;
  for(uint32_t i=0;i<workers.size();++i){
   auto& w=*workers[i];
   if(!w.mappedMemory->translationsIdle())return false;
   closeRetained(w);
   for(auto& slot:kvSlots[i])if(slot.valid){
    require(!slot.loading && !slot.users,"LTCM KV cache still in use");
    closeKV(i,slot);
   }
   empty&=w.allocator->empty();
  }
  if(!empty)return false;
  std::ofstream report(dynamicReportPath);
  require(report.good(),"cannot open LTCM allocation report");
  report<<"worker,cycles,claimed_frames_end,peak_frames,claimed_byte_cycles,requested_byte_cycles,"
      "allocations,closes,capacity_misses,directory_misses,contiguous_misses,segment_misses,"
      "bitmap_words,translations,cache_hits,translation_backpressure,allocator_busy_cycles,allocation_backpressure,"
      "activation_byte_cycles,weight_byte_cycles,accumulator_byte_cycles,score_byte_cycles,"
      "kv_byte_cycles,dma_byte_cycles,output_byte_cycles,cohort_byte_cycles,"
      "grant_cycles,max_grant_cycles,multirun_objects,peak_directory_entries,borrowed_byte_cycles\n";
  for(uint32_t i=0;i<workers.size();++i)workers[i]->allocator->report(report,i);
  if(!timeline.empty()){
   std::ofstream dmaReport(dynamicReportPath+".dma.csv");
   std::ofstream dmaQueueReport(dynamicReportPath+".dma_queue.csv");
   std::ofstream landingReport(dynamicReportPath+".dma_landing.csv");
   require(dmaReport.good() && dmaQueueReport.good() && landingReport.good(),"cannot open LTCM DMA report");
   dmaReport<<"worker,mode,busy_cycles,directory_cycles,page_cycles,segment_cycles\n";
   dmaQueueReport<<"worker,wait_cycles,spans\n";
   landingReport<<"worker,allocations,reuses,releases,idle_page_cycles\n";
   for(uint32_t i=0;i<workers.size();++i)for(unsigned mode=0;mode<2;++mode){
    dmaReport<<i<<','<<mode<<',';
    workers[i]->network->landingWait[mode].report(dmaReport);
    dmaReport<<'\n';
   }
   for(uint32_t i=0;i<workers.size();++i)
    for(const auto& [wait,spans]:workers[i]->network->demandWaitHistogram())
     dmaQueueReport<<i<<','<<wait<<','<<spans<<'\n';
   for(uint32_t i=0;i<workers.size();++i){
    const auto& stats=workers[i]->network->landingStats();
    require(stats.allocations==stats.releases,"DMA landing allocations did not drain");
    landingReport<<i<<','<<stats.allocations<<','<<stats.reuses<<','
        <<stats.releases<<','<<stats.idlePageCycles<<'\n';
   }
  }
  if(!attentionByProducer.empty()){
   std::ofstream detail(dynamicReportPath+".attention.csv");
   require(detail.good(),"cannot open Attention LTCM report");
   detail<<"producer,consumer,worker,local,directory_rejects,page_rejects,segment_rejects,"
       "busy_deferrals,retries,denial_to_admission_cycles,consumer_read_cycles,consumer_hbm_bytes\n";
   for(const auto& row:attentionContinuations){
    require(row.readCycles>0,"missing Attention state read");
    detail<<row.producer<<','<<row.consumer<<','<<tasks[row.producer][1]<<','<<row.local<<','
        <<row.directory<<','<<row.pages<<','<<row.segments<<','<<row.busy<<','<<row.retries<<','
        <<row.denialCycles<<','<<row.readCycles<<','<<row.hbmBytes<<'\n';
   }
  }
  std::printf("[LTCM_DYNAMIC] hbm_output_fallbacks=%llu kv_prefetch_timely_bytes=%llu "
     "kv_prefetch_late_bytes=%llu kv_prefetch_unused_bytes=%llu kv_prefetch_throttled=%llu moved_vectors=%llu\n",
     (unsigned long long)dynamicFallbacks,(unsigned long long)kvPrefetchTimely,
     (unsigned long long)kvPrefetchLate,(unsigned long long)kvPrefetchUnused,
     (unsigned long long)kvPrefetchThrottled,(unsigned long long)dynamicMovedVectors);
  if(releasePrefillKV){
   for(const auto& readers:prefillKVReaders)
    for(const auto& entry:readers)
     require(entry.second==0,"unretired Prefill KV reader");
   std::printf("[PREFILL_KV_RELEASE] replicas=%llu bytes=%llu\n",
               (unsigned long long)prefillKVReleased,(unsigned long long)prefillKVReleasedBytes);
  }
  if(!ffnGroupByTask.empty()){
   std::printf("[LTCM_FFN] groups=%zu joint_grants=%llu joint_fallbacks=%llu retry_attempts=%llu "
       "joint_directory_rejects=%llu joint_page_rejects=%llu joint_segment_rejects=%llu\n",
       ffnGroups.size(),(unsigned long long)ffnJointGrants,(unsigned long long)ffnJointFallbacks,
       (unsigned long long)ffnJointRetries,(unsigned long long)ffnDirectoryRejects,
       (unsigned long long)ffnPageRejects,(unsigned long long)ffnSegmentRejects);
  }
  if(!residentGroupByProducer.empty())
   std::printf("[LTCM_RESIDENT_GROUPS] groups=%zu shared_members=%llu mixed_reads=%llu local_reads=%llu\n",
       residentGroups.size(),(unsigned long long)residentExtensions,
       (unsigned long long)pipelinedMixedReads,(unsigned long long)pipelinedLocalReads);
  if(consumerAdmission)
   std::printf("[LTCM_WINDOW_BUDGET] deferred_windows=%llu\n",
       (unsigned long long)peerWindowBudgetDeferrals);
  if(splitCProtection)
   std::printf("[LTCM_SPLIT_C] private_reservations=%llu\n",
       (unsigned long long)splitCProtections);
  if(adaptiveHandoff){
   std::printf("[LTCM_ADAPTIVE_HANDOFF] deferrals=%llu",(unsigned long long)adaptiveHandoffDeferrals);
   for(size_t window=1;window<adaptiveWindows.size();++window)
    if(adaptiveWindows[window])
     std::printf(" window_%zu=%llu",window,(unsigned long long)adaptiveWindows[window]);
   std::printf("\n");
  }
  if(!requiredPools.empty()){
   require(requiredReadersCompleted==requiredChains,"required LTCM readers did not drain");
   std::printf("[LTCM_REQUIRED_RESIDENCY] chains=%zu completed=%zu\n",
       requiredChains,requiredReadersCompleted);
  }
  if(windowResidency){
   std::ofstream output(dynamicReportPath+".windows.csv");
   require(output.good(),"cannot write consumer window report");
   output<<"worker,reader,bytes,first_denied_cycle,grant_cycle,last_publish_cycle,close_cycle,free_cycle\n";
   for(const auto& window:consumerWindows){
    require(window.state==ConsumerWindow::HBM ||
        (window.state==ConsumerWindow::Closed && window.granted<=window.lastPublication &&
         window.lastPublication<=window.closed && window.freed>=window.closed),
        "consumer window did not drain");
    output<<tasks[window.reader][1]<<','<<window.reader<<','<<window.bytes<<',';
    if(window.firstDenied!=UINT64_MAX)output<<window.firstDenied;
    output<<','<<window.granted<<','<<window.lastPublication<<','<<window.closed<<','<<window.freed<<'\n';
   }
  }
  if(!peerByReader.empty()){
   require(peerTransfers.empty(),"peer activation transfers did not drain");
   std::ofstream output(dynamicReportPath+".peer.csv");
   require(output.good(),"cannot write peer activation report");
   output<<"reader0,reader1,state,grant_cycle,payload_bytes,first_source_read_cycle,last_write_ack_cycle\n";
   for(const auto& group:peerActivations){
    require(group.state==PeerActivation::HBM ||
            (group.state==PeerActivation::Local && group.retired==group.readerCount &&
             group.transferBytes==peerInputBytes),
            "peer activation group did not drain");
    output<<group.readers[0]<<',';
    if(group.readerCount==2)output<<group.readers[1];
    output<<','<<(group.state==PeerActivation::Local?"ltcm":"hbm")
          <<','<<group.grant<<','<<group.transferBytes<<','<<group.firstRead<<','<<group.lastAck<<'\n';
   }
   if(!timeline.empty()){
    std::ofstream tiles(dynamicReportPath+".peer_tiles.csv");
    require(tiles.good(),"cannot write peer Down tile report");
    tiles<<"task,worker,kt,handle,write_ack_cycle,last_read_ack_cycle,first_launch_cycle,input_wait_cycles,close_cycle\n";
    for(const auto& group:peerActivations)if(group.state==PeerActivation::Local)
     for(unsigned side=0;side<group.readerCount;++side){
      const auto reader=group.readers[side];
      const auto& destination=group.destinations[side];
      for(size_t kt=0;kt<peerTiles;++kt){
       const auto segment=peerTileSegment(destination,kt);
       const auto closed=destination.closeCycles[segment];
       require(destination.tileWriteAck[kt] && destination.lastTileRead[kt]>=destination.tileWriteAck[kt] &&
               closed>=destination.lastTileRead[kt],"invalid peer Down activation lifetime");
       tiles<<reader<<','<<tasks[reader][1]<<','<<kt<<','<<destination.handles[segment]<<','<<destination.tileWriteAck[kt]
            <<','<<destination.lastTileRead[kt]<<','<<destination.firstLaunch<<','<<destination.inputWait
            <<','<<closed<<'\n';
      }
     }
   }
  }
  if(!exchangeByReader.empty()){
   require(exchangeTransfers.empty() && std::all_of(exchangePages.begin(),exchangePages.end(),[](size_t n){return !n;}) &&
           std::all_of(exchangeEntries.begin(),exchangeEntries.end(),[](size_t n){return !n;}),
           "Prefill exchanges did not drain");
   std::ofstream output(dynamicReportPath+".exchanges.csv");
   require(output.good(),"cannot write Prefill exchange report");
   output<<"producer,bytes,destinations,keep_hbm,state,reason,grant_cycle,publish_cycle,close_cycle,payload_bytes,protected_task\n";
   for(const auto& exchange:exchanges){
    require(exchange.state==Exchange::HBM || exchange.state==Exchange::Deferred ||
            (exchange.state==Exchange::Local && !exchange.output.local &&
            exchange.written==exchange.output.size() && exchange.published<=exchange.closed),
            "incomplete Prefill exchange");
    output<<exchange.output.task<<','<<exchange.output.size()<<','<<exchange.destinations.size()<<','<<exchange.keepHbm
          <<','<<(exchange.state==Exchange::Local?"ltcm":(exchange.state==Exchange::Deferred?"deferred":"hbm"))
          <<','<<exchange.rejection<<','<<exchange.grant
          <<','<<exchange.published<<','<<exchange.closed<<','<<exchange.sent<<',';
    if(exchange.protectedTask!=UINT64_MAX)output<<exchange.protectedTask;
    output<<'\n';
   }
   if(delayedExchanges){
    std::ofstream detail(dynamicReportPath+".deferred.csv");
    require(detail.good(),"cannot write deferred Prefill exchange report");
    detail<<"producer,worker,bytes,readers,available,offer_cycle,grant_cycle,publish_cycle,"
            "first_dispatch_cycle,first_available_cycle,close_cycle,last_denial";
    if(estimateExchangeWindow)detail<<",decision_cycle,predicted_delay_cycles,fill_lead_cycles";
    detail<<'\n';
    for(const auto& exchange:exchanges){
     if(exchange.state!=Exchange::Deferred)continue;
     for(const auto& replica:exchange.destinations){
      require(!replica.readers && !replica.view.local && replica.dispatched==replica.readerTasks.size() &&
              (!replica.grant || (replica.publish>=replica.grant && replica.closed>=replica.publish)),
              "deferred Prefill exchange did not drain");
      detail<<exchange.output.task<<','<<replica.worker<<','<<replica.view.size()<<','<<replica.dispatched
            <<','<<replica.available<<','<<replica.offer<<','<<replica.grant<<','<<replica.publish
            <<','<<replica.firstDispatch<<','<<replica.firstAvailable<<','<<replica.closed<<','<<replica.denial;
      if(estimateExchangeWindow)detail<<','<<replica.decision<<','<<replica.predictedDelay<<','<<replica.fillLead;
      detail<<'\n';
     }
    }
   }
  }
  return true;
 }
 void localRead(uint32_t i,uint64_t addr,size_t n,Memory::Read cb,uint64_t vSourceFill=0){
  auto&w=*workers[i];addr=localAddress(i,addr);const uint64_t task=w.task[39];memoryEvent("local_read_submit",i,task,0,addr,n);
  if(real)w.network->localRead(addr,n,[this,i,addr,n,task,cb](const Bytes&b){memoryEvent("local_read_ack",i,task,0,addr,n);cb(b);},vSourceFill);
  else require(w.ltcm->localReadAsync(addr,n,LocalMemoryClient::RoCC,0,[this,i,addr,n,task,cb](bool ok,uint64_t,const Bytes&b){require(ok,"local read failed");memoryEvent("local_read_ack",i,task,0,addr,n);cb(b);}),"local read rejected");
 }
 void localWrite(uint32_t i,uint64_t addr,const Bytes&b,Memory::Done cb){
  auto&w=*workers[i];addr=localAddress(i,addr);const uint64_t task=w.task[39];memoryEvent("local_write_submit",i,task,0,addr,b.size());
  if(real)w.network->localWrite(addr,b,[this,i,addr,n=b.size(),task,cb]{memoryEvent("local_write_ack",i,task,0,addr,n);cb();});
  else require(w.ltcm->localWriteAsync(addr,b,LocalMemoryClient::RoCC,0,[this,i,addr,n=b.size(),task,cb](bool ok,uint64_t){require(ok,"local write failed");memoryEvent("local_write_ack",i,task,0,addr,n);cb();}),"local write rejected");
 }
 void finishTask(uint32_t i){auto&w=*workers[i];w.done=true;}
 void writeResult(uint32_t i,Values values,uint64_t addr,uint64_t rows,uint64_t cols,uint64_t rs,uint64_t cs,uint32_t elem,std::function<void()> cb,uint64_t owner=UINT64_MAX){
  writeMatrix(i,addr,rows,cols,rs,cs,elem,pack(values,elem),std::move(cb),owner);
 }
 void readVectorInput(uint32_t i,const Task& t,Memory::Read cb){
  auto* attention=attentionFor(attentionByConsumer,t[39]);
  if(attention){
   const auto readStart=cycle;
   const auto hbmBefore=taskTraffic[t[39]].first;
   cb=[this,id=t[39],attention,readStart,hbmBefore,done=std::move(cb)](const Bytes& b){
    attention->readCycles=cycle-readStart;
    attention->hbmBytes=taskTraffic[id].first-hbmBefore;
    done(b);
   };
  }
  readMatrix(i,t[4],t[7],t[8],t[10],t[11],2,std::move(cb),t[39]);
 }
 void launch(uint32_t i,const Task&t){auto&w=*workers[i];if(!real){managers.begin(i,Mode(t[2]),managers.generation(),concurrent);w.busy=true;w.submitted=cycle;}w.done=false;w.task=t;w.start=cycle;w.generation=managers.generation();w.r=reads(w);w.w=writes(w);w.replySent=false;
  if(!cacheablePrefillInput(t,t[39])){
   w.inputCacheValid=false;w.inputCacheTracking=false;
   if(dynamicLtcm)closeRetained(w);
  }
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
  readVectorInput(i,t,[this,i,t](const Bytes&b){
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
 KVKey attentionWeightKey(const Task& t,uint32_t nt,uint32_t kt) const {
  return {t[5]+uint64_t(kt)*64*t[12]+uint64_t(nt)*64*t[13],
          std::min<uint64_t>(64,t[8]-uint64_t(nt)*64),
          std::min<uint64_t>(64,t[9]-uint64_t(kt)*64),t[13],t[12],2};
 }

 template<class Callback>
 void visitPrefillKVKeys(const Task& t,Callback visit) const {
  if(t[3]!=1 || (t[16]!=1 && t[16]!=2))return;
  for(uint32_t k=0;k<(t[9]+63)/64;++k){
   if(qReuse && t[16]==1){
    const auto columns=std::min<uint64_t>(64,t[9]-uint64_t(k)*64);
    if(t[7]*columns*2<=8192)
     visit(KVKey{t[4]+uint64_t(k)*64*t[11],t[7],columns,t[10],t[11],2});
   }
   for(uint32_t n=0;n<(t[8]+63)/64;++n)
    visit(attentionWeightKey(t,n,k));
  }
 }

 void planPrefillKVUses() {
  prefillKVReaders.resize(managers.workers());
  for(const auto& t:tasks){
   visitPrefillKVKeys(t,[&](const KVKey& key){++prefillKVReaders[t[1]][key];});
  }
 }

 void releaseFinishedKV(uint32_t worker,KVSlot& slot) {
  if(!releasePrefillKV || !slot.valid || slot.loading || slot.users)return;
  const auto& readers=prefillKVReaders[worker];
  const auto entry=readers.find(slot.key);
  if(entry!=readers.end() && entry->second==0){
   ++prefillKVReleased;
   prefillKVReleasedBytes+=slot.key[1]*slot.key[2]*slot.key[5];
   closeKV(worker,slot);
  }
 }

 void retirePrefillKVReader(uint32_t worker,const Task& task) {
  if(!releasePrefillKV || task[3]!=1 || (task[16]!=1 && task[16]!=2))return;
  auto& readers=prefillKVReaders[worker];
  visitPrefillKVKeys(task,[&](const KVKey& key){
   auto& remaining=readers.at(key);
   require(remaining>0,"Prefill KV reader underflow");
   --remaining;
  });
  for(auto& slot:kvSlots[worker])releaseFinishedKV(worker,slot);
 }

 void recordKV(uint32_t worker,uint64_t owner,const KVKey& key,uint64_t access,uint64_t fill,
               const char* event,uint64_t detail=0) {
  if(!kvEvents.is_open())return;
  kvEvents<<cycle<<','<<worker<<','<<owner<<','<<access<<','<<fill<<','<<event<<','
      <<key[0]<<','<<key[1]*key[2]*key[5]<<','<<tasks[owner][16]<<','<<detail<<'\n';
 }

 Memory::Read traceKVConsumer(uint32_t worker,uint64_t owner,KVKey key,uint64_t fill,
                              Memory::Read cb,const char* path) {
  if(!cb || !kvEvents.is_open())return cb;
  const auto access=++kvAccessId;
  recordKV(worker,owner,key,access,fill,path);
  return [this,worker,owner,key,access,fill,cb=std::move(cb)](const Bytes& bytes){
   recordKV(worker,owner,key,access,fill,"consumer_ack");
   cb(bytes);
  };
 }

 void readKV(uint32_t i,const KVKey& key,Memory::Read cb,uint64_t owner,bool speculative=false){
  if(speculative && releasePrefillKV){
   const auto& readers=prefillKVReaders[i];
   const auto entry=readers.find(key);
   if(entry!=readers.end() && entry->second==0)return;
  }
  if(speculative && ((attentionDmaCredit || demandAdmission) &&
                       workers[i]->workspaceWaitTask!=UINT64_MAX)){
   ++kvPrefetchThrottled;
   return;
  }
  auto& slots=kvSlots[i];uint32_t slot=16;
  for(uint32_t j=0;j<16;++j)if(slots[j].valid&&slots[j].key==key){slot=j;++kvHits;break;}
  if(slot==16){
   for(uint32_t j=0;j<16;++j)if(!slots[j].valid){slot=j;break;}
   if(slot==16)for(uint32_t j=0;j<16;++j)if(!slots[j].loading&&!slots[j].users&&(slot==16||slots[j].age<slots[slot].age))slot=j;
   if(slot==16){
    if(!speculative){
     const auto fill=kvEvents.is_open()?++kvFillId:0;
     cb=traceKVConsumer(i,owner,key,fill,std::move(cb),"fallback_slot");
     readMatrix(i,key[0],key[1],key[2],key[3],key[4],key[5],std::move(cb),owner,{},false,fill);
    }
    return;
   }
   auto& s=slots[slot];
   uint64_t handle=0;
   if(dynamicLtcm){
    auto* allocator=workers[i]->allocator;
    if(s.valid && !(speculative && timedPrefillKV))closeKV(i,s);
    uint64_t grant=0;
    std::vector<uint64_t> handles;
    const auto request=LTCMManager::Request{key[1]*key[2]*key[5],LTCMManager::Use::KV};
    const auto result=speculative && (globalPrefillLookahead || timedPrefillKV)?
        reservePrefillLookahead(i,owner,owner,request,handles,grant):
        reserveTask(i,owner,"kv",{request},dynamicHeadroom,24,handles,grant);
    recordKV(i,owner,key,0,0,speculative?"prefetch_reserve":"demand_reserve",static_cast<unsigned>(result));
    if(result!=LTCMManager::ReserveResult::Granted){
     if(speculative && (globalPrefillLookahead || timedPrefillKV))++kvPrefetchThrottled;
     if(!speculative){
      const auto fill=kvEvents.is_open()?++kvFillId:0;
      cb=traceKVConsumer(i,owner,key,fill,std::move(cb),"fallback_reserve");
      readMatrix(i,key[0],key[1],key[2],key[3],key[4],key[5],std::move(cb),owner,{},false,fill);
     }
     return;
    }
    if(s.valid)closeKV(i,s);
    handle=handles.front();
   }
   s={};s.handle=handle;s.valid=true;s.loading=true;s.key=key;s.age=++kvAge;
   s.prefetched=speculative;s.submitted=cycle;++kvMisses;if(speculative)++kvPrefetches;
   s.traceFill=kvEvents.is_open()?++kvFillId:0;
   recordKV(i,owner,key,0,s.traceFill,speculative?"prefetch_submit":"demand_submit");
   if(cb){
    cb=traceKVConsumer(i,owner,key,s.traceFill,std::move(cb),"cache_miss");
    s.waiters.push_back([this,i,slot,owner,cb=std::move(cb)]() mutable {
     readKVSlot(i,slot,owner,std::move(cb));
    });
   }
   if(speculative && demandAdmission)s.traffic=std::make_shared<NetworkMemory::Priority>(NetworkMemory::Priority::Prefetch);
   readMatrix(i,key[0],key[1],key[2],key[3],key[4],key[5],[this,i,slot,owner](const Bytes&b){
    const auto& loading=kvSlots[i][slot];
    recordKV(i,owner,loading.key,0,loading.traceFill,"matrix_ready");
    localWrite(i,kvAddress(i,slot),b,[this,i,slot,owner]{auto&s=kvSlots[i][slot];s.loading=false;
     recordKV(i,owner,s.key,0,s.traceFill,"replica_ready");
     if(dynamicLtcm){auto& estimate=kvLoadCycles[i];estimate=estimate?(estimate*7+cycle-s.submitted)/8:cycle-s.submitted;}
     auto waiters=std::move(s.waiters);s.waiters.clear();
     for(auto&cb:waiters)cb();
     releaseFinishedKV(i,s);});
   },owner,s.traffic,false,s.traceFill);return;
  }
  auto&s=slots[slot];s.age=++kvAge;
  if(!cb)return;
  cb=traceKVConsumer(i,owner,key,s.traceFill,std::move(cb),s.loading?"cache_pending":"cache_ready");
  if(s.traffic)*s.traffic=NetworkMemory::Priority::Demand;
  if(s.prefetched){
   (s.loading?kvPrefetchLate:kvPrefetchTimely)+=s.key[1]*s.key[2]*s.key[5];
   s.prefetched=false;
  }
  if(s.loading)s.waiters.push_back([this,i,slot,owner,cb=std::move(cb)]() mutable {
   readKVSlot(i,slot,owner,std::move(cb));
  });else readKVSlot(i,slot,owner,std::move(cb));
 }
 void closeKV(uint32_t i,KVSlot& slot){
  if(slot.prefetched)kvPrefetchUnused+=slot.key[1]*slot.key[2]*slot.key[5];
  workers[i]->allocator->close(slot.handle);
  slot={};
 }
 void readKVSlot(uint32_t i,uint32_t slot,uint64_t owner,Memory::Read cb){
  auto& s=kvSlots[i][slot];
  ++s.users;
  const auto address=kvAddress(i,slot);
  const auto bytes=s.key[1]*s.key[2]*s.key[5];
  const auto limit=workers[i]->ltcm->localMaxRequestBytes();
  auto done=[this,i,slot,cb=std::move(cb)](const Bytes& b){--kvSlots[i][slot].users;cb(b);};
  if(parallelPrefillVRead && tasks[owner][16]==2 && bytes==2*limit){
   // The two disjoint reads share the existing translation queue and LTCM port.
   auto data=std::make_shared<Bytes>(bytes);
   auto remaining=std::make_shared<unsigned>(2);
   for(size_t offset:{size_t{0},limit})
    localRead(i,address+offset,limit,[data,remaining,offset,done](const Bytes& part){
     std::copy(part.begin(),part.end(),data->begin()+offset);
     if(!--*remaining)done(*data);
    });
  }else localRead(i,address,bytes,std::move(done));
 }
 void prefetchNext(uint32_t i,const Task&t){
  for(uint64_t id=t[39]+1;id<tasks.size();++id){auto next=tasks[id];if(next[1]!=i)continue;
   if(next[2]!=0||next[3]==8)return;
   if(next[3]!=1)continue;
   if(!next[16])return;
   if(!attentionTileLookahead && (next[8]>64||next[9]>64))return;
   std::array<uint64_t,6> key{next[5],next[8],next[9],next[13],next[12],2};
   if(timedPrefillKV){
    workers[i]->prefillKVTarget=id;
    workers[i]->prefillKVTile=0;
    return;
   }
   if(dynamicDeadlinePrefetch){
    const auto& worker=*workers[i];
    const auto& slots=kvSlots[i];
    const bool inFlight=std::any_of(slots.begin(),slots.end(),[](const KVSlot& s){return s.loading&&s.prefetched;});
    // One lookahead tile. Use the current TU work as a conservative
    // deadline estimate, subject to current DMA queue pressure.
    const uint64_t deadline=((t[8]+63)/64)*((t[9]+63)/64)*64;
    const auto fill=kvLoadCycles[i];
    if(inFlight || !worker.network->prefetchHeadroom() || (fill && fill>deadline)){
     ++kvPrefetchThrottled;
     return;
    }
   }
   if(key[1]*key[2]*2<=8192&&committedKV(key[0],key[1],key[2],key[3],key[4]))readKV(i,key,{},id,true);
   return;
  }
 }
 void serviceTimedPrefillKV(PrefillOffers* offers=nullptr) {
  for(uint32_t worker=0;worker<workers.size();++worker){
   auto& w=*workers[worker];
   const auto id=w.prefillKVTarget;
   if(id==UINT64_MAX || !w.network->prefetchHeadroom())continue;
   const auto& next=tasks[id];
   KVKey key{next[5],next[8],next[9],next[13],next[12],2};
   const auto& slots=kvSlots[worker];
   if(taskFinished[id] || exchangeTaskSubmitted[id]){
    w.prefillKVTarget=UINT64_MAX;
    continue;
   }
   const auto resident=[&](const KVKey& candidate){
    return std::any_of(slots.begin(),slots.end(),[&](const KVSlot& slot){
     return slot.valid && slot.key==candidate;
    });
   };
   if(attentionTileLookahead){
    if(std::none_of(slots.begin(),slots.end(),[](const KVSlot& slot){return !slot.valid;}))continue;
    const auto kTiles=(next[9]+63)/64;
    // Cover the four B slots the imminently ready task can begin to consume.
    const auto limit=std::min<uint64_t>(4,kTiles*((next[8]+63)/64));
    while(w.prefillKVTile<limit){
     key=attentionWeightKey(next,w.prefillKVTile/kTiles,w.prefillKVTile%kTiles);
     const auto& readers=prefillKVReaders[worker];
     const auto remaining=readers.find(key);
     if(!resident(key) && remaining!=readers.end() && remaining->second>1)break;
     ++w.prefillKVTile;
    }
    if(w.prefillKVTile==limit){
     w.prefillKVTarget=UINT64_MAX;
     continue;
    }
   }else if(resident(key)){
    w.prefillKVTarget=UINT64_MAX;
    continue;
   }
   if(std::any_of(slots.begin(),slots.end(),[](const KVSlot& slot){return slot.loading && slot.prefetched;}))continue;
   const auto measured=kvLoadCycles[worker];
   if(!measured)continue;
   const auto lead=measured+measured/2+32;
   const auto delay=prefillConsumerDelay(worker,id,lead);
   if(delay>lead ||
      !committedKV(key[0],key[1],key[2],key[3],key[4]))continue;
   offerPrefillLookahead(offers,worker,PrefillLookaheadKind::KV,id,delay,measured,
       key[1]*key[2]*key[5],[this,worker,key,id]{
    const auto prior=kvPrefetches;
    readKV(worker,key,{},id,true);
    if(prior==kvPrefetches)return false;
    if(attentionTileLookahead)++workers[worker]->prefillKVTile;
    else workers[worker]->prefillKVTarget=UINT64_MAX;
    return true;
   });
  }
 }
 static bool batchGemmWeights(const Task& task) {
  return (task[31]&8) && task[8]>=2048 && task[9]%64==0;
 }
 void closePrefillWeight(uint32_t worker) {
  auto& w=*workers[worker];
  w.allocator->close(w.prefillWeight.handle);
  w.prefillWeight={};
 }
 void readPrefillWeight(uint32_t worker) {
  auto& slot=workers[worker]->prefillWeight;
  if(!slot.ready || !slot.consumer)return;
  auto cb=std::move(slot.consumer);
  localRead(worker,slot.handle,slot.tiles*8192,[this,worker,cb=std::move(cb)](const Bytes& bytes){
   const auto& current=workers[worker]->prefillWeight;
   std::printf("[PREFILL_FIRST_WEIGHT] worker=%u task=%llu bytes=%u issue=%llu ack=%llu demand=%llu read_ack=%llu\n",
       worker,(unsigned long long)current.task,current.tiles*8192,(unsigned long long)current.issued,
       (unsigned long long)current.ready,(unsigned long long)current.demanded,(unsigned long long)cycle);
   closePrefillWeight(worker);
   cb(bytes);
  });
 }
 void servicePrefillWeights(PrefillOffers* offers=nullptr) {
  for(uint32_t worker=0;worker<workers.size();++worker){
   auto& w=*workers[worker];
   if((!timedPrefillWeight && !w.busy) || w.prefillWeight.handle ||
      !w.network->prefetchHeadroom())continue;
   const auto& frontier=attentionGemmFrontier[worker];
   auto& cursor=w.prefillGemmCursor;
   while(cursor<frontier.size() && (taskFinished[frontier[cursor]] ||
         (w.busy && frontier[cursor]==(timedPrefillWeight?exchangePrimaryTask[worker]:w.task[39])) ||
         frontier[cursor]==w.primaryStorage.task))++cursor;
   if(cursor==frontier.size())continue;
   const auto id=frontier[cursor];
   const auto& task=tasks[id];
   if(task[16] || task[33] || sharedTasks.count(id) ||
      task[8]<64 || task[9]<64 || (!task[38] && task[12]!=2))continue;
   const uint32_t tiles=task[31] && (task[31]&4) && batchGemmWeights(task)?4:1;
   const size_t fillClass=tiles>1;
   const auto fill=w.prefillWeightFill[fillClass];
   uint64_t delay=0;
   if(timedPrefillWeight){
    if(!fill)continue;
    const auto lead=fill+fill/2+32;
    delay=prefillConsumerDelay(worker,id,lead);
    if(delay>lead)continue;
   }else if(remainingDeps[id]>2)continue;
   offerPrefillLookahead(offers,worker,PrefillLookaheadKind::Weight,id,delay,fill,
       size_t(tiles)*8192,[this,worker,id,tiles]{
    return fillPrefillWeight(worker,id,tiles);
   });
  }
 }

 bool fillPrefillWeight(uint32_t worker,uint64_t id,uint32_t tiles) {
   using Manager=LTCMManager;
   auto& w=*workers[worker];
   const auto& task=tasks[id];
   const size_t fillClass=tiles>1;
   const size_t rows=task[38]?tiles:tiles*64;
   const size_t rowBytes=task[38]?8192:128;
   const size_t stride=task[38]?64*task[13]:task[13];
   Memory::checkH(task[5]+(rows-1)*stride,rowBytes);
   std::vector<uint64_t> handles;
   uint64_t grant=0;
   if(reservePrefillLookahead(worker,id,id,{size_t(tiles)*8192,Manager::Use::Weight},handles,grant)
         !=Manager::ReserveResult::Granted)return false;
   auto& slot=w.prefillWeight;
   slot.task=id;
   slot.handle=handles.front();
   slot.issued=cycle;
   slot.tiles=tiles;
   ++w.prefillGemmCursor;
   taskTraffic[id].first+=uint64_t(tiles)*8192;
   w.network->readRowsInto(task[5],rows,rowBytes,stride,localAddress(worker,slot.handle),
      [this,worker]{return workers[worker]->prefillWeight.demanded!=0;},
      [this,id]{return remainingDeps[id]!=0;},
      [this,worker,fillClass]{
       auto& current=workers[worker]->prefillWeight;
       current.ready=lastProgress=cycle;
       if(timedPrefillWeight)
        updateExchangeCycles(workers[worker]->prefillWeightFill[fillClass],cycle-current.issued);
       if(current.discard)closePrefillWeight(worker);
       else readPrefillWeight(worker);
      },grant);
   return true;
 }

 void readWeight(uint32_t i,const Task&t,uint32_t nt,uint32_t kt,uint32_t tiles,Memory::Read cb,
                 NetworkMemory::Traffic traffic={}){
  auto& slot=workers[i]->prefillWeight;
  if(!nt && !kt && !traffic && slot.task==t[39] && slot.tiles==tiles && !slot.demanded){
   slot.demanded=cycle;
   slot.consumer=std::move(cb);
   readPrefillWeight(i);
   return;
  }
  uint64_t nr=std::min<uint64_t>(tiles*64,t[8]-nt*64),kr=std::min<uint64_t>(64,t[9]-kt*64);
  if(timedPrefillWeight && t[2]==0 && !t[16] && !nt && !kt && !traffic &&
     nr==tiles*64 && kr==64){
   cb=[this,i,fillClass=tiles>1,submitted=cycle,cb=std::move(cb)](const Bytes& bytes){
    updateExchangeCycles(workers[i]->prefillWeightFill[fillClass],cycle-submitted);
    cb(bytes);
   };
  }
  if(t[38]){
   require(t[16]==0 && nr==tiles*64 && kr==64 && t[9]%64==0,"invalid packed weight descriptor");
   // Same bytes and 16 existing DMA landing slots. Each 64x64 tile is now
   // contiguous; the real NetworkMemory path still splits it at 4-KiB pages.
   readMatrix(i,t[5]+uint64_t(nt)*64*t[13]+uint64_t(kt)*8192,
              tiles,4096,64*t[13],2,2,std::move(cb),t[39],std::move(traffic));
  }else{
   uint64_t a=t[5]+kt*64*t[12]+nt*64*t[13];
   if(kvCache&&t[2]==0&&t[16]&&nr*kr*2<=8192&&committedKV(a,nr,kr,t[13],t[12]))readKV(i,{a,nr,kr,t[13],t[12],2},std::move(cb),t[39]);
   else readMatrix(i,a,nr,kr,t[13],t[12],2,std::move(cb),t[39],std::move(traffic));
  }
 }
 void stagePackedWeight(uint32_t worker,uint64_t owner,uint64_t source,uint64_t destination,
                        std::function<void(bool)> done){
  Memory::checkH(source,8192);
  taskTraffic[owner].first+=8192;
  directPackedWeightBytes+=8192;
  workers[worker]->network->readRowsInto(source,1,8192,8192,offsetAddress(worker,destination),
    []{return true;},[]{return false;},
    [this,done=std::move(done)]{lastProgress=cycle;done(true);});
 }
 void consumeLogitsLookahead(uint32_t worker) {
  auto& slot=workers[worker]->logits;
  if(!slot.ready || !slot.consumer)return;
  auto consumer=std::move(slot.consumer);
  slot.ready=false;
  localRead(worker,slot.handle,8192,[consumer](const Bytes& data){consumer(unpack(data,2));});
 }

 ParallelNGemv::WeightLookahead makeLogitsLookahead(uint32_t worker,const Task& task) {
  return {
   [this,worker,task](uint32_t tile,uint32_t k,std::function<void()> done){
    auto& w=*workers[worker];
    if(!w.network->prefetchHeadroom())return false;
    auto& slot=w.logits;
    if(!slot.handle){
     std::vector<uint64_t> handles;
     uint64_t grant=cycle;
     if(reserveTask(worker,task[39],"logits_prefetch",{{8192,LTCMManager::Use::Weight}},
                    1,1,handles,grant)!=LTCMManager::ReserveResult::Granted)return false;
     slot.handle=handles.front();
    }
    slot.traffic=std::make_shared<NetworkMemory::Priority>(NetworkMemory::Priority::Prefetch);
    const auto columns=std::min<uint64_t>(64,task[8]-tile*64);
    const auto width=std::min<uint64_t>(64,task[9]-k*64);
    readWeight(worker,task,tile,k,1,[this,worker,columns,width,done](const Bytes& raw){
     Bytes packed(8192,0);
     for(uint64_t column=0;column<columns;++column)
      std::copy_n(raw.begin()+column*width*2,width*2,packed.begin()+column*128);
     auto& slot=workers[worker]->logits;
     localWrite(worker,slot.handle,packed,[this,worker,done]{
      workers[worker]->logits.ready=true;
      done();
      consumeLogitsLookahead(worker);
     });
    },slot.traffic);
    return true;
   },
   [this,worker](ParallelNGemv::Loaded consumer){
    auto& slot=workers[worker]->logits;
    *slot.traffic=NetworkMemory::Priority::Demand;
    slot.consumer=std::move(consumer);
    consumeLogitsLookahead(worker);
   }
  };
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
      localWrite(i,scratchB(i),packed,[this,i,tiles,cb]{
       localRead(i,scratchB(i),tiles*8192,[cb](const Bytes& bytes){cb(unpack(bytes,2));});});
     });
   };
  w.parallel->start((t[8]+63)/64,(t[9]+63)/64,
   [this,i,t](uint32_t kt,ParallelNGemv::Loaded cb){
    uint64_t count=std::min<uint64_t>(64,t[9]-kt*64);
    readMatrix(i,t[4]+kt*64*t[11],1,count,t[10],t[11],2,[this,i,cb](const Bytes& b){
     Bytes a(128,0);std::copy(b.begin(),b.end(),a.begin());
     localWrite(i,scratchA(i),a,[this,i,cb]{localRead(i,scratchA(i),128,[cb](const Bytes& bytes){cb(unpack(bytes,2));});});
    });
   },
   [this,i,t](uint32_t nt,uint32_t kt,uint32_t slot,ParallelNGemv::Loaded cb){
    const auto destination=scratchB(i)+slot*8192;
    uint64_t nr=std::min<uint64_t>(64,t[8]-nt*64),kr=std::min<uint64_t>(64,t[9]-kt*64);
    readWeight(i,t,nt,kt,1,
     [this,i,nr,kr,destination,cb](const Bytes& b){
      Bytes packed(8192,0);for(uint64_t n=0;n<nr;++n)std::copy_n(b.begin()+n*kr*2,kr*2,packed.begin()+n*128);
      localWrite(i,destination,packed,[this,i,destination,cb]{
       localRead(i,destination,8192,[cb](const Bytes& bytes){cb(unpack(bytes,2));});});
     });
   },
   [this,i,t](const Values& values,std::function<void()> done){
    require(values.size()==((t[8]+63)/64)*64,"parallel output shape mismatch");
    releaseGemmWorkspace(i,t);
    writeResult(i,Values(values.begin(),values.begin()+t[8]),t[6],1,t[8],t[14],t[15],2,std::move(done));
   },[this,i,t]{
    auto& w=*workers[i];
    if(logitsPrefetch && t[2]==0 && (t[31]&4)){
     const auto& stats=w.parallel->lookaheadStats();
     std::printf("[HYBRID_LOGITS_LOOKAHEAD] core=%u task=%llu issued=%llu timely=%llu late=%llu early_cycles=%llu exposed_cycles=%llu\n",
       i,(unsigned long long)t[39],(unsigned long long)stats.issued,(unsigned long long)stats.timely,
       (unsigned long long)stats.late,(unsigned long long)stats.earlyCycles,(unsigned long long)stats.exposedCycles);
    }
    if(w.logits.handle){
     w.allocator->close(w.logits.handle);
     w.logits={};
    }
    finishTask(i);
   },t[31]==3,(t[31]&4)!=0,batchGemmWeights(t)?batchWeight:ParallelNGemv::WeightBatch{},
   logitsPrefetch && t[2]==0 && (t[31]&4)?makeLogitsLookahead(i,t):ParallelNGemv::WeightLookahead{});
 }
 void attentionInput(uint32_t i,const Task&t,uint64_t kt,uint64_t count,Memory::Read cb){
  uint64_t a=t[4]+kt*64*t[11];
  if(qReuse&&t[2]==0&&t[16]==1&&t[7]*count*2<=8192)readKV(i,{a,t[7],count,t[10],t[11],2},std::move(cb),t[39]);
  else readMatrix(i,a,t[7],count,t[10],t[11],2,std::move(cb),t[39],{},
                  !requiredReaders.empty() && requiredReaders[t[39]]);
 }
 bool cacheableFfnInput(const Task&t)const{
  const char* kw=std::getenv("GOLEM_REUSE_WINDOW_K_TILES");
  return ffnPinInput&&t[2]==0&&t[3]==1&&!t[31]&&t[16]==0&&t[38]&&t[7]==64&&t[9]==2048&&t[14]==16384&&(!kw||std::atoi(kw)==32);
 }
 void planInputReuse(){
  constexpr uint8_t consumes=1, produces=2;
  graphInputReuse.resize(tasks.size());
  std::vector<uint64_t> previous(managers.workers(),UINT64_MAX);
  for(uint64_t id=0;id<tasks.size();++id){
   const auto& task=tasks[id];
   if(secondary(task))continue;
   auto& prior=previous[task[1]];
   const bool compatible=teAttention(task) && !task[16] && !task[31] && !task[33] &&
       task[7] && task[7]<=64 && task[9]==64*PrefillInputCache::tiles && task[11]==2 &&
       task[10]>=2*task[9] && (requiredReaders.empty() || !requiredReaders[id]) &&
       (peerByReader.empty() || peerByReader[id]==SIZE_MAX);
   if(!compatible){prior=UINT64_MAX;continue;}
   if(prior!=UINT64_MAX){
    const auto& first=tasks[prior];
    if(PrefillInputCache::Key{first[4],first[7],first[9],first[10],first[11]}==
       PrefillInputCache::Key{task[4],task[7],task[9],task[10],task[11]}){
     graphInputReuse[prior]|=produces;
     graphInputReuse[id]|=consumes;
    }
   }
   prior=id;
  }
 }
 bool cacheablePrefillInput(const Task& task,uint64_t id) const {
  return graphInputReuse.empty()?cacheableFfnInput(task):graphInputReuse[id]!=0;
 }
 bool retainPrefillInput(const Task& task) const {
  return graphInputReuse.empty()?cacheableFfnInput(task):(graphInputReuse[task[39]]&2)!=0;
 }
 struct PrefillInputCounts {
  uint64_t hbm=0, gap=0, packed=0, strided=0, mixed=0, unsupported=0;
  uint64_t required=0, retained=0;
 };

 bool stagePrefillInput(uint32_t i,const Task& t,uint32_t kt,uint64_t dst,
                        bool allowResident,bool fallbackAllowed,PrefillInputCounts& counts,
                        std::function<bool()> demand,
                        std::function<bool()> predecessorPending,
                        std::function<void(uint64_t)> ready){
  constexpr uint64_t rowBytes=128;
  if(t[11]!=2 || (uint64_t(kt)+1)*64>t[9]){
   if(fallbackAllowed)++counts.unsupported;
   return false;
  }
  const uint64_t source=t[4]+uint64_t(kt)*rowBytes;
  const auto placement=prefillInputPlacement(residentLive[i],source,t[7],t[10]);
  using Source=PrefillInputSource;
  if(placement.source==Source::PackedLtcm && allowResident){
   ++counts.packed;
   residentReadBytes+=t[7]*rowBytes;
   ready(localAddress(i,placement.local));
   return true;
  }
  if(placement.source==Source::PackedLtcm || placement.source==Source::StridedLtcm ||
     placement.source==Source::Mixed){
   if(fallbackAllowed){
    if(placement.source==Source::PackedLtcm)++counts.retained;
    else if(placement.source==Source::StridedLtcm)++counts.strided;
    else ++counts.mixed;
   }
   return false;
  }
  if(!requiredReaders.empty() && requiredReaders[t[39]]){
   if(fallbackAllowed)++counts.required;
   return false;
  }
  if(placement.source==Source::HbmInRowGaps){
   if(precisePrefillA || fallbackAllowed)++counts.gap;
   if(!precisePrefillA)return false;
  }else ++counts.hbm;
  const auto id=t[39];
  const bool first=!timeline.empty() && timeline[id].dispatched && !timeline[id].firstRead;
  if(first)timeline[id].firstRead=cycle;
  taskTraffic[id].first+=t[7]*rowBytes;
  workers[i]->network->readRowsInto(source,t[7],rowBytes,t[10],dst,std::move(demand),
    std::move(predecessorPending),
    [this,id,first,dst,ready=std::move(ready)]{
     if(first)timeline[id].firstAck=cycle;
     lastProgress=cycle;
     ready(dst);
    });
  return true;
 }
 void gemm(uint32_t i,const Task&t){auto&w=*workers[i];
  const bool kstream=t[33]!=0;require(!kstream||(t[2]==0&&t[16]==0&&t[7]==64&&t[8]==1024),"bad K stream");
  ReuseWindowGemm::Initial partial;
  if(kstream&&(t[33]&2))partial=[this,i](uint32_t nt,ReuseWindowGemm::Loaded cb){localRead(i,0x50000+uint64_t(nt)*16384,16384,[cb](const Bytes&b){cb(true,unpack(b,4));});};
  const bool pinInput=cacheablePrefillInput(t,t[39]);
  const std::array<uint64_t,5> key{t[4],t[7],t[9],t[10],t[11]};
  const auto aHandle=scratchA(i);
  const bool inputHit=pinInput&&w.inputCacheValid&&w.inputCacheKey==key&&
      (graphInputReuse.empty() || (aHandle && aHandle==w.inputCacheHandle));
  w.inputCacheValid=false;w.inputCacheTracking=pinInput;if(pinInput)w.inputCacheKey=key;
  const bool trackTiles=trackPrefillInputTiles && pinInput && t[11]==2 && t[10]>=2*t[9];
  if(trackTiles)w.inputTileCache.begin(key,inputHit);
  const uint64_t inputGeneration=w.inputCacheGeneration;
  std::function<uint64_t(uint32_t)> directInput;
  ReuseWindowGemm::InputReady inputReady;
  ReuseWindowGemm::InputCaptured inputCaptured;
  if(trackTiles)inputCaptured=[this,i](uint32_t tile,bool){workers[i]->inputTileCache.capture(tile);};
  PeerDestination* peerDestination=nullptr;
  const bool consumeKWindow=prefillKWindowOrder(t[39]);
  const bool streamScratch=streamPrefillTiles && t[2]==0 && !t[16] && !t[33];
  if(streamScratch && !gemmInputTiles[t[39]].pendingWriters.empty()){
   const auto* tiles=&gemmInputTiles[t[39]];
   inputReady=[tiles](uint32_t kt){return tiles->pendingWriters.at(kt)==0;};
  }
  if(inputHit)directInput=[base=localAddress(i,scratchA(i)),rows=t[7]](uint32_t kt){return base+uint64_t(kt)*rows*128;};
  auto aBase=scratchA(i);
  if(auto* group=peerGroup(peerByReader,t[39]);group && group->state==PeerActivation::Local){
   const auto side=peerSide(*group,i);
   peerDestination=&group->destinations[side];
   require(group->transferBytes==peerInputBytes || (streamPeerDown && peerDownCanStart(*group)),
           "peer Down issued before activation was ready");
   aBase=peerDestination->handles.front();
   directInput=[this,peerDestination](uint32_t kt){return peerTileAddress(*peerDestination,kt);};
   if(streamPeerDown)
    inputReady=[peerDestination](uint32_t kt){return peerDestination->written.at(kt)==peerTileRowsReady;};
   if(!timeline.empty() || consumeKWindow)
    inputCaptured=[this,i,peerDestination](uint32_t kt,bool last){
     require(peerDestination->written.at(kt)==peerTileRowsReady,"Down read an incomplete activation tile");
     peerDestination->lastTileRead[kt]=cycle;
     if(peerDestination->windowed && last){
      const auto segment=peerTileSegment(*peerDestination,kt);
      if(++peerDestination->finalReads[segment]==peerSegmentTiles)
       advancePeerInput(i,*peerDestination,segment);
     }
    };
  }
  ReuseWindowGemm::StageInput stageInput;
  ReuseWindowGemm::Release releaseInput;
  std::shared_ptr<PrefillInputCounts> inputCounts;
  uint64_t priorDirectBytes=0,priorSpecFragments=0,priorOverlapFragments=0;
  if(directPrefillA && streamScratch && !directInput){
   inputCounts=std::make_shared<PrefillInputCounts>();
   stageInput=[this,i,t,pinInput,trackTiles,inputCounts](uint32_t kt,uint64_t dst,bool fallbackAllowed,
                                  std::function<bool()> demand,
                                  std::function<bool()> predecessorPending,
                                  std::function<void(uint64_t)> ready){
    const bool submitted=stagePrefillInput(i,t,kt,dst,!pinInput,fallbackAllowed,*inputCounts,std::move(demand),
                             std::move(predecessorPending),std::move(ready));
    if(submitted && trackTiles)workers[i]->inputTileCache.start(kt);
    return submitted;
   };
   const auto id=t[39];
   const bool sharedInput=!projectionByReader.empty() && projectionByReader[id]!=SIZE_MAX &&
       projectionGroups[projectionByReader[id]].state==ProjectionGroup::Local;
   if(!pinInput && !sharedInput && !(windowResidency && requiredReaders[id]))
    releaseInput=[this,i,id]{
     auto& storage=workers[i]->primaryStorage;
     require(storage.task==id,"early release of a foreign GEMM input");
     releaseScratch(i,id,storage.a,"gemm_a");
    };
   priorDirectBytes=w.network->directReadBytes();
   priorSpecFragments=w.network->speculativeReadFragments();
   priorOverlapFragments=w.network->overlappingReadFragments();
  }
  const bool usingDirectStage=bool(stageInput);
  ReuseWindowGemm::OperandTrace operandTrace;
  if(downTrace && peerDestination){
   operandTrace=[i,id=t[39],peerDestination](const ReuseWindowGemm::OperandTiming& tile){
    std::printf("[PREFILL_DOWN_OPERANDS] worker=%u task=%llu nt=%u kt=%u demand=%llu "
                "prev_mac_done=%llu a_write=%llu a_read=%llu b_issue=%llu b_write=%llu "
                "b_read=%llu launch=%llu\n",
                i,(unsigned long long)id,tile.nt,tile.kt,(unsigned long long)tile.demand,
                (unsigned long long)tile.previousMacDone,
                (unsigned long long)peerDestination->tileWriteAck[tile.kt],
                (unsigned long long)tile.aRead,(unsigned long long)tile.bIssue,
                (unsigned long long)tile.bWrite,(unsigned long long)tile.bRead,
                (unsigned long long)tile.launch);
   };
  }
  const bool shared=sharedTasks.count(t[39]);w.shareFinished=false;if(shared){
   if(dynamicLtcm && w.primaryStorage.cohort)w.weightShare->setScratch(w.primaryStorage.cohort);
   w.weightShare->begin(uint32_t(t[5]));
  }std::vector<uint32_t>tiles((t[8]+63)/64);for(uint32_t n=0;n<tiles.size();++n)tiles[n]=n;
  w.gemm->start(t[7],(t[9]+63)/64,tiles,localAddress(i,aBase),localAddress(i,scratchB(i)),localAddress(i,dynamicLtcm?w.primaryStorage.c:0xa0000),
   [this,i,t,trackTiles](uint32_t kt,ReuseWindowGemm::Loaded cb){uint64_t count=std::min<uint64_t>(64,t[9]-kt*64);
    if(trackTiles)workers[i]->inputTileCache.start(kt);
    attentionInput(i,t,kt,count,[=](const Bytes&b){auto x=unpack(b,2);Values padded(t[7]*64,0);for(uint32_t r=0;r<t[7];++r)std::copy_n(x.begin()+r*count,count,padded.begin()+r*64);cb(true,padded);});},
   [](uint32_t nt,uint32_t kt){return (uint64_t(nt)<<32)|kt;},
   [this,i,t](uint32_t nt,const Values&v){uint64_t count=std::min<uint64_t>(64,t[8]-nt*64);Values out(t[7]*count);
    for(uint32_t r=0;r<t[7];++r)std::copy_n(v.begin()+r*64,count,out.begin()+r*count);
    if(t[33]&1){localWrite(i,0x50000+uint64_t(nt)*16384,pack(out,4),[this,i]{workers[i]->gemm->resumeOutput();});return;}
    if((nt+1)*64>=t[8])releaseGemmWorkspace(i,t);
    writeResult(i,out,t[6]+nt*64*t[15],t[7],count,t[14],t[15],t[26],[this,i]{workers[i]->gemm->resumeOutput();});},
   [this,i,t,pinInput,inputHit,trackTiles,key,inputGeneration,peerDestination,streamScratch,
    usingDirectStage,inputCounts,priorDirectBytes,priorSpecFragments,priorOverlapFragments](bool ok){require(ok,"ReuseWindowGemm failed");
    if(usingDirectStage){
     const auto& w=*workers[i];
     std::printf("[PREFILL_DIRECT_A] task=%llu worker=%u staged=%llu fallback=%llu hbm_bytes=%llu ahead_fragments=%llu overlap_fragments=%llu\n",
                 (unsigned long long)t[39],i,(unsigned long long)w.gemm->stagedInputTiles(),
                 (unsigned long long)w.gemm->legacyInputTiles(),
                 (unsigned long long)(w.network->directReadBytes()-priorDirectBytes),
                 (unsigned long long)(w.network->speculativeReadFragments()-priorSpecFragments),
                 (unsigned long long)(w.network->overlappingReadFragments()-priorOverlapFragments));
     const auto& counts=*inputCounts;
     require(counts.hbm+counts.gap+counts.packed+counts.strided+counts.mixed+counts.unsupported+
             counts.required+counts.retained==w.gemm->stagedInputTiles()+w.gemm->legacyInputTiles(),
             "Prefill A source counts do not match transferred tiles");
     std::printf("[PREFILL_A_SOURCE] task=%llu hbm=%llu gap=%llu packed=%llu strided=%llu mixed=%llu unsupported=%llu required=%llu retained=%llu\n",
                (unsigned long long)t[39],(unsigned long long)counts.hbm,(unsigned long long)counts.gap,
                (unsigned long long)counts.packed,(unsigned long long)counts.strided,(unsigned long long)counts.mixed,
                (unsigned long long)counts.unsupported,(unsigned long long)counts.required,
                (unsigned long long)counts.retained);
    }
    if(peerDestination){
     peerDestination->firstLaunch=workers[i]->gemm->firstLaunchCycle();
     peerDestination->inputWait=workers[i]->gemm->inputReadyWait();
    }
    if(streamScratch)
     std::printf("[PREFILL_TILE_GEMM] task=%llu worker=%u first_launch=%llu input_wait=%llu\n",
                 (unsigned long long)t[39],i,(unsigned long long)workers[i]->gemm->firstLaunchCycle(),
                 (unsigned long long)workers[i]->gemm->inputReadyWait());
    if(pinInput){auto& worker=*workers[i];worker.inputCacheKey=key;
     if(!graphInputReuse.empty())worker.inputCacheHandle=scratchA(i);
     worker.inputCacheValid=trackTiles?worker.inputTileCache.complete():worker.inputCacheGeneration==inputGeneration;
     if(trackTiles)std::printf("[PREFILL_A_TILE_REUSE] task=%llu hit=%u retained=%u invalidated_mask=%u\n",
       (unsigned long long)t[39],inputHit?1:0,worker.inputCacheValid?1:0,worker.inputTileCache.invalidated());
     const auto bytes=t[7]*t[9]*2;
     std::printf("[HYBRID_FFN_A_REUSE] core=%u task=%llu hit=%u retained_bytes=%llu saved_hbm_bytes=%llu capacity_added=0\n",
       i,(unsigned long long)t[39],inputHit?1:0,(unsigned long long)bytes,(unsigned long long)(inputHit?bytes:0));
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
    if(directPackedWeights && t[38] && t[2]==0 && !t[16] && nr==64 && kr==64 &&
       workers[i]->prefillWeight.task!=t[39]){
     stagePackedWeight(i,t[39],t[5]+uint64_t(nt)*64*t[13]+uint64_t(kt)*8192,dst,std::move(cb));
     return;
    }
    // Packed B tile is column-major: each CU receives one output column.
    readWeight(i,t,nt,kt,1,[=](const Bytes&b){Bytes packed(8192,0);for(uint64_t n=0;n<nr;++n)std::copy_n(b.begin()+n*kr*2,kr*2,packed.begin()+n*128);
      localWrite(i,offsetAddress(i,dst),packed,[cb]{cb(true);});});
   },{},{},0,downBReadOrder && peerDestination,std::move(inputReady),false,{},ReuseWindowGemm::Semantics(t[16]),(t[33]&1)?4:2,dynamicLtcm,
   std::move(inputCaptured),streamScratch,std::move(stageInput),std::move(releaseInput),consumeKWindow,
   std::move(operandTrace),downPrivateC && peerDestination,
   peerDestination?peerDestination->privateCTiles:0);
 }
 void softmax(uint32_t i,const Task&t){
  if(t[2]==0&&t[38])for(const auto& r:residentLive[i]){
   if(r.address==t[4]&&r.rows==t[7]&&r.cols==t[8]&&r.elem==4){
    issueSoftmax(i,t,r.local);return;
   }
  }
  readMatrix(i,t[4],t[7],t[8],t[10],t[11],4,[this,i,t](const Bytes&b){
   const auto scratch=dynamicLtcm?storageFor(i,t).score:0x110000;
   localWrite(i,scratch,b,[this,i,t,scratch]{issueSoftmax(i,t,scratch);});
  },t[39]);
 }
 void issueSoftmax(uint32_t i,const Task&t,uint64_t scoreLocal){
  AttentionTileRequest r;r.tag=t[23];r.jobId=t[23];r.onlineHeadIndex=0;r.localScoreAddr=localAddress(i,scoreLocal);r.rows=t[7];r.cols=t[8];r.headDim=t[20];r.kvTileIndex=t[21];r.numKvTiles=t[22];r.keyBegin=t[24];r.globalRowBegin=t[25];r.causal=true;r.firstTileForJob=t[21]==0;
  const char* directPEnv=std::getenv("GOLEM_ATTENTION_PACKED_P_OUTPUT");
  if(real && packedLocal && directPEnv && std::strcmp(directPEnv,"0")!=0) {
   auto range=residency.equal_range(t[39]);
   auto it=std::find_if(range.first,range.second,[&](const auto& entry){const auto& x=entry.second;
    return x.covers(t[6],t[7],t[8],t[14],t[15],2) && x.offset(t[6])==0 &&
     (t[8]==1||x.offset(t[6]+t[15])==2) && (t[7]==1||x.offset(t[6]+t[14])==t[8]*2);});
   if(it!=range.second)r.localPackedPAddr=localAddress(i,it->second.local);
  }
  if(concurrent)event("attention_sfu_begin",t[39],i);
  require(workers[i]->sfu->issueAttentionTile(r,[this,i,t,scoreLocal,packedP=r.localPackedPAddr](bool ok,const AttentionTileResult&result){require(ok,"attention SFU failed");if(concurrent)event("attention_sfu_end",t[39],i);
   Values scale(t[7]*t[20]);for(uint32_t row=0;row<t[7];++row)std::fill_n(scale.begin()+row*t[20],t[20],result.oldOutputScale[row]);
   if(packedP) {
    require(result.observedPackedP.size()==t[7]*t[8]*2,"packed P observation size");
    auto range=residency.equal_range(t[39]);auto it=std::find_if(range.first,range.second,[&](const auto& entry){return entry.second.address==t[6];});
    require(it!=range.second,"packed P lifetime missing");const auto resident=it->second;auto& live=residentLive[i];
    if(!onlineReuse&&!dynamicLtcm)live.erase(std::remove_if(live.begin(),live.end(),[&](const ResidentTensor& old){const bool overlap=old.task!=resident.task && old.local<resident.local+resident.size() && resident.local<old.local+old.size();if(overlap)memoryEvent("resident_release",i,old.task,old.address,old.local,old.size());return overlap;}),live.end());
    live.push_back(resident);
    memoryEvent("resident_acquire",i,resident.task,resident.address,resident.local,resident.size());
    memoryEvent("resident_publish",i,resident.task,resident.address,resident.local,resident.size());
    // Validation-only evidence. PV still reads the ACKed physical LTCM bytes.
    std::array<uint64_t,6> header{t[6],t[7],t[8],t[14],t[15],2};
    residentEvidence.write((char*)header.data(),48);residentEvidence.write((char*)result.observedPackedP.data(),result.observedPackedP.size());residentEvidence.flush();
    residentWriteBytes+=result.observedPackedP.size();lastProgress=cycle;
    if(((scoreLocal & ~LTCMManager::offsetMask))!=((packedP & ~LTCMManager::offsetMask)))releaseSoftmaxScore(i,t,scoreLocal);
    writeResult(i,scale,t[27],t[7],t[20],t[20]*2,2,2,[this,i,t]{if(concurrent&&asyncSoftmax[i].active&&asyncSoftmax[i].task[39]==t[39])asyncSoftmax[i].done=true;else finishTask(i);},t[39]);
    return;
   }
   localRead(i,scoreLocal,t[7]*t[8]*4,[this,i,t,scale,scoreLocal](const Bytes&b){
    releaseSoftmaxScore(i,t,scoreLocal);
    writeResult(i,unpack(b,4),t[6],t[7],t[8],t[14],t[15],2,[this,i,t,scale]{
     writeResult(i,scale,t[27],t[7],t[20],t[20]*2,2,2,[this,i,t]{if(concurrent&&asyncSoftmax[i].active&&asyncSoftmax[i].task[39]==t[39])asyncSoftmax[i].done=true;else finishTask(i);},t[39]);},t[39]);
   });
  }),"attention admission rejected");
 }
 void retire(uint32_t i){
  auto&w=*workers.at(i);auto&t=w.task;require(w.busy&&w.replySent,"unexpected completion");
  lastProgress=cycle;managers.complete(i,w.generation);
  if(optimized){uint64_t id=t[39];memoryEvent("task_complete",i,id);require(!taskFinished[id],"duplicate DAG completion");taskFinished[id]=true;++finishedTasks;if(t[2]==0){require(prefillRemaining,"Prefill count underflow");--prefillRemaining;}
   auto& weight=w.prefillWeight;
   if(weight.task==id){
    require(!weight.demanded,"retired GEMM with a pending first-weight read");
    std::printf("[PREFILL_FIRST_WEIGHT_UNUSED] worker=%u task=%llu bytes=%u\n",
        i,(unsigned long long)id,weight.tiles*8192);
    if(weight.ready)closePrefillWeight(i);
    else weight.discard=true;
   }
   retirePrefillKVReader(i,t);
   if(dynamicLtcm)completeDynamic(i,t);
   else if(onlineReuse)completeReuse(i,id);
   else {auto& live=residentLive[i];for(auto it=live.begin();it!=live.end();){if(taskFinished[it->last]){memoryEvent("resident_release",i,it->task,it->address,it->local,it->size());memoryEvent("resident_reclaim",i,it->task,it->address,it->local,it->size());it=live.erase(it);}else ++it;}}
   satisfySuccessors(id,"DAG dependency underflow");
   recordRetire(t,w.submitted,w.start,w.computeEnd);
  }
  trace<<t[0]<<','<<i<<','<<i/4<<','<<t[2]<<','<<t[3]<<','<<t[23]<<','<<t[30]<<','<<w.submitted<<','<<w.start<<','<<w.computeEnd<<','<<cycle<<','<<(concurrent?taskTraffic[t[39]].first:reads(w)-w.r)<<','<<(concurrent?taskTraffic[t[39]].second:writes(w)-w.w)<<','<<(t[3]==1&&!t[31]?w.gemm->windows():0)<<','<<(t[3]==1?(t[31]?w.parallel->launches():w.gemm->launches()):0)<<','<<t[31]<<','<<(t[31]?w.parallel->maxTus():0)<<','<<(t[31]?w.parallel->slotHighWater():0)<<','<<(t[31]?w.parallel->launchMask():0)<<','<<(t[31]?w.parallel->completionMask():0)<<'\n';trace.flush();w.busy=false;
  if(t[3]==6){
   event("token_ready",t[30],i);
   if(prefillSubmit && t[30]==0) prefillSubmit->send(new PrefillSubmitEvent);
  }
 }
 bool secondary(const Task&t)const{return concurrent&&t[2]==0&&(t[3]==4||(deep&&t[3]==2));}
 bool teAttention(const Task&t)const{return concurrent&&t[2]==0&&t[3]==1&&(t[16]==1||(deep&&t[16]==2)||(ffnProducerPipeline&&t[16]==0));}
 void configureNormColumns(uint32_t worker,const Task& task,SFUVectorRequest& request){
  const auto id=task[39];
  if(normTileWriter.empty() || !normTileWriter[id])return;
  const auto* exchange=exchangeFor(id);
  // Live replicas publish the complete view together. The early path can use
  // an admitted same-worker view or individually acknowledged HBM writes.
  if(exchange && exchange->state==Exchange::Local)return;
  ++normTileTasks;
  request.writeColumns=[this,worker,id](size_t column,size_t width,const Values& values,Memory::Done drained){
   const auto& task=tasks[id];
   Bytes bytes(task[7]*width*2);
   for(size_t row=0;row<task[7];++row){
    for(size_t j=0;j<width;++j){
     const auto fp16=golem_float_to_fp16(static_cast<float>(values[row*task[8]+column+j]));
     std::memcpy(bytes.data()+2*(row*width+j),&fp16,2);
    }
   }
   writeMatrix(worker,task[6]+column*2,task[7],width,task[14],2,2,std::move(bytes),
       [this,id,column,width,drained=std::move(drained)]{
     const uint32_t begin=column/64,end=(column+width)/64;
     require(normPublishedTiles[id]==begin,"out-of-order RMSNorm tile publication");
     normPublishedTiles[id]=end;
     completeGemmInputDependency(id,begin,end);
     std::printf("[PREFILL_NORM_TILES] task=%llu first=%u last=%u ack=%llu\n",
                 (unsigned long long)id,begin,end,(unsigned long long)cycle);
     drained();
    },id);
  };
 }
 void asyncSfu(uint32_t i,const Task&t){
  if(t[3]==4){softmax(i,t);return;}
  require(deep&&t[3]==2,"invalid secondary opcode");
  readVectorInput(i,t,[this,i,t](const Bytes&b){
   auto input=unpack(b,2);uint64_t rows=(t[16]==1||t[16]==3||t[16]==4||t[16]==6)?t[7]:1;
   readMatrix(i,t[5],rows,t[8],t[12],t[13],2,[this,i,t,input](const Bytes&coef){
    Values coefficients=unpack(coef,2);std::vector<uint32_t>positions(t[7]);for(uint32_t r=0;r<t[7];++r)positions[r]=r;
    SFUVectorRequest req;req.op=SFUVectorOp(t[16]);req.input=&input;req.coefficients=&coefficients;req.positions=&positions;req.rowWidth=t[8];req.activeWidth=t[8];req.coefficientStride=t[8];
    configureNormColumns(i,t,req);
    auto&a=asyncSoftmax[i];a.vr={};require(workers[i]->sfu->issueVectorOp(req,&a.vr),"async vector rejected");a.vectorPending=true;
   },t[39]);
  });
 }
 void dispatchSoftmax(const Task&t){
  if(estimateExchangeWindow || timedPrefillWeight || timedPrefillKV)exchangeTaskSubmitted[t[39]]=cycle;
  if(!timeline.empty())timeline[t[39]].dispatched=true;
  uint32_t i=t[1];auto&a=asyncSoftmax[i];require(!a.active,"Softmax lane busy");
  managers.begin(i,Mode(t[2]),managers.generation(),true);a={};a.active=true;a.task=t;a.submitted=cycle;a.generation=managers.generation();
  if(!real){a.start=cycle;asyncSfu(i,t);return;}
  ControlTransportMessage m;m.kind=ControlTransportMessageKind::HybridDispatch;m.workerCore=i;m.jobId=a.generation;
  m.tensorPayload.resize(sizeof(t));std::memcpy(m.tensorPayload.data(),&t,sizeof(t));require(managerMemory[i/4]->sendControlMessage(i,m),"softmax dispatch rejected");
 }
 void retireSoftmax(uint32_t i){
  auto&a=asyncSoftmax[i];auto&t=a.task;uint64_t id=t[39];require(a.active&&a.reply&&!taskFinished[id],"duplicate Softmax completion");
  memoryEvent("task_complete",i,id);managers.complete(i,a.generation);taskFinished[id]=true;++finishedTasks;--prefillRemaining;
  if(dynamicLtcm)completeDynamic(i,t);
  else if(onlineReuse)completeReuse(i,id);
  satisfySuccessors(id,"Softmax DAG underflow");
  recordRetire(t,a.submitted,a.start,a.end);
  trace<<t[0]<<','<<i<<','<<i/4<<','<<t[2]<<','<<t[3]<<','<<t[23]<<','<<t[30]<<','<<a.submitted<<','<<a.start<<','<<a.end<<','<<cycle<<','<<taskTraffic[id].first<<','<<taskTraffic[id].second<<",0,0,0,0,0,0,0\n";trace.flush();a.active=false;lastProgress=cycle;
 }
 void dispatch(const Task&t){
  if(!gemmInputTiles.empty())gemmInputTiles[t[39]].dispatched=true;
  if(streamPeerDown)
   if(auto* group=peerGroup(peerByReader,t[39]);group && group->state==PeerActivation::Local)
    group->destinations[peerSide(*group,t[1])].dispatched=true;
  if(estimateExchangeWindow || timedPrefillWeight || timedPrefillKV){
   exchangeTaskSubmitted[t[39]]=cycle;
   exchangePrimaryTask[t[1]]=t[39];
  }
  if(!timeline.empty())timeline[t[39]].dispatched=true;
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
   }else if(m.kind==ControlTransportMessageKind::HybridActivationData ||
            m.kind==ControlTransportMessageKind::HybridActivationAck){
    receivePeerActivation(receiver,m);
   }else if(m.kind==ControlTransportMessageKind::HybridExchangeData ||
            m.kind==ControlTransportMessageKind::HybridExchangeAck){
    receiveExchange(receiver,m);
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
  if(prefillSubmit && !prefillSubmitted) return false;
  if(prefillSubmit && !started) lastProgress=c;
  for(uint32_t i=0;i<workers.size();++i){auto&w=*workers[i];
   if(dynamicLtcm){
    w.allocator->tick(c);
    if(windowResidency && !closingWindows[i].empty())recordWindowReleases(i,c);
    w.mappedMemory->tickTranslations(c);
    if(occupancySamples.is_open() && (c==1 || c%4096==0)){
     occupancySamples<<c<<','<<i<<','<<residentBytes(i)<<',';
     w.allocator->directorySnapshot(occupancySamples);
     w.allocator->frameSnapshot(occupancySamples);
     occupancySamples<<'\n';
    }
   }
   if(real)w.network->tick(c,decodeMode,w.workspaceWaitTask!=UINT64_MAX);else w.fixture->tick(c);w.te->tick(c);w.gemm->tick(c);w.parallel->tick(c);if(w.weightShare){w.weightShare->tick();
    if(w.shareFinished&&w.weightShare->release(uint32_t(w.task[5]))){w.weightShare->trace(uint32_t(w.task[5]));w.shareFinished=false;finishTask(i);}}

   if(w.vectorPending&&w.vr.completed&&getCurrentSimCycle()>=w.vr.readyTick){w.vectorPending=false;auto t=w.task;
    if(t[3]==9 && !w.fusedNormPhase){fusedNorm(i,t,w.vr.values);continue;}
    writeResult(i,w.vr.values,t[6],t[7],t[8],t[14],t[15],2,[this,i]{finishTask(i);});}
   if(w.busy&&w.done&&(taskCompletion||memoryIdle(w))&&!w.gemm->active()&&!w.parallel->active()&&!w.te->isBusy()
      && ((!streamPeerDown && !streamPrefillTiles) || !optimized || !remainingDeps[w.task[39]])){
    if(!w.replySent){w.replySent=true;w.computeEnd=cycle;
     if(dynamicWorkerRelease)closeReaders(i,w.task);
     if(real){ControlTransportMessage m;m.kind=ControlTransportMessageKind::HybridComplete;m.workerCore=i;m.jobId=w.generation;
      require(w.ltcm->sendControlMessage(workers.size()+i/4,m),"completion transport rejected");}
     else retire(i);
    }
   }
  }
  if(!verifyDynamicFrames())return false;
  if(concurrent)for(auto& entry:asyncSoftmax){auto i=entry.first;auto&a=entry.second;if(a.active&&a.vectorPending&&a.vr.completed&&getCurrentSimCycle()>=a.vr.readyTick){a.vectorPending=false;auto t=a.task;
   if(!normPublishedTiles.empty() && normPublishedTiles[t[39]]){
    require(normPublishedTiles[t[39]]*64==t[8],"incomplete RMSNorm tile output");
    a.done=true;
   }else writeResult(i,a.vr.values,t[6],t[7],t[8],t[14],t[15],2,[this,i]{asyncSoftmax[i].done=true;},t[39]);
  }if(a.active&&a.done&&!a.reply){a.reply=true;a.end=cycle;
   if(dynamicWorkerRelease)closeReaders(i,a.task);
   if(real){ControlTransportMessage m;m.kind=ControlTransportMessageKind::HybridComplete;m.workerCore=i;m.jobId=a.generation;m.tensorPayload.resize(8);std::memcpy(m.tensorPayload.data(),&a.task.f[39],8);require(workers[i]->ltcm->sendControlMessage(workers.size()+i/4,m),"Softmax reply rejected");}else retireSoftmax(i);
  }}
  serviceReuseCredits();
  serviceReuseSoftware();
  // Process due releases before admitting tasks. All due cycles are ordered
  // because the experiment applies the same delay to every generation.
  while(!pendingReuseReleases.empty() && pendingReuseReleases.front().first<=cycle){
   const auto generation=pendingReuseReleases.front().second;
   pendingReuseReleases.pop_front();
   releaseReuse(tasks[reuseSpans[generation].tensor.task][1],generation);
   lastProgress=cycle;
  }
  if(c-lastProgress>=1000000){
   for(uint32_t i=0;i<workers.size();++i){auto&w=*workers[i];
    if(w.fixture)std::fprintf(stderr,"[HYBRID_STALL_DIAGNOSTIC] core=%u cycle=%llu memory_pending=%zu next_memory_due=%llu te_busy=%u gemv_active=%u\n",i,(unsigned long long)c,w.fixture->queue.size(),(unsigned long long)(w.fixture->queue.empty()?0:w.fixture->queue.front().due),w.te->isBusy(),w.parallel->active());
    if(windowPeerA){
     std::fprintf(stderr,"[PREFILL_A_WINDOW_STALL] worker=%u primary=%llu busy=%u secondary=%llu active=%u allocator_ready=%u wait_task=%llu ready=",
                  i,(unsigned long long)w.primaryStorage.task,w.busy,
                  (unsigned long long)w.secondaryStorage.task,asyncSoftmax[i].active,
                  w.allocator->canReserve(),(unsigned long long)w.workspaceWaitTask);
     for(auto id:ready[i])std::fprintf(stderr,"%llu:%llu ",(unsigned long long)id,
                                     (unsigned long long)remainingDeps[id]);
     std::fprintf(stderr,"\n");
    }
   }
   if(windowPeerA)taskTimeline.flush();
   throw std::runtime_error("hybrid stalled for one million cycles; inspect last completed wave in trace.csv");
  }
  if((optimized?finishedTasks==tasks.size():next==tasks.size())&&drained()&&
     pendingReuseReleases.empty()&&!reuseCreditsPending&&!reuseSoftwarePending){
   if(dynamicLtcm && !drainDynamic()) return false;
   if(reuseMeasureSoftware){
    for(const auto& sample:reuseSoftwareSamples)
     reuseSoftwareTrace<<sample.first<<','<<sample.second<<'\n';
    std::ofstream timer(reuseSoftwareTimerPath);
    require(timer.good(),"cannot open LTCM timer measurements");
    timer<<"elapsed_host_ns\n";
    for(size_t i=0;i<4096;++i){
     const auto begin=std::chrono::steady_clock::now();
     const auto elapsed=std::chrono::steady_clock::now()-begin;
     timer<<std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()<<'\n';
    }
   }
   if(onlineReuse){
    require(reuseReleases==reuseSpans.size() && reuseReservations==reuseReleases,"resident reuse generations did not drain");
    std::printf("[LTCM_ONLINE_REUSE] reservations=%llu reused=%llu releases=%llu blocked_tasks=%llu blocked_task_cycles=%llu release_delay_cycles=%llu\n",
      (unsigned long long)reuseReservations,(unsigned long long)reuseReservationsWithPrior,
      (unsigned long long)reuseReleases,(unsigned long long)reuseBlockedTasks,(unsigned long long)reuseBlockedCycles,
      (unsigned long long)reuseReleaseDelay);
    for(uint32_t worker=0;worker<reuseCreditQueues.size();++worker){
     const auto& queue=reuseCreditQueues[worker];
     require(queue.notifications.empty() && queue.completedTasks.empty() && queue.arrived==queue.applied,
             "resident completion credit queue did not drain");
    std::printf("[LTCM_CREDIT_QUEUE] worker=%u width=%llu depth=%llu peak=%zu peak_staged_tasks=%zu arrived=%llu applied=%llu hw_assist=%u latency=%llu\n",
       worker,(unsigned long long)reuseCreditWidth,(unsigned long long)reuseCreditDepth,
       queue.peak,queue.peakCompletedTasks,(unsigned long long)queue.arrived,(unsigned long long)queue.applied,
       reuseHardwareAssist?1u:(unsigned)0,(unsigned long long)reuseCreditLatency);
    }
    if(reuseCreditWidth)
     std::printf("[LTCM_CREDIT_WAIT] prefill_tasks=%llu prefill_task_cycles=%llu prefill_admission_stall_core_cycles=%llu\n",
       (unsigned long long)reuseCreditBlockedTasks,(unsigned long long)reuseCreditBlockedCycles,
       (unsigned long long)reuseCreditAdmissionStallCycles);
   }
   if(!real){std::ofstream f(output,std::ios::binary);f.write((char*)HBM::data.data(),HBM::data.size());require(f.good(),"output write failed");}
   if(kvCache)std::printf("[HYBRID_KV_REUSE] hits=%llu misses=%llu prefetches=%llu bytes_per_worker=131072\n",(unsigned long long)kvHits,(unsigned long long)kvMisses,(unsigned long long)kvPrefetches);
   if(directPackedWeights)
    std::printf("[PREFILL_DIRECT_WEIGHT] bytes=%llu\n",(unsigned long long)directPackedWeightBytes);
   event("request_end");trace.flush();if(optimized)std::printf("[HYBRID_RESIDENCY] read_bytes=%llu write_bytes=%llu capacity_bytes_per_worker=%u storage=existing_ltcm only_single_worker_consumers=1\n",(unsigned long long)residentReadBytes,(unsigned long long)residentWriteBytes,dynamicLtcm?2097152u:786432u);
   if(coordinatePrefillLookahead)std::printf("[PREFILL_LOOKAHEAD_ARBITER] contended=%llu kv_attempts=%llu kv_grants=%llu replica_attempts=%llu replica_grants=%llu weight_attempts=%llu weight_grants=%llu activation_attempts=%llu activation_grants=%llu\n",
     (unsigned long long)contendedPrefillOffers,
     (unsigned long long)prefillOfferAttempts[0],(unsigned long long)prefillOfferGrants[0],
     (unsigned long long)prefillOfferAttempts[1],(unsigned long long)prefillOfferGrants[1],
     (unsigned long long)prefillOfferAttempts[2],(unsigned long long)prefillOfferGrants[2],
     (unsigned long long)prefillOfferAttempts[3],(unsigned long long)prefillOfferGrants[3]);
   if(coalescePrefillResidentIO)std::printf("[PREFILL_RESIDENT_IO] row_reads=%llu column_reads=%llu mixed_column_reads=%llu row_writes=%llu column_writes=%llu\n",
     (unsigned long long)residentReadPlans[0],(unsigned long long)residentReadPlans[1],
     (unsigned long long)residentReadPlans[2],(unsigned long long)residentWritePlans[0],
     (unsigned long long)residentWritePlans[1]);
   if(!normTileWriter.empty())std::printf("[PREFILL_NORM_TILE_TASKS] streamed=%llu planned=%zu\n",
       (unsigned long long)normTileTasks,size_t(std::count(normTileWriter.begin(),normTileWriter.end(),true)));
   if(!timeline.empty()){taskTimeline.flush();admissionTimeline.flush();}
   if(kvEvents.is_open()){kvEvents.flush();kvFragments.flush();kvLocalReads.flush();}
   uint64_t totalReads=0,totalWrites=0;for(auto&w:workers){totalReads+=reads(*w);totalWrites+=writes(*w);}
   std::printf("[HYBRID_PASS] workers=%u end_cycle=%llu hbm_read_bytes=%llu hbm_write_bytes=%llu transport=%s\n",managers.workers(),(unsigned long long)cycle,(unsigned long long)totalReads,(unsigned long long)totalWrites,real?"merlin_ramulator2":"interface_model");primaryComponentOKToEndSim();return true;
  }
  if(optimized){
   if(!started){
    if(!requiredPools.empty())checkRequiredPools();
    started=true;
    event("request_begin");
   }
   if(!reserveRequiredPools())return false;
   if(prefillRemaining==0 && finishedTasks<tasks.size() && !decodeMode && drained() && !modePending && !reuseSoftwarePending){
    event("mode_transition_begin",1);managers.switchAll(Mode::Decode,true);decodeMode=true;
    for(uint64_t j=0;j<tasks.size();++j)if(tasks[j][3]==7){taskFinished[j]=true;++finishedTasks;}
    if(real){modePending=workers.size();modeAcked.clear();for(uint32_t i=0;i<workers.size();++i){ControlTransportMessage m;m.kind=ControlTransportMessageKind::HybridMode;m.workerCore=i;m.jobId=managers.generation();require(managerMemory[i/4]->sendControlMessage(i,m),"DAG mode rejected");}}
    else event("mode_transition_end",1);
   }
   if(!modePending)balanceVectors();
   if(!modePending)for(uint32_t i=0;i<workers.size();++i)if(!ready[i].empty()){
    if(!reuseSoftwareManagers.empty() && !reuseSoftwareManagers[i/4].pending.empty()) continue;
    if(reuseCreditWidth && !reuseCreditQueues[i].completedTasks.empty()){
     if(!decodeMode) ++reuseCreditAdmissionStallCycles;
     continue;
    }
    auto canDispatch=[&](uint64_t id){
     const auto& t=tasks[id];
     // A cohort may not occupy workers needed by an unfinished peer's producers
     // (notably row-distributed SwiGLU). Leave it ready and run other work first.
     auto inputsReady=[&](uint64_t task){
      if(!remainingDeps[task])return true;
      if(gemmInputCanStart(task))return true;
      const auto* group=streamPeerDown?peerGroup(peerByReader,task):nullptr;
      return group && peerDownCanStart(*group);
     };
     bool peersReady=inputsReady(id);auto peers=sharedPeers.find(id);
     if(peers!=sharedPeers.end())for(auto peer:peers->second)peersReady&=inputsReady(peer);
     if(!peersReady){
      if(!timeline.empty())++timeline[id].cohortDenials;
      return false;
     }
     bool sm=secondary(t);bool qk=teAttention(t);
     if(!(sm?(!asyncSoftmax[i].active&&(!workers[i]->busy||teAttention(workers[i]->task))):(!workers[i]->busy&&(qk||!asyncSoftmax[i].active)))){
      if(!timeline.empty())++timeline[id].laneDenials;
      return false;
     }
     if(onlineReuse && t[2]==(decodeMode?1:0)){
      bool canReuse=reuseReady(id);
      if(peers!=sharedPeers.end())
       for(auto peer:peers->second)canReuse=canReuse && reuseReady(peer);
      if(!canReuse){
       ++reuseBlockedCycles;
       if(!reuseWaiting[id]){reuseWaiting[id]=true;++reuseBlockedTasks;}
       if(reuseCreditWidth && t[2]==0){
        bool readyWithoutQueue=reuseReadyWithoutCreditQueue(id);
        if(peers!=sharedPeers.end())
         for(auto peer:peers->second)readyWithoutQueue=readyWithoutQueue && reuseReadyWithoutCreditQueue(peer);
        if(readyWithoutQueue){
         ++reuseCreditBlockedCycles;
         if(!reuseCreditWaiting[id]){
          reuseCreditWaiting[id]=true;
          ++reuseCreditBlockedTasks;
         }
        }
       }
       return false;
      }
     }
     return !dynamicLtcm || reserveDynamic(i,t,id);
    };
    auto selected=ready[i].end();
    const auto pending=workers[i]->workspaceWaitTask;
    if(pending!=UINT64_MAX && ready[i].count(pending) && canDispatch(pending))
     selected=ready[i].find(pending);
    if(selected==ready[i].end())
     selected=std::find_if(ready[i].begin(),ready[i].end(),
         [&](uint64_t id){return id!=pending && canDispatch(id);});
    if(selected==ready[i].end())continue;
    uint64_t id=*selected;if(tasks[id][2]!=(decodeMode?1:0))continue;
    if(onlineReuse)reserveReuse(i,id);
   ready[i].erase(id);Task t=tasks[id];t.f[39]=id;
   if(delayedExchanges)recordExchangeDispatch(id);
   if(secondary(t))dispatchSoftmax(t);else dispatch(t);
   }
   if(coordinatePrefillLookahead){
    if(prefillRemaining && cycle%32==0)serviceCoordinatedLookahead();
   }else{
    if(delayedExchanges)serviceDeferredExchanges();
    if(!decodeMode && prefillRemaining && cycle%32==0){
     if(timedPrefillKV)serviceTimedPrefillKV();
     if(globalPrefillLookahead || timedPrefillWeight)servicePrefillWeights();
    }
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
 std::map<uint32_t,std::array<KVSlot,16>> kvSlots;
 std::vector<std::map<KVKey,size_t>> prefillKVReaders;
 bool releasePrefillKV=false;
 bool earlyPrefillRelease=false,directPrefillA=false,precisePrefillA=false;
 std::vector<size_t> earlyScoreClosed;
 uint64_t prefillKVReleased=0,prefillKVReleasedBytes=0;
 struct AttentionContinuation {
  uint64_t producer,consumer;
  uint64_t firstDenied=UINT64_MAX;
  uint64_t directory=0,pages=0,segments=0,busy=0,retries=0,denialCycles=0;
  uint64_t readCycles=0,hbmBytes=0;
  bool local=false;
 };
 bool attentionHeadroom=false,attentionRetry=false,attentionDmaCredit=false,consumerAttention=false;
 std::vector<std::vector<uint64_t>> attentionOutputReaders,attentionGemmFrontier;
 bool protectPrefill=false;
 std::vector<std::vector<size_t>> protectedPeerGroups;
 std::vector<std::vector<uint64_t>> protectedAttention;
 std::vector<size_t> protectedAttentionCursor;
 std::set<uint64_t> attentionPOnly,attentionAttempted;
 unsigned attentionDirectoryHeadroom=16;
 uint64_t attentionRetryCycles=64;
 struct TaskTimeline {
  uint64_t ready=0,lastDependency=UINT64_MAX,grant=0,firstRead=0,firstAck=0;
  uint64_t laneDenials=0,cohortDenials=0,busyDenials=0;
  bool dispatched=false;
 };
 std::vector<TaskTimeline> timeline;
 std::ofstream taskTimeline,admissionTimeline,kvEvents,kvFragments,kvLocalReads;
 bool parallelPrefillVRead=false;
 bool packedPrefillVSource=false;
 bool coalescePrefillResidentIO=false;
 std::array<uint64_t,3> residentReadPlans{};
 std::array<uint64_t,2> residentWritePlans{};
 uint64_t kvAccessId=0,kvFillId=0;
 std::vector<AttentionContinuation> attentionContinuations;
 std::vector<size_t> attentionByProducer,attentionByConsumer;
 std::vector<uint64_t> attentionPartner,attentionPairGrant;
 bool demandAdmission=false,chainAdmission=false,demandFfn=false,logitsPrefetch=false,overlapDownReads=false;
 bool creditRetainedWorkspace=false;
 bool consumerAdmission=false;
 bool splitCProtection=false;
 bool directPackedWeights=false,attentionTileLookahead=false;
 uint64_t directPackedWeightBytes=0;
 uint64_t splitCProtections=0;
 uint64_t peerWindowBudgetDeferrals=0;
 bool globalPrefillLookahead=false;
 bool timedPrefillWeight=false,timedPrefillKV=false;
 bool coordinatePrefillLookahead=false,prefillTileScheduling=false;
 uint64_t contendedPrefillOffers=0;
 std::array<uint64_t,prefillLookaheadKinds> prefillOfferAttempts{},prefillOfferGrants{};
 std::vector<ProjectionGroup> projectionGroups;
 std::vector<size_t> projectionByProducer,projectionByReader;
 std::vector<ResidentGroup> residentGroups;
 std::vector<RequiredPool> requiredPools;
 std::vector<ConsumerWindow> consumerWindows;
 std::vector<size_t> windowByProducer,windowByReader;
 std::vector<std::vector<size_t>> closingWindows;
 bool windowResidency=false;
 std::vector<bool> requiredReaders;
 bool requiredPoolsReady=false;
 size_t requiredChains=0,requiredReadersCompleted=0;
 std::vector<size_t> residentGroupByProducer;
 uint64_t residentExtensions=0;
 uint64_t pipelinedMixedReads=0,pipelinedLocalReads=0;
 bool prefillResidency=false,prefillHandoff=false;
 bool adaptiveHandoff=false;
 uint64_t adaptiveHandoffDeferrals=0;
 std::array<uint64_t,9> adaptiveWindows{};
 std::vector<FfnGroup> ffnGroups;
 std::vector<size_t> ffnGroupByTask;
 bool jointFfnAdmission=false;
 uint64_t ffnJointGrants=0,ffnJointFallbacks=0,ffnJointRetries=0;
 uint64_t ffnDirectoryRejects=0,ffnPageRejects=0,ffnSegmentRejects=0;
 bool dynamicLtcm=false;
 std::ofstream occupancySamples,hbmWriteSamples;
 bool dynamicVerifyFrames=false, dynamicWorkerRelease=false, dynamicDeadlinePrefetch=false;
 bool dynamicBalance=false,dynamicOwnershipTrace=false;
 uint64_t dynamicMovedVectors=0;
 uint64_t dynamicProbeHandle=0;
 unsigned dynamicProbeStage=0;
 std::string dynamicReportPath;
 std::vector<DynamicOutput> dynamicOutputs;
 std::vector<std::vector<size_t>> dynamicConsumers, dynamicByProducer;
 std::set<uint64_t> dynamicFallbackTasks;
 uint64_t dynamicFallbacks=0;
 uint64_t kvPrefetchTimely=0,kvPrefetchLate=0,kvPrefetchUnused=0,kvPrefetchThrottled=0;
 std::map<uint32_t,uint64_t> kvLoadCycles;
 uint64_t kvAge=0,kvHits=0,kvMisses=0,kvPrefetches=0;
 bool taskCompletion=false;bool qReuse=false;bool packedLocal=false;bool kvCache=false,kvPrefetch=false;bool deep=false;bool concurrent=false;bool optimized=false,decodeMode=false;uint64_t finishedTasks=0,prefillRemaining=0,residentReadBytes=0,residentWriteBytes=0;
 std::vector<std::vector<uint64_t>>successors;std::vector<uint64_t>remainingDeps;std::vector<bool>taskFinished;
 std::vector<std::set<uint64_t>>ready;std::multimap<uint64_t,ResidentTensor>residency;
 std::vector<std::vector<ResidentTensor>>residentLive;std::ofstream residentEvidence;
 uint64_t maxCycles=100000000;
 Link* prefillSubmit=nullptr;
 bool prefillSubmitted=false;
 bool real=false,started=false;uint32_t modePending=0;std::set<uint32_t>modeAcked;
 std::vector<GlobalMemoryAPI*>managerMemory;
 std::vector<std::pair<uint32_t,ControlTransportMessage>>inbox;
 std::ofstream events,memoryProfile;
 bool memoryProfileEnabled=false;
 struct ReuseSpan {
  ResidentTensor tensor;
  uint64_t span,credits,outstandingCompletions;
  std::vector<uint64_t> prior;
  bool reserved;
 };
 bool onlineReuse=false;
 std::vector<ReuseSpan> reuseSpans;
 std::vector<std::vector<size_t>> reuseOutputs,reuseCredits;
 std::vector<bool> reuseWaiting;
 std::vector<std::map<uint64_t,size_t>> reuseActive;
 std::deque<std::pair<uint64_t,size_t>> pendingReuseReleases;
 std::vector<ReuseCreditQueue> reuseCreditQueues;
 std::vector<uint64_t> reuseCreditNextService;
 std::vector<bool> reuseCreditWaiting;
 std::ofstream reuseCreditTrace;
 uint64_t reuseCreditWidth=0,reuseCreditDepth=0,reuseCreditsPending=0,reuseCreditLatency=1;
 uint64_t reuseCreditBlockedTasks=0,reuseCreditBlockedCycles=0,reuseCreditAdmissionStallCycles=0;
 struct ReuseSoftwareManager {
  struct Batch {uint32_t worker; uint64_t task,due;};
  std::deque<Batch> pending;
  uint64_t available=0;
 };
 std::vector<ReuseSoftwareManager> reuseSoftwareManagers;
 std::map<uint64_t,uint64_t> reuseSoftwareCosts;
 bool reuseSoftwareRangeMode=false;
 std::vector<std::pair<size_t,uint64_t>> reuseSoftwareSamples;
 std::ofstream reuseSoftwareTrace;
 std::string reuseSoftwareTimerPath;
 uint64_t reuseSoftwarePending=0;
 bool reuseMeasureSoftware=false;
 bool reuseHardwareAssist=false;
 uint64_t reuseReleaseDelay=0;
 uint64_t reuseReservations=0,reuseReservationsWithPrior=0,reuseReleases=0,reuseBlockedTasks=0,reuseBlockedCycles=0;
 Managers managers;std::vector<std::unique_ptr<Worker>>workers;std::vector<Task>tasks;size_t next=0;uint64_t cycle=0,lastProgress=0;std::string output;std::ofstream trace;
};
