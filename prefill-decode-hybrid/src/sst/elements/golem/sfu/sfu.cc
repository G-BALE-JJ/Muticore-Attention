#include <cinttypes>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <tuple>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <stdexcept>

#include <sst/elements/golem/sfu/sfu.h>
#include <sst/elements/golem/attention/resourceTrace.h>
#include <sst/elements/golem/fp16.h>
#include <sst/elements/golem/attention/expPredication.h>

namespace SST {
namespace Golem {

namespace {

// Opt-in diagnostic payloads only: no modeled events, resources or arithmetic.
// The caller creates the directory. Each core owns a separate stream under MPI.
template<class T>
void traceAttentionNumeric(uint32_t core, uint64_t job, uint32_t head,
    uint32_t tile, uint32_t row, uint32_t offset, const char* phase,
    const std::vector<T>& values)
{
    const char* directory = std::getenv("GOLEM_SFU_NUMERIC_TRACE_DIR");
    if (!directory || !*directory) return;
    static std::map<std::pair<std::string, uint32_t>, std::ofstream> streams;
    auto key = std::make_pair(std::string(directory), core);
    auto it = streams.find(key);
    if (it == streams.end()) {
        it = streams.emplace(key, std::ofstream(key.first + "/core-" +
            std::to_string(core) + ".jsonl")).first;
        if (!it->second) throw std::runtime_error("cannot open SFU numeric trace");
        it->second << std::setprecision(17);
    }
    auto& out = it->second;
    out << "{\"job\":" << job << ",\"head\":" << head << ",\"tile\":" << tile
        << ",\"row\":" << row << ",\"offset\":" << offset
        << ",\"phase\":\"" << phase << "\",\"values\":[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) out << ',';
        if (values[i] == 0) out << (std::signbit(values[i]) ? "-0.0" : "0.0");
        else if (std::isfinite(values[i])) out << values[i];
        else out << '"' << values[i] << '"';
    }
    out << "]}\n";
}

using SoftmaxReducerKey = std::pair<uint64_t, uint32_t>;
using DistributedSoftmaxReducerKey =
    std::tuple<uint64_t, uint64_t, uint32_t, uint32_t>;
using DistributedReductionResponseFanoutKey =
    std::tuple<uint64_t,
               uint64_t,
               uint32_t,
               uint32_t,
               ControlTransportMessageKind>;
constexpr uint32_t GOLEM_DTYPE_FP32_VALUE = 1;
constexpr uint32_t GOLEM_DTYPE_FP16_VALUE = 2;
constexpr uint32_t GOLEM_SFU_PRIMITIVE_FLAG_REPEAT_CHUNK = 0x1;
constexpr uint32_t GOLEM_SFU_PRIMITIVE_BATCH_MAX_DESCS = 64;
constexpr uint32_t GOLEM_SFU_JOB_SOFTMAX_ROW_BAND_ROWS = 4;
uint64_t ceilDiv(uint64_t value, uint64_t divisor)
{
    return (value + divisor - 1) / divisor;
}

uint64_t ceilMulDiv(uint64_t value, uint64_t multiplier, uint64_t divisor)
{
    const __uint128_t product = static_cast<__uint128_t>(value) * multiplier;
    return static_cast<uint64_t>((product + divisor - 1) / divisor);
}

struct SoftmaxReducerRowState {
    double m_acc = -std::numeric_limits<double>::infinity();
    double l_acc = 0.0;
    uint32_t partials_seen = 0;
    uint32_t n_tiles_expected = 0;
    uint32_t normalizes_done = 0;
    bool ready = false;
};

std::map<SoftmaxReducerKey, SoftmaxReducerRowState>& softmaxReducerRows()
{
    static std::map<SoftmaxReducerKey, SoftmaxReducerRowState> rows;
    return rows;
}

struct DistributedSoftmaxReducerRowState {
    uint32_t expectedWorkers = 0;
    uint32_t expectedRows = 0;
    uint32_t expectedCols = 0;
    std::vector<uint8_t> maxSeen;
    std::vector<uint8_t> sumSeen;
    std::vector<uint8_t> normalizeSeen;
    std::vector<uint8_t> abortSeen;
    double globalMax = -std::numeric_limits<double>::infinity();
    double globalSum = 0.0;
    bool aborted = false;
};

enum class DistributedReducerResult : uint8_t {
    Accepted,
    Pending,
    Ready,
    Aborted,
    Invalid,
};

std::map<DistributedSoftmaxReducerKey, DistributedSoftmaxReducerRowState>&
distributedSoftmaxReducerRows()
{
    static std::map<DistributedSoftmaxReducerKey, DistributedSoftmaxReducerRowState> rows;
    return rows;
}

std::set<DistributedSoftmaxReducerKey>& distributedSoftmaxAbortedRows()
{
    static std::set<DistributedSoftmaxReducerKey> rows;
    return rows;
}

DistributedSoftmaxReducerKey distributedSoftmaxReducerKey(uint64_t jobId,
                                                           uint64_t tag,
                                                           uint32_t ownerCore,
                                                           uint32_t row)
{
    return DistributedSoftmaxReducerKey(jobId, tag, ownerCore, row);
}

void markDistributedSoftmaxRowAborted(const DistributedSoftmaxReducerKey& key)
{
    distributedSoftmaxAbortedRows().insert(key);
}

bool distributedSoftmaxRowAborted(const DistributedSoftmaxReducerKey& key)
{
    return distributedSoftmaxAbortedRows().find(key) != distributedSoftmaxAbortedRows().end();
}

std::set<DistributedReductionResponseFanoutKey>& distributedReductionResponseFanoutRows()
{
    static std::set<DistributedReductionResponseFanoutKey> rows;
    return rows;
}

void clearDistributedReductionResponseFanout(const DistributedSoftmaxReducerKey& key)
{
    auto& rows = distributedReductionResponseFanoutRows();
    const uint64_t jobId = std::get<0>(key);
    const uint64_t tag = std::get<1>(key);
    const uint32_t ownerCore = std::get<2>(key);
    const uint32_t row = std::get<3>(key);
    rows.erase(DistributedReductionResponseFanoutKey(
        jobId, tag, ownerCore, row, ControlTransportMessageKind::MaxResponse));
    rows.erase(DistributedReductionResponseFanoutKey(
        jobId, tag, ownerCore, row, ControlTransportMessageKind::SumResponse));
}

bool distributedSoftmaxJobMatchesKey(const DistributedSoftmaxReducerKey& key,
                                     uint64_t jobId,
                                     uint64_t tag,
                                     uint32_t ownerCore)
{
    return std::get<0>(key) == jobId && std::get<1>(key) == tag &&
           std::get<2>(key) == ownerCore;
}

std::vector<DistributedSoftmaxReducerKey> collectDistributedSoftmaxJobKeys(
    uint64_t jobId,
    uint64_t tag,
    uint32_t ownerCore)
{
    std::vector<DistributedSoftmaxReducerKey> keys;
    for (const auto& entry : distributedSoftmaxReducerRows()) {
        if (distributedSoftmaxJobMatchesKey(entry.first, jobId, tag, ownerCore)) {
            keys.push_back(entry.first);
        }
    }
    return keys;
}

bool initializeDistributedSoftmaxRow(DistributedSoftmaxReducerRowState* row,
                                     uint32_t expectedWorkers,
                                     uint32_t expectedRows,
                                     uint32_t expectedCols)
{
    if (row == nullptr || expectedWorkers == 0 || expectedRows == 0 || expectedCols == 0) {
        return false;
    }
    if (row->expectedWorkers == 0) {
        row->expectedWorkers = expectedWorkers;
        row->expectedRows = expectedRows;
        row->expectedCols = expectedCols;
        row->maxSeen.assign(expectedWorkers, 0);
        row->sumSeen.assign(expectedWorkers, 0);
        row->normalizeSeen.assign(expectedWorkers, 0);
        row->abortSeen.assign(expectedWorkers, 0);
    }
    return row->expectedWorkers == expectedWorkers &&
           row->expectedRows == expectedRows && row->expectedCols == expectedCols;
}

bool allWorkerSlotsSeen(const std::vector<uint8_t>& seen)
{
    return !seen.empty() &&
           std::all_of(seen.begin(), seen.end(), [](uint8_t value) { return value != 0; });
}

DistributedReducerResult observeDistributedSoftmaxAbort(
    const DistributedSoftmaxReducerKey& key,
    DistributedSoftmaxReducerRowState* row,
    uint32_t workerSlot)
{
    if (row == nullptr || !row->aborted || workerSlot >= row->expectedWorkers) {
        return DistributedReducerResult::Invalid;
    }
    row->abortSeen[workerSlot] = 1;
    if (allWorkerSlotsSeen(row->abortSeen)) {
        clearDistributedReductionResponseFanout(key);
        distributedSoftmaxReducerRows().erase(key);
    }
    return DistributedReducerResult::Aborted;
}

void abortDistributedSoftmaxRow(uint64_t jobId,
                                uint64_t tag,
                                uint32_t ownerCore,
                                uint32_t row,
                                uint32_t workerSlot,
                                uint32_t expectedWorkers,
                                uint32_t expectedRows,
                                uint32_t expectedCols)
{
    auto& rows = distributedSoftmaxReducerRows();
    const auto key = distributedSoftmaxReducerKey(jobId, tag, ownerCore, row);
    markDistributedSoftmaxRowAborted(key);
    auto& rowState = rows[key];
    clearDistributedReductionResponseFanout(key);
    if (!initializeDistributedSoftmaxRow(
            &rowState, expectedWorkers, expectedRows, expectedCols)) {
        rowState.aborted = true;
        if (workerSlot < rowState.expectedWorkers) {
            (void)observeDistributedSoftmaxAbort(key, &rowState, workerSlot);
        }
        return;
    }
    rowState.aborted = true;
    (void)observeDistributedSoftmaxAbort(key, &rowState, workerSlot);
}

DistributedReducerResult submitDistributedSoftmaxMax(uint64_t jobId,
                                                      uint64_t tag,
                                                      uint32_t ownerCore,
                                                      uint32_t row,
                                                      uint32_t workerSlot,
                                                      uint32_t expectedWorkers,
                                                      uint32_t expectedRows,
                                                      uint32_t expectedCols,
                                                      double localMax, const SFUArithmetic& arithmetic)
{
    const auto key = distributedSoftmaxReducerKey(jobId, tag, ownerCore, row);
    if (distributedSoftmaxRowAborted(key)) {
        return DistributedReducerResult::Aborted;
    }
    auto& rows = distributedSoftmaxReducerRows();
    auto& rowState = rows[key];
    if (!initializeDistributedSoftmaxRow(
            &rowState, expectedWorkers, expectedRows, expectedCols) ||
        workerSlot >= expectedWorkers) {
        return DistributedReducerResult::Invalid;
    }
    if (rowState.aborted) {
        return observeDistributedSoftmaxAbort(key, &rowState, workerSlot);
    }
    if (rowState.maxSeen[workerSlot] != 0) {
        return DistributedReducerResult::Invalid;
    }
    rowState.maxSeen[workerSlot] = 1;
    rowState.globalMax = std::max(rowState.globalMax, arithmetic.round(localMax));
    return DistributedReducerResult::Accepted;
}

DistributedReducerResult distributedSoftmaxMaxReady(uint64_t jobId,
                                                     uint64_t tag,
                                                     uint32_t ownerCore,
                                                     uint32_t row,
                                                     uint32_t workerSlot,
                                                     double* globalMax)
{
    auto& rows = distributedSoftmaxReducerRows();
    const auto key = distributedSoftmaxReducerKey(jobId, tag, ownerCore, row);
    if (distributedSoftmaxRowAborted(key)) {
        return DistributedReducerResult::Aborted;
    }
    auto it = rows.find(key);
    if (it == rows.end()) {
        return DistributedReducerResult::Pending;
    }
    if (it->second.aborted) {
        return observeDistributedSoftmaxAbort(key, &it->second, workerSlot);
    }
    if (!allWorkerSlotsSeen(it->second.maxSeen)) {
        return DistributedReducerResult::Pending;
    }
    if (globalMax != nullptr) {
        *globalMax = it->second.globalMax;
    }
    return DistributedReducerResult::Ready;
}

DistributedReducerResult submitDistributedSoftmaxSum(uint64_t jobId,
                                                      uint64_t tag,
                                                      uint32_t ownerCore,
                                                      uint32_t row,
                                                      uint32_t workerSlot,
                                                      uint32_t expectedWorkers,
                                                      uint32_t expectedRows,
                                                      uint32_t expectedCols,
                                                      double localSum, const SFUArithmetic& arithmetic)
{
    auto& rows = distributedSoftmaxReducerRows();
    const auto key = distributedSoftmaxReducerKey(jobId, tag, ownerCore, row);
    if (distributedSoftmaxRowAborted(key)) {
        return DistributedReducerResult::Aborted;
    }
    auto it = rows.find(key);
    if (it == rows.end() ||
        !initializeDistributedSoftmaxRow(
            &it->second, expectedWorkers, expectedRows, expectedCols) ||
        workerSlot >= expectedWorkers) {
        return DistributedReducerResult::Invalid;
    }
    if (it->second.aborted) {
        return observeDistributedSoftmaxAbort(key, &it->second, workerSlot);
    }
    if (it->second.sumSeen[workerSlot] != 0 ||
        !allWorkerSlotsSeen(it->second.maxSeen)) {
        return DistributedReducerResult::Invalid;
    }
    it->second.sumSeen[workerSlot] = 1;
    it->second.globalSum = arithmetic.add(it->second.globalSum, localSum);
    return DistributedReducerResult::Accepted;
}

DistributedReducerResult distributedSoftmaxSumReady(uint64_t jobId,
                                                     uint64_t tag,
                                                     uint32_t ownerCore,
                                                     uint32_t row,
                                                     uint32_t workerSlot,
                                                     double* globalSum)
{
    auto& rows = distributedSoftmaxReducerRows();
    const auto key = distributedSoftmaxReducerKey(jobId, tag, ownerCore, row);
    if (distributedSoftmaxRowAborted(key)) {
        return DistributedReducerResult::Aborted;
    }
    auto it = rows.find(key);
    if (it == rows.end()) {
        return DistributedReducerResult::Pending;
    }
    if (it->second.aborted) {
        return observeDistributedSoftmaxAbort(key, &it->second, workerSlot);
    }
    if (!allWorkerSlotsSeen(it->second.sumSeen)) {
        return DistributedReducerResult::Pending;
    }
    if (globalSum != nullptr) {
        *globalSum = it->second.globalSum;
    }
    return DistributedReducerResult::Ready;
}

DistributedReducerResult markDistributedSoftmaxNormalized(uint64_t jobId,
                                                           uint64_t tag,
                                                           uint32_t ownerCore,
                                                           uint32_t row,
                                                           uint32_t workerSlot,
                                                           uint32_t expectedWorkers,
                                                           uint32_t expectedRows,
                                                           uint32_t expectedCols)
{
    auto& rows = distributedSoftmaxReducerRows();
    const auto key = distributedSoftmaxReducerKey(jobId, tag, ownerCore, row);
    auto it = rows.find(key);
    if (it == rows.end() || it->second.expectedWorkers != expectedWorkers ||
        it->second.expectedRows != expectedRows || it->second.expectedCols != expectedCols ||
        workerSlot >= expectedWorkers) {
        return DistributedReducerResult::Invalid;
    }
    if (it->second.aborted) {
        return observeDistributedSoftmaxAbort(key, &it->second, workerSlot);
    }
    if (it->second.normalizeSeen[workerSlot] != 0 ||
        !allWorkerSlotsSeen(it->second.sumSeen)) {
        return DistributedReducerResult::Invalid;
    }
    it->second.normalizeSeen[workerSlot] = 1;
    if (allWorkerSlotsSeen(it->second.normalizeSeen)) {
        clearDistributedReductionResponseFanout(key);
        distributedSoftmaxReducerRows().erase(key);
    }
    return DistributedReducerResult::Accepted;
}

template <typename T>
void appendBytes(std::vector<uint8_t>& out, const T& value)
{
    const uint8_t* raw = reinterpret_cast<const uint8_t*>(&value);
    out.insert(out.end(), raw, raw + sizeof(T));
}

size_t tilePackedIndex(const SFUSoftmaxTileDesc& desc, uint32_t row, uint32_t col)
{
    return static_cast<size_t>(col) * desc.block_m + row;
}

uint32_t effectiveStride(uint32_t strideBytes)
{
    return strideBytes == 0 ? static_cast<uint32_t>(sizeof(float)) : strideBytes;
}

uint32_t workerColumnBegin(uint32_t cols, uint32_t worker, uint32_t workerCores)
{
    return static_cast<uint32_t>(static_cast<uint64_t>(cols) * worker / workerCores);
}

uint32_t workerColumnEnd(uint32_t cols, uint32_t worker, uint32_t workerCores)
{
    return static_cast<uint32_t>(static_cast<uint64_t>(cols) * (worker + 1) / workerCores);
}

struct SoftmaxJobRowBandState {
    uint32_t rowBegin = 0;
    uint32_t rowEnd = 0;
    uint32_t bandRows = 0;
    std::vector<double> localMax;
    std::vector<double> localSum;
    std::vector<double> globalMax;
    std::vector<double> globalSum;
};

bool readSoftmaxJobChunk(GlobalMemoryAPI* globalMem,
                         const SFUJobDesc& desc,
                         uint32_t row,
                         uint32_t colBegin,
                         uint32_t colEnd,
                         std::vector<float>* chunk)
{
    if (globalMem == nullptr || chunk == nullptr || colEnd < colBegin || colEnd > desc.cols) {
        return false;
    }

    const uint32_t elemCount = colEnd - colBegin;
    const uint64_t offsetElems = static_cast<uint64_t>(row) * desc.cols + colBegin;
    std::vector<uint8_t> raw;
    globalMem->rd_from_globalmem(desc.input0_addr + offsetElems * sizeof(float),
                                 static_cast<uint64_t>(elemCount) * sizeof(float),
                                 raw);
    if (raw.size() != static_cast<size_t>(elemCount) * sizeof(float)) {
        return false;
    }

    chunk->assign(elemCount, 0.0f);
    if (elemCount > 0) {
        std::memcpy(chunk->data(), raw.data(), raw.size());
    }
    return true;
}

bool readSoftmaxJobOutputChunk(GlobalMemoryAPI* globalMem,
                               const SFUJobDesc& desc,
                               uint32_t row,
                               uint32_t colBegin,
                               uint32_t colEnd,
                               std::vector<float>* chunk)
{
    if (globalMem == nullptr || chunk == nullptr || colEnd < colBegin || colEnd > desc.cols) {
        return false;
    }

    const uint32_t elemCount = colEnd - colBegin;
    const uint64_t offsetElems = static_cast<uint64_t>(row) * desc.cols + colBegin;
    std::vector<uint8_t> raw;
    globalMem->rd_from_globalmem(desc.output_addr + offsetElems * sizeof(float),
                                 static_cast<uint64_t>(elemCount) * sizeof(float),
                                 raw);
    if (raw.size() != static_cast<size_t>(elemCount) * sizeof(float)) {
        return false;
    }

    chunk->assign(elemCount, 0.0f);
    if (elemCount > 0) {
        std::memcpy(chunk->data(), raw.data(), raw.size());
    }
    return true;
}

bool writeSoftmaxJobChunk(GlobalMemoryAPI* globalMem,
                          const SFUJobDesc& desc,
                          uint32_t row,
                          uint32_t colBegin,
                          const std::vector<float>& chunk)
{
    if (globalMem == nullptr || colBegin > desc.cols || chunk.empty()) {
        return false;
    }
    if (static_cast<uint64_t>(colBegin) + chunk.size() > desc.cols) {
        return false;
    }

    std::vector<uint8_t> raw(chunk.size() * sizeof(float));
    std::memcpy(raw.data(), chunk.data(), raw.size());
    const uint64_t offsetElems = static_cast<uint64_t>(row) * desc.cols + colBegin;
    globalMem->wr_to_globalmem(desc.output_addr + offsetElems * sizeof(float),
                               raw.size(),
                               raw);
    return true;
}

bool readDistributedSoftmaxJobChunk(GlobalMemoryAPI* globalMem,
                                    uint64_t baseAddr,
                                    uint32_t rows,
                                    uint32_t localCols,
                                    uint32_t row,
                                    uint32_t localColBegin,
                                    uint32_t localColEnd,
                                    std::vector<float>* chunk)
{
    if (globalMem == nullptr || baseAddr == 0 || chunk == nullptr || row >= rows ||
        localColEnd <= localColBegin || localColEnd > localCols) {
        return false;
    }
    const uint32_t elemCount = localColEnd - localColBegin;
    const uint64_t offsetElems = static_cast<uint64_t>(row) * localCols + localColBegin;
    std::vector<uint8_t> raw;
    globalMem->rd_from_globalmem(baseAddr + offsetElems * sizeof(float),
                                 static_cast<uint64_t>(elemCount) * sizeof(float),
                                 raw);
    if (raw.size() != static_cast<size_t>(elemCount) * sizeof(float)) {
        return false;
    }
    chunk->resize(elemCount);
    std::memcpy(chunk->data(), raw.data(), raw.size());
    return true;
}

bool writeDistributedSoftmaxJobChunk(GlobalMemoryAPI* globalMem,
                                     uint64_t baseAddr,
                                     uint32_t rows,
                                     uint32_t localCols,
                                     uint32_t row,
                                     uint32_t localColBegin,
                                     const std::vector<float>& chunk)
{
    if (globalMem == nullptr || baseAddr == 0 || row >= rows || chunk.empty() ||
        static_cast<uint64_t>(localColBegin) + chunk.size() > localCols) {
        return false;
    }
    std::vector<uint8_t> raw(chunk.size() * sizeof(float));
    std::memcpy(raw.data(), chunk.data(), raw.size());
    const uint64_t offsetElems = static_cast<uint64_t>(row) * localCols + localColBegin;
    globalMem->wr_to_globalmem(baseAddr + offsetElems * sizeof(float), raw.size(), raw);
    return true;
}

} // namespace

SFU::SFU(ComponentId_t id, SST::Params& params)
    : SFUAPI(id, params),
      coreId_(params.find<uint32_t>("core_id", 0)),
      arithmetic_(SFUArithmetic::parse(params.find<std::string>("internal_precision", "fp16")),
          SFUArithmetic::parseBackend(params.find<std::string>("nonlinear_backend","libm"))),
      activeWorkerCores_(params.find<uint32_t>("active_worker_cores", 1)),
      maxInflight_(params.find<uint32_t>("max_inflight", 8)),
      statsLatency_(params.find<uint32_t>("stats_latency", 1)),
      mergeLatency_(params.find<uint32_t>("merge_latency", 1)),
      normalizeLatency_(params.find<uint32_t>("normalize_latency", 1)),
      rowEngineAcceleratorClockHz_(params.find<uint64_t>("accelerator_clock_hz", 2300000000ULL)),
      rowEngineVectorLanes_(params.find<uint32_t>("vector_lanes", 16)),
      vectorOpLanes_(params.find<uint32_t>("vector_op_lanes", 16)),
      vectorReduceLatency_(params.find<uint32_t>("vector_reduce_latency", 4)),
      vectorRsqrtLatency_(params.find<uint32_t>("vector_rsqrt_latency", 8)),
      rowEngineExpLanes_(params.find<uint32_t>("exp_lanes", 4)),
      rowEngineExpLatency_(params.find<uint32_t>("exp_latency", 8)),
      rowEngineReciprocalLatency_(params.find<uint32_t>("reciprocal_latency", 8)),
      rowEngineContexts_(params.find<uint32_t>("row_contexts", 4)),
      rowEngineScratchpadBytes_(params.find<uint64_t>("scratchpad_bytes", 65536)),
      rowEngineTimebaseTicksPerSecond_(0),
      rowEngineFreeTick_(0),
      inflight_(0),
      verbose_(params.find<int>("verbose", 0)),
      distributedReductionTransport_(DistributedReductionTransport::Shared),
      globalMem_(nullptr),
      output_("Golem::SFU[@p:@l]: ", verbose_, 0, SST::Output::STDOUT),
      rowEngineSelfLink_(nullptr)
{

    const uint32_t pipelineQueueDepth =
        params.find<uint32_t>("pipeline_queue_depth", 16);
    vectorOpPipeline_.configure(
        params.find<uint64_t>("vector_op_latency", 3),
        params.find<uint64_t>("vector_op_ii", 1), pipelineQueueDepth);
    scalePipeline_.configure(
        params.find<uint64_t>("scale_latency", 3),
        params.find<uint64_t>("scale_ii", 1), pipelineQueueDepth);
    maxComparePipeline_.configure(
        params.find<uint64_t>("max_compare_latency", 1),
        params.find<uint64_t>("max_compare_ii", 1), pipelineQueueDepth);
    maxReductionPipeline_.configure(
        params.find<uint64_t>("max_reduction_latency", 4),
        params.find<uint64_t>("max_reduction_ii", 1), pipelineQueueDepth);
    reciprocalLanes_ = params.find<uint32_t>("reciprocal_lanes", 16);
    const bool lut = arithmetic_.backend()==SFUNonlinearBackend::Lut;
    const uint32_t expPorts=params.find<uint32_t>("lut_exp_ports",1);
    const uint32_t rcpPorts=params.find<uint32_t>("lut_reciprocal_ports",1);
    if(lut && (expPorts!=1 || rcpPorts!=1))
        output_.fatal(CALL_INFO,-1,"Each function ROM must have exactly one read port per special bank\n");
    const uint64_t expII=params.find<uint64_t>("exp_ii",1);
    const uint64_t rcpII=params.find<uint64_t>("reciprocal_ii",1);
    if(lut) rowEngineExpLatency_+=SFULut::expDecodeLatency;
    const uint64_t logicalBytes=lut ? SFULut::expBytes+SFULut::reciprocalBytes+SFULut::sqrtBytes+SFULut::siluBytes : 0;
    const uint64_t romBanks=params.find<uint32_t>("special_replicas",1)*params.find<uint32_t>("execution_replicas",1);
    const uint64_t replicatedBytes=logicalBytes*romBanks;
    output_.output("[SFU_NONLINEAR] core=%u backend=%s implementation=%s logical_rom_bytes=%" PRIu64
        " silu_rom_bytes=%" PRIu64 " replicated_rom_bytes=%" PRIu64 " banks=%" PRIu64
        " functions_per_bank=4 exp_ports=1 online_exp_ports=0 reciprocal_ports=1 root_ports=1 silu_ports=1 online_exp_shared=1 rsqrt=sqrt_then_rcp exp_ii=%" PRIu64 " reciprocal_ii=%" PRIu64
        " exp_decode_cycles=%" PRIu64 " exp_latency_cycles=%u\n",
        coreId_,arithmetic_.backendName(),lut ? SFULut::implementation : "libm",
        logicalBytes,lut ? SFULut::siluBytes : 0,replicatedBytes,romBanks,expII,rcpII,
        lut ? SFULut::expDecodeLatency : uint64_t{0},rowEngineExpLatency_);
    expPipeline_.configure(
        rowEngineExpLatency_, expII,
        pipelineQueueDepth);
    sumReductionPipeline_.configure(
        params.find<uint64_t>("sum_reduction_latency", 8),
        params.find<uint64_t>("sum_reduction_ii", 1), pipelineQueueDepth);
    onlineMaxPipeline_.configure(
        params.find<uint64_t>("online_max_latency", 1),
        params.find<uint64_t>("online_max_ii", 1), pipelineQueueDepth);
    onlineExpPipeline_.configure(
        params.find<uint64_t>("online_exp_latency", 8)+(lut ? SFULut::expDecodeLatency : 0),
        params.find<uint64_t>("online_exp_ii", 1), pipelineQueueDepth);
    onlineMulPipeline_.configure(
        params.find<uint64_t>("online_mul_latency", 3),
        params.find<uint64_t>("online_mul_ii", 1), pipelineQueueDepth);
    onlineAddPipeline_.configure(
        params.find<uint64_t>("online_add_latency", 3),
        params.find<uint64_t>("online_add_ii", 1), pipelineQueueDepth);
    reciprocalPipeline_.configure(
        rowEngineReciprocalLatency_,
        rcpII, pipelineQueueDepth);
    normalizePipeline_.configure(
        params.find<uint64_t>("normalize_vector_latency", 3),
        params.find<uint64_t>("normalize_vector_ii", 1), pipelineQueueDepth);
    tileStreamEnable_ = params.find<bool>("tile_stream_enable", true);
    tileStreamBytesPerCycle_ =
        params.find<uint64_t>("tile_stream_bytes_per_cycle", 256);
    tileStreamBaseLatencyCycles_ =
        params.find<uint64_t>("tile_stream_base_latency_cycles", 1);
    rowDispatchIntervalCycles_ =
        params.find<uint64_t>("row_dispatch_interval_cycles", 4);
    attentionClusterEnable_ =
        params.find<bool>("attention_cluster_enable", false);
    if (activeWorkerCores_ == 0) {
        activeWorkerCores_ = 1;
    }
    if (maxInflight_ == 0) {
        maxInflight_ = 1;
    }
    if (rowEngineAcceleratorClockHz_ == 0 || rowEngineVectorLanes_ == 0 ||
        vectorOpLanes_ == 0 ||
        rowEngineExpLanes_ == 0 || rowEngineContexts_ == 0 ||
        rowEngineScratchpadBytes_ == 0 ||
        (tileStreamEnable_ &&
         (tileStreamBytesPerCycle_ == 0 || rowDispatchIntervalCycles_ == 0))) {
        output_.fatal(CALL_INFO, -1, "Row Engine parameters must be positive\n");
    }
    const bool attentionKvPairReuse =
        params.find<bool>("attention_kv_pair_reuse", false);
    const uint32_t attentionKvQueryGroupSize =
        params.find<uint32_t>("attention_kv_query_group_size", 2);
    if (attentionKvPairReuse && attentionKvQueryGroupSize != 2 &&
        attentionKvQueryGroupSize != 4) {
        output_.fatal(
            CALL_INFO, -1,
            "Attention K/V query group size must be 2 or 4 when reuse is enabled\n");
    }
    rowEngineTimebaseTicksPerSecond_ = getTimeConverter("1s")->getFactor();
    if (rowEngineTimebaseTicksPerSecond_ == 0) {
        output_.fatal(CALL_INFO, -1, "SST timebase conversion for 1s must be positive\n");
    }
    rowEngineSelfLink_ = configureSelfLink(
        "RowEngineSelf",
        std::to_string(rowEngineAcceleratorClockHz_) + "Hz",
        new SST::Event::Handler2<SFU, &SFU::handleTensorRowEngineEvent>(this));
    executionReplicas_ = params.find<uint32_t>("execution_replicas", 1);
    specialReplicas_ = params.find<uint32_t>("special_replicas", 1);
    if (!specialReplicas_ || specialReplicas_ > 32 ||
        (specialReplicas_ > 1 && executionReplicas_ != 1))
        output_.fatal(CALL_INFO,-1,"special_replicas requires 1..32 independent banks and execution_replicas=1\n");
    if (!executionReplicas_ || executionReplicas_ > 32)
        output_.fatal(CALL_INFO,-1,"execution_replicas must be 1..32\n");
    // An execution bundle duplicates every arithmetic/token/SRAM-port resource.
    // Dispatch and result routing are pooled; external GM/NoC remain shared.
    for (auto* pipeline : {&scalePipeline_, &maxComparePipeline_, &maxReductionPipeline_,
         &expPipeline_, &sumReductionPipeline_, &onlineMaxPipeline_, &onlineExpPipeline_,
         &onlineMulPipeline_, &onlineAddPipeline_, &reciprocalPipeline_, &normalizePipeline_,
         &vectorOpPipeline_}) pipeline->configureReplicas(executionReplicas_);
    rowEngineContexts_ *= executionReplicas_;
    const uint32_t vectorFifoElements = params.find<uint32_t>("vector_fifo_elements", 64) * executionReplicas_;
    const uint32_t vectorMaxRequests = params.find<uint32_t>("vector_max_requests", 8) * executionReplicas_;
    if (!vectorMaxRequests || vectorFifoElements < std::max(vectorOpLanes_, rowEngineExpLanes_))
        output_.fatal(CALL_INFO, -1, "Invalid vector pipeline capacity\n");
    const auto reductionOrder = params.find<std::string>("norm_reduction", "tree");
    if (reductionOrder != "tree" && reductionOrder != "sequential")
        output_.fatal(CALL_INFO, -1, "norm_reduction must be tree or sequential\n");
    normTreeReduction_ = reductionOrder == "tree";
    rowReductionPipeline_.configure(vectorReduceLatency_, params.find<uint64_t>("vector_reduce_ii", 1), pipelineQueueDepth);
    rowRsqrtPipeline_.configure(vectorRsqrtLatency_, params.find<uint64_t>("vector_rsqrt_ii", 1), pipelineQueueDepth);
    rowDividePipeline_.configure(params.find<uint64_t>("vector_divide_latency",8),params.find<uint64_t>("vector_divide_ii",1),pipelineQueueDepth);
    rowReadPipeline_.configure(params.find<uint64_t>("vector_buffer_latency", 1), 1, pipelineQueueDepth);
    rowWritePipeline_.configure(params.find<uint64_t>("vector_buffer_latency", 1), 1, pipelineQueueDepth);
    for (auto* pipeline : {&rowReductionPipeline_, &rowRsqrtPipeline_, &rowDividePipeline_,
         &rowReadPipeline_, &rowWritePipeline_}) pipeline->configureReplicas(executionReplicas_);
    // Only special arithmetic is replicated. Worker ALU, row SRAM ports,
    // contexts, credits, GM and the shared forwarding links remain fixed.
    if (specialReplicas_ > 1)
        for (auto* pipeline : {&expPipeline_, &reciprocalPipeline_,
             &onlineExpPipeline_, &rowRsqrtPipeline_, &rowDividePipeline_}) pipeline->configureReplicas(specialReplicas_);
    if(lut) {
        auto expRom=std::make_shared<TensorHardwarePipeline::RomPorts>(romBanks);
        expPipeline_.rom=expRom; onlineExpPipeline_.rom=expRom;
        expPipeline_.defaultRomReads=rowEngineExpLanes_;
        reciprocalPipeline_.rom=std::make_shared<TensorHardwarePipeline::RomPorts>(romBanks);
        reciprocalPipeline_.defaultRomReads=reciprocalLanes_;
        rowRsqrtPipeline_.rom=std::make_shared<TensorHardwarePipeline::RomPorts>(romBanks);
    }
    const auto rowScheduling=params.find<std::string>("vector_row_scheduling","overlap");
    const auto sharedArbitration=params.find<std::string>("vector_shared_arbitration","grant");
    if(rowScheduling!="serial" && rowScheduling!="overlap")
        output_.fatal(CALL_INFO,-1,"vector_row_scheduling must be serial or overlap\n");
    if(sharedArbitration!="parity" && sharedArbitration!="grant")
        output_.fatal(CALL_INFO,-1,"vector_shared_arbitration must be parity or grant\n");
    sharedVectorArbiter_.grantBased=sharedArbitration=="grant";
    rowScheduler_.reset(new SFURowPipeline(vectorOpPipeline_, rowReductionPipeline_, rowRsqrtPipeline_,
        rowReadPipeline_, rowWritePipeline_, vectorOpLanes_,
        params.find<uint32_t>("vector_buffer_read_elements", 32),
        params.find<uint32_t>("vector_buffer_write_elements", 16),
        params.find<uint64_t>("vector_row_buffer_bytes", 65536) * executionReplicas_,
        params.find<uint64_t>("vector_staging_bytes", 262144) * executionReplicas_,
        params.find<uint32_t>("vector_row_contexts", 4) * executionReplicas_, vectorMaxRequests,
        vectorFifoElements, arithmetic_.precision(), normTreeReduction_, &rowDividePipeline_, arithmetic_.backend(),rowScheduling=="overlap"));
    const auto normCreditPolicy = params.find<std::string>("norm_credit_policy", "rr");
    const auto normActiveRows = params.find<uint32_t>("norm_active_rows", 0);
    const auto normAdmissionGap = params.find<uint64_t>("norm_admission_gap_cycles", 0);
    const bool normGammaDag = params.find<uint32_t>("norm_gamma_dag",0)!=0;
    rowScheduler_->setNormGammaScheduling(normGammaDag);
    const bool mathInterleaving = params.find<uint32_t>("math_interleaving",0)!=0;
    rowScheduler_->setMathInterleaving(mathInterleaving);
    output_.output("[SFU_MATH_INTERLEAVING] core=%u enabled=%u capacity_added=0\n",coreId_,unsigned(mathInterleaving));
    attentionFusedControl_ = params.find<uint32_t>("attention_fused_control",0)!=0;
    output_.output("[SFU_OPERATOR_SCHEDULE] core=%u norm_gamma_dag=%u attention_fused_control=%u capacity_added=0\n",
        coreId_,unsigned(normGammaDag),unsigned(attentionFusedControl_));
    attentionSoftmaxOverlap_ = params.find<uint32_t>("attention_softmax_overlap",0)!=0;
    attentionReductionOverlap_ = params.find<uint32_t>("attention_reduction_overlap",0)!=0;
    output_.output("[SFU_ATTENTION_SOFTMAX_SCHEDULE] core=%u alu_sfu_overlap=%u reduction_overlap=%u capacity_added=0\n",
        coreId_,unsigned(attentionSoftmaxOverlap_),unsigned(attentionReductionOverlap_));
    if (normCreditPolicy != "rr" && normCreditPolicy != "drain")
        output_.fatal(CALL_INFO,-1,"norm_credit_policy must be rr or drain\n");
    try {
        rowScheduler_->setNormScheduling(normActiveRows ? size_t(normActiveRows) * executionReplicas_ : rowScheduler_->contexts(),
                                        normCreditPolicy == "drain", normAdmissionGap);
    } catch (const std::exception& e) {
        output_.fatal(CALL_INFO,-1,"Invalid Norm scheduling: %s\n",e.what());
    }
    output_.output("[SFU_NORM_SCHEDULING] core=%u active_rows=%zu credit_policy=%s admission_gap_cycles=%" PRIu64 " capacity_added=0\n",
        coreId_, normActiveRows ? size_t(normActiveRows) : rowScheduler_->contexts(), normCreditPolicy.c_str(),normAdmissionGap);
    vectorScheduler_.reset(new SFUVectorPipeline(
        vectorOpPipeline_, expPipeline_, reciprocalPipeline_, vectorOpLanes_,
        rowEngineExpLanes_, vectorFifoElements, vectorMaxRequests, 8192,
        arithmetic_.precision(), reciprocalLanes_, arithmetic_.backend()));
    output_.output("[SFU_EXECUTION_POOL] core=%u replicas=%u vector_lanes_per_replica=%u exp_lanes_per_replica=%u reciprocal_lanes_per_replica=%u pipeline_depth_per_replica=%u attention_contexts=%u attention_scratch_bytes=%llu pooled_dispatch=1 external_gm_bandwidth_scaled=0\n",
        coreId_, executionReplicas_, vectorOpLanes_, rowEngineExpLanes_, reciprocalLanes_, pipelineQueueDepth,
        rowEngineContexts_, (unsigned long long)rowEngineScratchpadBytes_);
    output_.output("[SFU_POOL_STORAGE] core=%u replicas=%u vector_fifo_elements=%u row_buffer_bytes=%zu staging_bytes=%zu beat_register_bytes=%zu rom_bytes=%llu shared_attention_scratch_bytes=%llu\n",
        coreId_, executionReplicas_, vectorFifoElements, rowScheduler_->rowCapacity(), rowScheduler_->stagingCapacity(),
        rowScheduler_->beatCapacity()*size_t(vectorOpLanes_)*10*2,
        (unsigned long long)(replicatedBytes),
        (unsigned long long)rowEngineScratchpadBytes_);
    output_.output("[SFU_ARCH] core=%u version=row_pipeline_v4 reciprocal_lanes=%u norm_reduction=%s row_buffer_bytes=%zu staging_bytes=%zu row_contexts=%zu row_scheduling=%s shared_arbitration=%s beat_capacity=%zu\n",
        coreId_, reciprocalLanes_, reductionOrder.c_str(), rowScheduler_->rowCapacity(),
        rowScheduler_->stagingCapacity(), rowScheduler_->contexts(),rowScheduling.c_str(),sharedArbitration.c_str(),rowScheduler_->beatCapacity());
    output_.output("[SFU_NORM_COMPENSATION] core=%u enabled=%u word_bits=16 words_per_partial=2 fma_rounding=binary16_rne scratch_banks=4 beat_register_words_per_lane=10 beat_register_bytes=%zu scalar_register_words=12 micro_ops_timed=1\n",
        coreId_, arithmetic_.fp16() && normTreeReduction_, rowScheduler_->beatCapacity()*size_t(vectorOpLanes_)*10*2);
    output_.output("[SFU_PRECISION] core=%u internal=%s rounding=%s numerical_version=%s\n",
        coreId_, arithmetic_.name(), arithmetic_.fp16() ? "binary16_rne_gradual" : "legacy", arithmetic_.fp16() ? (lut ? "sfu-fp16-v5" : "sfu-fp16-v4") : "legacy-fp32");
    const std::string transport =
        params.find<std::string>("distributed_reduction_transport", "shared");
    if (transport == "shared") {
        distributedReductionTransport_ = DistributedReductionTransport::Shared;
    } else if (transport == "modeled_noc" || transport == "noc_model" ||
        transport == "noc") {
        distributedReductionTransport_ = DistributedReductionTransport::ModeledNoC;
    } else if (transport == "explicit_noc") {
        distributedReductionTransport_ = DistributedReductionTransport::ExplicitNoC;
    } else {
        output_.fatal(CALL_INFO,
                      -1,
                      "invalid distributed_reduction_transport='%s' "
                      "(expected shared, modeled_noc, or explicit_noc)\n",
                      transport.c_str());
    }

    statOpsIssued_ = registerStatistic<uint64_t>("sfu_ops_issued");
    statSoftmaxRows_ = registerStatistic<uint64_t>("sfu_softmax_rows");
    statSoftmaxTiles_ = registerStatistic<uint64_t>("sfu_softmax_tiles");
    statJobSoftmaxMaxChunks_ = registerStatistic<uint64_t>("sfu_job_softmax_max_chunks");
    statJobSoftmaxSumChunks_ = registerStatistic<uint64_t>("sfu_job_softmax_sum_chunks");
    statJobSoftmaxNormChunks_ = registerStatistic<uint64_t>("sfu_job_softmax_norm_chunks");
    statRowEngineJobs_ = registerStatistic<uint64_t>("sfu_row_engine_jobs");
    statRowEngineRows_ = registerStatistic<uint64_t>("sfu_row_engine_rows");
    statRowEngineMaxCycles_ = registerStatistic<uint64_t>("sfu_row_engine_max_cycles");
    statRowEngineExpSumCycles_ = registerStatistic<uint64_t>("sfu_row_engine_exp_sum_cycles");
    statRowEngineNormalizeCycles_ = registerStatistic<uint64_t>("sfu_row_engine_normalize_cycles");
    statRowEngineMaxStartCycles_ = registerStatistic<uint64_t>("sfu_row_engine_max_start_cycles");
    statRowEngineMaxEndCycles_ = registerStatistic<uint64_t>("sfu_row_engine_max_end_cycles");
    statRowEngineExpSumStartCycles_ = registerStatistic<uint64_t>("sfu_row_engine_exp_sum_start_cycles");
    statRowEngineExpSumEndCycles_ = registerStatistic<uint64_t>("sfu_row_engine_exp_sum_end_cycles");
    statRowEngineNormalizeStartCycles_ = registerStatistic<uint64_t>("sfu_row_engine_normalize_start_cycles");
    statRowEngineNormalizeEndCycles_ = registerStatistic<uint64_t>("sfu_row_engine_normalize_end_cycles");
    statRowEngineModeledCycles_ = registerStatistic<uint64_t>("sfu_row_engine_modeled_cycles");
    statRowEngineQueueWaitCycles_ = registerStatistic<uint64_t>("sfu_row_engine_queue_wait_cycles");
    statRowEngineWaitPolls_ = registerStatistic<uint64_t>("sfu_row_engine_wait_polls");
    statRowEngineCompletedJobs_ = registerStatistic<uint64_t>("sfu_row_engine_completed_jobs");
    statRowEngineIssueTick_ = registerStatistic<uint64_t>("sfu_row_engine_issue_tick");
    statRowEngineStartTick_ = registerStatistic<uint64_t>("sfu_row_engine_start_tick");
    statRowEngineReadyTick_ = registerStatistic<uint64_t>("sfu_row_engine_ready_tick");
    statRowEngineCompletionObservedTick_ = registerStatistic<uint64_t>("sfu_row_engine_completion_observed_tick");
    statTensorBandDispatchTick_ = registerStatistic<uint64_t>("sfu_tensor_band_dispatch_tick");
    statTensorWorkerDispatchTick_ = registerStatistic<uint64_t>("sfu_tensor_worker_dispatch_tick");
    statTensorInputDmaReadyTick_ = registerStatistic<uint64_t>("sfu_tensor_input_dma_ready_tick");
    statTensorMaxStartTick_ = registerStatistic<uint64_t>("sfu_tensor_max_start_tick");
    statTensorMaxDoneTick_ = registerStatistic<uint64_t>("sfu_tensor_max_done_tick");
    statTensorExpSumStartTick_ = registerStatistic<uint64_t>("sfu_tensor_exp_sum_start_tick");
    statTensorExpSumDoneTick_ = registerStatistic<uint64_t>("sfu_tensor_exp_sum_done_tick");
    statTensorNormalizeStartTick_ = registerStatistic<uint64_t>("sfu_tensor_normalize_start_tick");
    statTensorNormalizeDoneTick_ = registerStatistic<uint64_t>("sfu_tensor_normalize_done_tick");
    statTensorComputeDoneTick_ = registerStatistic<uint64_t>("sfu_tensor_compute_done_tick");
    statTensorOutputDmaAckTick_ = registerStatistic<uint64_t>("sfu_tensor_output_dma_ack_tick");
    statTensorCompletionReceivedTick_ = registerStatistic<uint64_t>("sfu_tensor_completion_received_tick");
    statTensorGuestWaitObservedTick_ = registerStatistic<uint64_t>("sfu_tensor_guest_wait_observed_tick");
    statAttentionJobs_ = registerStatistic<uint64_t>("sfu_attention_jobs");
    statAttentionRsqrtReadyTick_ = registerStatistic<uint64_t>("sfu_attention_rsqrt_ready_tick");
    statAttentionScaleMaskStartTick_ = registerStatistic<uint64_t>("sfu_attention_scale_mask_start_tick");
    statAttentionScaleMaskDoneTick_ = registerStatistic<uint64_t>("sfu_attention_scale_mask_done_tick");
    statAttentionScaledElements_ = registerStatistic<uint64_t>("sfu_attention_scaled_elements");
    statAttentionMaskedElements_ = registerStatistic<uint64_t>("sfu_attention_masked_elements");
    statAttentionClusterSfuBusyUnion_ = registerStatistic<uint64_t>(
        "attention_cluster_sfu_busy_union_ticks");
    statAttentionClusterSfuBusySpan_ = registerStatistic<uint64_t>(
        "attention_cluster_sfu_busy_span_ticks");
    statAttentionClusterSfuIdleGap_ = registerStatistic<uint64_t>(
        "attention_cluster_sfu_idle_gap_ticks");
    statAttentionClusterSfuMaxConcurrency_ = registerStatistic<uint64_t>(
        "attention_cluster_sfu_max_concurrency");
    statAttentionClusterSfuBackpressureStalls_ = registerStatistic<uint64_t>(
        "attention_cluster_sfu_backpressure_stalls");
    statAttentionClusterScoreLtcmProducerWrites_ = registerStatistic<uint64_t>(
        "attention_cluster_score_ltcm_producer_writes");
    statAttentionClusterScoreLtcmProducerBytes_ = registerStatistic<uint64_t>(
        "attention_cluster_score_ltcm_producer_bytes");
    statAttentionClusterScoreLtcmReads_ = registerStatistic<uint64_t>(
        "attention_cluster_score_ltcm_reads");
    statAttentionClusterScoreLtcmReadBytes_ = registerStatistic<uint64_t>(
        "attention_cluster_score_ltcm_read_bytes");
    statAttentionClusterScoreLtcmInternalWrites_ = registerStatistic<uint64_t>(
        "attention_cluster_score_ltcm_internal_writes");
    statAttentionClusterScoreLtcmInternalWriteBytes_ = registerStatistic<uint64_t>(
        "attention_cluster_score_ltcm_internal_write_bytes");

    statAttentionClusterScoreLtcmBackpressureStalls_ = registerStatistic<uint64_t>(
        "attention_cluster_score_ltcm_backpressure_stalls");
    statAttentionClusterPLtcmReservations_ = registerStatistic<uint64_t>(
        "attention_cluster_p_ltcm_reservations");
    statAttentionClusterPLtcmReleases_ = registerStatistic<uint64_t>(
        "attention_cluster_p_ltcm_releases");
    statAttentionClusterPLtcmCancelled_ = registerStatistic<uint64_t>(
        "attention_cluster_p_ltcm_cancelled");
    statAttentionClusterPLtcmWrites_ = registerStatistic<uint64_t>(
        "attention_cluster_p_ltcm_writes");
    statAttentionClusterPLtcmWriteBytes_ = registerStatistic<uint64_t>(
        "attention_cluster_p_ltcm_write_bytes");
    statAttentionClusterPLtcmReads_ = registerStatistic<uint64_t>(
        "attention_cluster_p_ltcm_reads");
    statAttentionClusterPLtcmReadBytes_ = registerStatistic<uint64_t>(
        "attention_cluster_p_ltcm_read_bytes");

    statAttentionClusterPLtcmBackpressureStalls_ = registerStatistic<uint64_t>(
        "attention_cluster_p_ltcm_backpressure_stalls");
    statPrimitiveElems_ = registerStatistic<uint64_t>("sfu_primitive_elems");
    statVectorOps_ = registerStatistic<uint64_t>("sfu_vector_ops");
    statVectorElems_ = registerStatistic<uint64_t>("sfu_vector_elems");
    statPartialSubmits_ = registerStatistic<uint64_t>("sfu_partial_submits");
    statPartialDone_ = registerStatistic<uint64_t>("sfu_partial_done");
    statControlMaxRequests_ = registerStatistic<uint64_t>("sfu_reduction_max_requests");
    statControlMaxResponses_ = registerStatistic<uint64_t>("sfu_reduction_max_responses");
    statControlSumRequests_ = registerStatistic<uint64_t>("sfu_reduction_sum_requests");
    statControlSumResponses_ = registerStatistic<uint64_t>("sfu_reduction_sum_responses");
    statControlTransportReceived_ = registerStatistic<uint64_t>("sfu_control_transport_received");
    statControlTransportStaleDropped_ = registerStatistic<uint64_t>("sfu_control_transport_stale_dropped");
    statControlTransportInboxHighWater_ = registerStatistic<uint64_t>("sfu_control_transport_inbox_high_water");
    statControlTransportLatencyCycles_ = registerStatistic<uint64_t>("sfu_control_transport_latency_cycles");
    statCreditStalls_ = registerStatistic<uint64_t>("sfu_credit_stalls");
    statCrossTileWaitCycles_ = registerStatistic<uint64_t>("sfu_cross_tile_wait_cycles");
    statRetryEvents_ = registerStatistic<uint64_t>("sfu_retry_events");
}

bool SFU::modeledDistributedReductionEnabled() const
{
    return distributedReductionTransport_ == DistributedReductionTransport::ModeledNoC;
}

bool SFU::explicitDistributedReductionEnabled() const
{
    return distributedReductionTransport_ == DistributedReductionTransport::ExplicitNoC;
}

void SFU::handleControlTransportMessage(const ControlTransportMessage& message)
{
    if (!explicitDistributedReductionEnabled() || globalMem_ == nullptr) {
        return;
    }

    statControlTransportReceived_->addData(1);
    const uint64_t receiveCycle = getCurrentSimCycle();
    if (receiveCycle >= message.sendCycle) {
        statControlTransportLatencyCycles_->addData(receiveCycle - message.sendCycle);
    }
    if (message.kind == ControlTransportMessageKind::TensorRowDispatch) {
        handleTensorRowDispatch(message);
        return;
    }
    if (message.kind == ControlTransportMessageKind::TensorRowComplete) {
        handleTensorRowComplete(message);
        return;
    }
    const auto staleDrop = [this]() {
        statControlTransportStaleDropped_->addData(1);
        statRetryEvents_->addData(1);
    };

    const bool isMaxRequest = message.kind == ControlTransportMessageKind::MaxRequest;
    const bool isSumRequest = message.kind == ControlTransportMessageKind::SumRequest;
    const bool isMaxResponse = message.kind == ControlTransportMessageKind::MaxResponse;
    const bool isSumResponse = message.kind == ControlTransportMessageKind::SumResponse;

    if (isMaxResponse || isSumResponse) {
        auto job = pendingJobOps_.find(message.tag);
        if (job == pendingJobOps_.end()) {
            staleDrop();
            return;
        }
        const SoftmaxJobStage expectedStage = isMaxResponse
            ? SoftmaxJobStage::MaxSubmitted
            : SoftmaxJobStage::SumSubmitted;
        const std::vector<uint8_t>& responseSeen = isMaxResponse
            ? job->second.maxResponseSeen
            : job->second.sumResponseSeen;
        if ((job->second.desc.flags & SFU_JOB_FLAG_DISTRIBUTED_COLUMNS) == 0 ||
            job->second.distributedAbortObserved ||
            job->second.desc.job_id != message.jobId ||
            job->second.tag != message.tag ||
            job->second.desc.owner_core != message.ownerCore ||
            job->second.workerSlot != message.workerSlot ||
            job->second.desc.worker_cores != message.expectedWorkers ||
            job->second.desc.rows != message.expectedRows ||
            job->second.desc.cols != message.expectedCols ||
            message.row >= message.expectedRows ||
            job->second.stage != expectedStage ||
            message.row >= responseSeen.size() ||
            responseSeen[message.row] != 0 ||
            message.ownerCore > std::numeric_limits<uint32_t>::max() - message.workerSlot ||
            coreId_ != message.ownerCore + message.workerSlot) {
            staleDrop();
            return;
        }

        const DistributedReductionResponseInboxKey key(message.jobId,
                                                        message.tag,
                                                        message.ownerCore,
                                                        message.row,
                                                        message.workerSlot,
                                                        message.kind);
        if (!distributedReductionResponseInbox_.emplace(key, message).second) {
            staleDrop();
            return;
        }
        const uint64_t inboxSize = distributedReductionResponseInbox_.size();
        if (inboxSize > distributedReductionResponseInboxHighWater_) {
            statControlTransportInboxHighWater_->addData(
                inboxSize - distributedReductionResponseInboxHighWater_);
            distributedReductionResponseInboxHighWater_ = inboxSize;
        }
        recordDistributedReductionResponse(isMaxResponse);
        return;
    }

    if ((!isMaxRequest && !isSumRequest) || coreId_ != message.ownerCore ||
        message.expectedWorkers == 0 || message.expectedRows == 0 ||
        message.expectedCols == 0 || message.row >= message.expectedRows ||
        message.workerSlot >= message.expectedWorkers) {
        staleDrop();
        return;
    }

    DistributedReducerResult result = DistributedReducerResult::Invalid;
    if (isMaxRequest) {
        result = submitDistributedSoftmaxMax(message.jobId,
                                             message.tag,
                                             message.ownerCore,
                                             message.row,
                                             message.workerSlot,
                                             message.expectedWorkers,
                                             message.expectedRows,
                                             message.expectedCols,
                                             message.value, arithmetic_);
    } else {
        result = submitDistributedSoftmaxSum(message.jobId,
                                             message.tag,
                                             message.ownerCore,
                                             message.row,
                                             message.workerSlot,
                                             message.expectedWorkers,
                                             message.expectedRows,
                                             message.expectedCols,
                                             message.value, arithmetic_);
    }
    if (result != DistributedReducerResult::Accepted) {
        staleDrop();
        return;
    }

    double reducedValue = 0.0;
    const DistributedReducerResult ready = isMaxRequest
        ? distributedSoftmaxMaxReady(message.jobId,
                                     message.tag,
                                     message.ownerCore,
                                     message.row,
                                     message.workerSlot,
                                     &reducedValue)
        : distributedSoftmaxSumReady(message.jobId,
                                     message.tag,
                                     message.ownerCore,
                                     message.row,
                                     message.workerSlot,
                                     &reducedValue);
    if (ready == DistributedReducerResult::Pending) {
        return;
    }
    if (ready != DistributedReducerResult::Ready) {
        staleDrop();
        return;
    }

    const ControlTransportMessageKind responseKind = isMaxRequest
        ? ControlTransportMessageKind::MaxResponse
        : ControlTransportMessageKind::SumResponse;
    const DistributedReductionResponseFanoutKey fanoutKey(message.jobId,
                                                           message.tag,
                                                           message.ownerCore,
                                                           message.row,
                                                           responseKind);
    if (!distributedReductionResponseFanoutRows().insert(fanoutKey).second) {
        return;
    }

    for (uint32_t workerSlot = 0; workerSlot < message.expectedWorkers; ++workerSlot) {
        ControlTransportMessage response = message;
        response.kind = responseKind;
        response.workerSlot = workerSlot;
        response.value = reducedValue;
        if (!globalMem_->sendControlMessage(message.ownerCore + workerSlot, response)) {
            statRetryEvents_->addData(1);
            auto ownerJob = pendingJobOps_.find(message.tag);
            if (ownerJob != pendingJobOps_.end() &&
                ownerJob->second.desc.job_id == message.jobId &&
                ownerJob->second.desc.owner_core == message.ownerCore) {
                abortDistributedSoftmaxJob(&ownerJob->second);
            } else {
                abortDistributedSoftmaxRow(message.jobId,
                                           message.tag,
                                           message.ownerCore,
                                           message.row,
                                           workerSlot,
                                           message.expectedWorkers,
                                           message.expectedRows,
                                           message.expectedCols);
            }
            return;
        }
    }
}

void SFU::recordDistributedReductionRequest(bool maxStage)
{
    if (!modeledDistributedReductionEnabled() && !explicitDistributedReductionEnabled()) {
        return;
    }
    (maxStage ? statControlMaxRequests_ : statControlSumRequests_)->addData(1);
}

void SFU::recordDistributedReductionResponse(bool maxStage)
{
    if (!modeledDistributedReductionEnabled() && !explicitDistributedReductionEnabled()) {
        return;
    }
    (maxStage ? statControlMaxResponses_ : statControlSumResponses_)->addData(1);
}

void SFU::finish()
{
    output_.output("[SFU_ATTENTION_CONTROL] core=%u fused=%u empty_commands_elided=%llu arithmetic_removed=0\n",
        coreId_,unsigned(attentionFusedControl_),(unsigned long long)attentionEmptyCommandsElided_);
    if(workerAlu_)workerAlu_->retire(rowEngineCurrentCycle());
    if (attentionClusterEnable_) {
        const uint64_t now = getCurrentSimCycle();
        statAttentionClusterSfuBusyUnion_->addData(
            attentionClusterSfuActivity_.unionCycles(now));
        statAttentionClusterSfuBusySpan_->addData(
            attentionClusterSfuActivity_.spanCycles(now));
        statAttentionClusterSfuIdleGap_->addData(
            attentionClusterSfuActivity_.idleCycles(now));
        statAttentionClusterSfuMaxConcurrency_->addData(
            attentionClusterSfuActivity_.maxConcurrency());
    }
    output_.output(
        "GOLEM_TENSOR_LOCAL_STATS core=%" PRIu32
        " sfu_tensor_max_local_read_bytes=%" PRIu64
        " sfu_tensor_max_local_write_bytes=%" PRIu64
        " sfu_tensor_exp_sum_local_read_bytes=%" PRIu64
        " sfu_tensor_exp_sum_local_write_bytes=%" PRIu64
        " sfu_tensor_normalize_local_read_bytes=%" PRIu64
        " sfu_tensor_normalize_local_write_bytes=%" PRIu64
        " sfu_tensor_lane_buffer_high_water=%" PRIu64
        " sfu_tensor_local_retry_events=%" PRIu64
        " sfu_tensor_tile_stream_read_requests=%" PRIu64
        " sfu_tensor_tile_stream_write_requests=%" PRIu64
        " sfu_tensor_tile_stream_bytes_per_cycle=%" PRIu64
        " sfu_tensor_row_dispatches=%" PRIu64
        " sfu_tensor_row_dispatch_interval_cycles=%" PRIu64
        " sfu_tensor_hardware_backpressure_events=%" PRIu64 "\n",
        coreId_,
        tensorMaxLocalReadBytes_,
        tensorMaxLocalWriteBytes_,
        tensorExpSumLocalReadBytes_,
        tensorExpSumLocalWriteBytes_,
        tensorNormalizeLocalReadBytes_,
        tensorNormalizeLocalWriteBytes_,
        tensorLaneBufferHighWater_,
        tensorLocalRetryEvents_,
        tensorTileStreamReadRequests_,
        tensorTileStreamWriteRequests_,
        tileStreamBytesPerCycle_,
        tensorRowDispatches_,
        rowDispatchIntervalCycles_,
        tensorHardwareBackpressureEvents_);
    const auto reportPipeline = [this](
        const char* name, uint32_t lanes,
        const TensorHardwarePipeline& pipeline) {
        output_.output(
            "GOLEM_SFU_HW_PIPELINE core=%" PRIu32
            " unit=%s lanes=%" PRIu32
            " latency=%" PRIu64 " ii=%" PRIu64 " depth=%" PRIu32
            " accepted_tokens=%" PRIu64 " issue_wait_cycles=%" PRIu64
            " backpressure_events=%" PRIu64 " max_occupancy=%" PRIu64 " replicas=%u pending=%zu\n",
            coreId_, name, lanes,
            pipeline.latency, pipeline.initiationInterval, pipeline.queueDepth,
            pipeline.acceptedTokens, pipeline.issueWaitCycles,
            pipeline.backpressureEvents, pipeline.maxOccupancy, unsigned(pipeline.replicaCount()),
            size_t(std::count_if(pipeline.completionCycles.begin(), pipeline.completionCycles.end(),
                [this](uint64_t done) { return done > rowEngineCurrentCycle(); })));
        for (size_t i = 0; i < pipeline.replicas.size(); ++i)
            output_.output("[SFU_POOL_BANK] core=%u unit=%s bank=%zu accepted=%llu\n",
                coreId_, name, i, (unsigned long long)pipeline.replicas[i].accepted);
        if(pipeline.rom && std::string(name)!="online_exp")
            for(size_t i=0;i<pipeline.rom->reads.size();++i)
                output_.output("[SFU_ROM_BANK] core=%u function=%s bank=%zu read_ports=1 reads=%llu next_free_cycle=%llu\n",
                    coreId_,name,i,(unsigned long long)pipeline.rom->reads[i],
                    (unsigned long long)pipeline.rom->nextRead[i]);
    };
    reportPipeline("scale", rowEngineVectorLanes_, scalePipeline_);
    reportPipeline("max_compare", rowEngineVectorLanes_, maxComparePipeline_);
    reportPipeline("max_reduction", rowEngineVectorLanes_, maxReductionPipeline_);
    reportPipeline("exp", rowEngineExpLanes_, expPipeline_);
    reportPipeline("sum_reduction", rowEngineExpLanes_, sumReductionPipeline_);
    reportPipeline("online_max", 1, onlineMaxPipeline_);
    reportPipeline("online_exp", 1, onlineExpPipeline_);
    reportPipeline("online_mul", 2, onlineMulPipeline_);
    reportPipeline("online_add", 1, onlineAddPipeline_);
    reportPipeline("reciprocal", reciprocalLanes_, reciprocalPipeline_);
    reportPipeline("normalize", rowEngineVectorLanes_, normalizePipeline_);
    if(workerAlu_)reportPipeline("silu_direct_rom",rowEngineExpLanes_,siluDirectPipeline_);
    reportPipeline("vector_op", vectorOpLanes_, vectorOpPipeline_);
    reportPipeline("norm_reduce", vectorOpLanes_, rowReductionPipeline_);
    reportPipeline(arithmetic_.fp16() ? "norm_sqrt" : "norm_rsqrt", 1, rowRsqrtPipeline_);
    reportPipeline("norm_divide", vectorOpLanes_, rowDividePipeline_);
    reportPipeline("row_buffer_read", 1, rowReadPipeline_);
    reportPipeline("row_buffer_write", 1, rowWritePipeline_);
    std::printf("[SFU_ROW_PIPELINE] core=%u row_buffer_bytes=%zu row_high_water=%zu staging_bytes=%zu staging_high_water=%zu request_high_water=%zu resource_backpressure=%llu admission_backpressure=%llu read_bytes=%llu write_bytes=%llu\n",
        coreId_, rowScheduler_->rowCapacity(), rowScheduler_->rowHighWater,
        rowScheduler_->stagingCapacity(), rowScheduler_->stagingHighWater, rowScheduler_->requestHighWater,
        (unsigned long long)rowScheduler_->resourceBackpressure, (unsigned long long)rowScheduler_->admissionBackpressure,
        (unsigned long long)rowScheduler_->readBytes, (unsigned long long)rowScheduler_->writeBytes);
    std::printf("[SFU_ROW_OVERLAP] core=%u mode=%s beat_capacity=%zu beat_high_water=%zu row_beat_high_water=%zu issued_beats=%llu beat_backpressure=%llu active_cycles=%llu read_issues=%llu compute_issues=%llu write_issues=%llu read_wait=%llu compute_wait=%llu write_wait=%llu row_vpu_grants=%llu vector_vpu_grants=%llu\n",
        coreId_,rowScheduler_->overlaps()?"overlap":"serial",rowScheduler_->beatCapacity(),
        rowScheduler_->beatHighWater,rowScheduler_->rowBeatHighWater,
        (unsigned long long)rowScheduler_->issuedBeats,(unsigned long long)rowScheduler_->beatBackpressure,
        (unsigned long long)rowScheduler_->activeCycles,
        (unsigned long long)rowScheduler_->portIssues[0],(unsigned long long)rowScheduler_->portIssues[1],(unsigned long long)rowScheduler_->portIssues[2],
        (unsigned long long)rowScheduler_->portWaitCycles[0],(unsigned long long)rowScheduler_->portWaitCycles[1],(unsigned long long)rowScheduler_->portWaitCycles[2],
        (unsigned long long)sharedVectorArbiter_.rowGrants,(unsigned long long)sharedVectorArbiter_.vectorGrants);
    std::printf("[SFU_VECTOR_PIPELINE] core=%u fifo_elements=%zu fifo_high_water=%llu "
        "request_high_water=%llu fifo_backpressure_events=%llu resource_backpressure_events=%llu\n",
        coreId_, vectorScheduler_->fifoCapacity(),
        (unsigned long long)vectorScheduler_->fifoHighWater,
        (unsigned long long)vectorScheduler_->requestHighWater,
        (unsigned long long)vectorScheduler_->fifoBackpressureEvents,
        (unsigned long long)vectorScheduler_->resourceBackpressureEvents);
    if (verbose_ > 0) {
        output_.verbose(CALL_INFO, 1, 0,
            "SFU finish core=%" PRIu32 " inflight=%" PRIu32 "\n",
            coreId_, inflight_);
    }
}

bool SFU::issueSoftmaxTile(uint64_t descAddr, uint64_t tag)
{
    if (pendingSoftmaxOps_.count(tag)) return false;
    if (inflight_ >= maxInflight_) {
        statCreditStalls_->addData(1);
        return false;
    }

    SoftmaxOpState state = {};
    state.descAddr = descAddr;
    state.tag = tag;
    state.status = SFUStatus::Success;
    state.normalizeReady = false;

    if (!readSoftmaxDescriptor(descAddr, &state.desc)) {
        state.status = (globalMem_ == nullptr) ? SFUStatus::GlobalMemoryUnavailable
                                               : SFUStatus::InvalidDescriptor;
    } else {
        state.status = validateSoftmaxDescriptor(state.desc);
    }

    if (state.status == SFUStatus::Success && !readInputTile(state.desc, &state.inputTile)) {
        state.status = SFUStatus::InvalidDescriptor;
    }

    const bool convert = state.status == SFUStatus::Success && inputConversionEnabled_ && state.desc.elem_bytes==4;
    if (state.status == SFUStatus::Success && !convert) {
        computeTileStats(&state);
        state.normalizeReady = mergeTileStats(&state);
        state.status = SFUStatus::Pending;
    }
    state.conversionPending=convert;
    if(convert) state.status=SFUStatus::Pending;
    pendingSoftmaxOps_[tag] = state;
    if(convert) submitInputConversion(state.inputTile.size(),
        [this,tag]{return pendingSoftmaxOps_.count(tag) && pendingSoftmaxOps_.at(tag).conversionPending;},
        [this,tag](size_t begin,size_t count){auto& v=pendingSoftmaxOps_.at(tag).inputTile;
            for(size_t i=begin;i<begin+count;++i)v[i]=TEInputConversionAPI::round(v[i]);},
        [this,tag]{auto& op=pendingSoftmaxOps_.at(tag);op.conversionPending=false;
            computeTileStats(&op);statPartialSubmits_->addData(op.rowStats.size());
            op.normalizeReady=mergeTileStats(&op);});

    ++inflight_;
    statOpsIssued_->addData(1);
    statSoftmaxTiles_->addData(1);
    if (state.status == SFUStatus::Success || state.status == SFUStatus::Pending) {
        statPartialSubmits_->addData(state.rowStats.size());
    }
    return true;
}

bool SFU::issuePrimitive(uint64_t descAddr, uint64_t tag)
{
    if (pendingPrimitiveOps_.count(tag)) return false;
    if (inflight_ >= maxInflight_) {
        statCreditStalls_->addData(1);
        return false;
    }

    PrimitiveOpState state = {};
    state.descAddr = descAddr;
    state.tag = tag;
    state.status = SFUStatus::Success;

    if (!readPrimitiveDescriptor(descAddr, &state.desc)) {
        state.status = (globalMem_ == nullptr) ? SFUStatus::GlobalMemoryUnavailable
                                               : SFUStatus::InvalidDescriptor;
    } else {
        state.status = validatePrimitiveDescriptor(state.desc);
    }

    if (state.status == SFUStatus::Success && !readPrimitiveInput(state.desc, &state.input0)) {
        state.status = SFUStatus::InvalidDescriptor;
    }
    const bool convert = state.status == SFUStatus::Success && inputConversionEnabled_ && state.desc.dtype==GOLEM_DTYPE_FP32_VALUE;
    if (state.status == SFUStatus::Success && !convert && !executePrimitive(&state)) {
        state.status = SFUStatus::InvalidDescriptor;
    }
    if (state.status == SFUStatus::Success && !convert && !writePrimitiveOutput(state.desc, state.output)) {
        state.status = SFUStatus::InvalidDescriptor;
    }

    if(convert) state.status=SFUStatus::Pending;
    pendingPrimitiveOps_[tag] = state;
    if(convert) submitInputConversion(state.input0.size(),
        [this,tag]{return pendingPrimitiveOps_.count(tag) && pendingPrimitiveOps_.at(tag).status==SFUStatus::Pending;},
        [this,tag](size_t begin,size_t count){auto& v=pendingPrimitiveOps_.at(tag).input0;
            for(size_t i=begin;i<begin+count;++i)v[i]=TEInputConversionAPI::round(v[i]);},
        [this,tag]{auto& op=pendingPrimitiveOps_.at(tag);
            op.status=executePrimitive(&op) && writePrimitiveOutput(op.desc,op.output)
                ? SFUStatus::Success : SFUStatus::InvalidDescriptor;
            if(op.status==SFUStatus::Success)statPrimitiveElems_->addData(primitiveProcessedElems(op.desc));});

    ++inflight_;
    statOpsIssued_->addData(1);
    if (state.status == SFUStatus::Success) {
        statPrimitiveElems_->addData(primitiveProcessedElems(state.desc));
    } else {
        statPrimitiveElems_->addData(0);
    }
    return true;
}

bool SFU::issuePrimitiveBatch(uint64_t descAddr, uint64_t tag)
{
    if (pendingPrimitiveBatchOps_.count(tag)) return false;
    if (inflight_ >= maxInflight_) {
        statCreditStalls_->addData(1);
        return false;
    }

    PrimitiveBatchOpState state = {};
    state.descAddr = descAddr;
    state.tag = tag;
    state.status = SFUStatus::Success;
    state.processedElems = 0;

    if (!readPrimitiveBatchDescriptor(descAddr, &state.desc)) {
        state.status = (globalMem_ == nullptr) ? SFUStatus::GlobalMemoryUnavailable
                                               : SFUStatus::InvalidDescriptor;
    } else {
        state.status = validatePrimitiveBatchDescriptor(state.desc);
    }

    if(state.status==SFUStatus::Success)state.status=SFUStatus::Pending;
    pendingPrimitiveBatchOps_[tag] = state;
    if(state.status==SFUStatus::Pending)advancePrimitiveBatch(tag);

    ++inflight_;
    statOpsIssued_->addData(1);
    return true;
}

void SFU::advancePrimitiveBatch(uint64_t tag)
{
    auto& batch=pendingPrimitiveBatchOps_.at(tag);
    while(batch.childIndex<batch.desc.desc_count) {
        auto& child=batch.child;child=PrimitiveOpState{};
        const uint64_t addr=batch.desc.desc_array_gm_addr+uint64_t(batch.childIndex)*sizeof(SFUPrimitiveDesc);
        if(!readPrimitiveDescriptor(addr,&child.desc) || validatePrimitiveDescriptor(child.desc)!=SFUStatus::Success ||
           !readPrimitiveInput(child.desc,&child.input0)) {batch.status=SFUStatus::InvalidDescriptor;return;}
        auto complete=[this,tag]() {
            auto& b=pendingPrimitiveBatchOps_.at(tag);auto& c=b.child;
            if(!executePrimitive(&c) || !writePrimitiveOutput(c.desc,c.output)) {
                b.status=SFUStatus::InvalidDescriptor;return;
            }
            const uint64_t n=primitiveProcessedElems(c.desc);b.processedElems+=n;
            statPrimitiveElems_->addData(n);++b.childIndex;
        };
        if(inputConversionEnabled_ && child.desc.dtype==GOLEM_DTYPE_FP32_VALUE) {
            const auto index=batch.childIndex;
            submitInputConversion(child.input0.size(),
                [this,tag,index]{return pendingPrimitiveBatchOps_.count(tag) &&
                    pendingPrimitiveBatchOps_.at(tag).status==SFUStatus::Pending &&
                    pendingPrimitiveBatchOps_.at(tag).childIndex==index;},
                [this,tag](size_t begin,size_t count){auto& v=pendingPrimitiveBatchOps_.at(tag).child.input0;
                    for(size_t i=begin;i<begin+count;++i)v[i]=TEInputConversionAPI::round(v[i]);},
                [this,tag,complete]{complete();if(pendingPrimitiveBatchOps_.at(tag).status==SFUStatus::Pending)advancePrimitiveBatch(tag);});
            return;
        }
        complete();if(batch.status!=SFUStatus::Pending)return;
    }
    batch.status=SFUStatus::Success;
}

bool SFU::issueJob(uint64_t descAddr, uint64_t tag)
{
    auto existing = pendingJobOps_.find(tag);
    if (existing != pendingJobOps_.end()) {
        // Duplicate tags poison the shared tag identity; preserving either job would be ambiguous.
        abortDistributedSoftmaxJob(&existing->second);
        existing->second.status = SFUStatus::InvalidDescriptor;
        existing->second.conversionPending = false;
        existing->second.stage = SoftmaxJobStage::Complete;
        statRetryEvents_->addData(1);
        return true;
    }
    if (inflight_ >= maxInflight_) {
        statCreditStalls_->addData(1);
        return false;
    }

    JobOpState state = {};
    state.descAddr = descAddr;
    state.tag = tag;
    state.status = SFUStatus::Success;
    state.processedElems = 0;

    if (!readJobDescriptor(descAddr, &state.desc)) {
        state.status = (globalMem_ == nullptr) ? SFUStatus::GlobalMemoryUnavailable
                                               : SFUStatus::InvalidDescriptor;
    } else {
        state.status = validateJobDescriptor(state.desc);
    }

    if (state.status == SFUStatus::Success &&
        (state.desc.flags & SFU_JOB_FLAG_DISTRIBUTED_COLUMNS) != 0) {
        for (uint32_t row = 0; row < state.desc.rows; ++row) {
            if (distributedSoftmaxRowAborted(distributedSoftmaxReducerKey(
                    state.desc.job_id, state.tag, state.desc.owner_core, row))) {
                // Abort tombstones reserve this transport identity until a generation exists.
                state.status = SFUStatus::InvalidDescriptor;
                statRetryEvents_->addData(1);
                break;
            }
        }
    }

    const bool tensorRowEngineJob = state.status == SFUStatus::Success &&
        (state.desc.flags & SFU_JOB_FLAG_TENSOR_ROW_ENGINE) != 0;
    if (tensorRowEngineJob &&
        !readTensorJobParams(state.desc.params_addr, &state.tensorParams)) {
        state.status = SFUStatus::InvalidDescriptor;
    }
    if (tensorRowEngineJob && state.status == SFUStatus::Success) {
        state.attentionMode =
            state.tensorParams.version == SFU_SOFTMAX_JOB_PARAMS_VERSION_ATTENTION;
        state.attentionCausal = state.attentionMode &&
            (state.tensorParams.flags & SFU_SOFTMAX_PARAMS_FLAG_CAUSAL) != 0;
        if (state.attentionMode) {
            const float headDim = static_cast<float>(state.tensorParams.reserved0);
            state.attentionScale = arithmetic_.rsqrt(headDim);
            statAttentionJobs_->addData(1);
        }
    }
    const bool tensorRowEngineBusy = tensorRowEngineJob &&
        std::any_of(pendingJobOps_.begin(), pendingJobOps_.end(),
                    [](const auto& entry) {
                        return entry.second.status == SFUStatus::Pending &&
                            (entry.second.desc.flags & SFU_JOB_FLAG_TENSOR_ROW_ENGINE) != 0;
                    });
    if (tensorRowEngineBusy) {
        statCreditStalls_->addData(1);
        return false;
    }
    const bool rmsNormJob = state.status == SFUStatus::Success &&
        state.desc.op_type == static_cast<uint32_t>(SFUJobOp::RMSNORM);
    const bool rowEngineJob = state.status == SFUStatus::Success &&
        (state.desc.flags & SFU_JOB_FLAG_ROW_ENGINE_MODEL) != 0;
    const bool convertJob=state.status==SFUStatus::Success && inputConversionEnabled_ &&
        state.desc.dtype==GOLEM_DTYPE_FP32_VALUE && !tensorRowEngineJob && !rmsNormJob &&
        !(state.desc.flags & SFU_JOB_FLAG_DISTRIBUTED_ABORT);
    state.conversionPending=convertJob;
    if(convertJob)state.conversionId=++nextInputConversionId_;
    if(convertJob && !rowEngineJob)state.status=SFUStatus::Pending;
    if (state.status == SFUStatus::Success && !rowEngineJob &&
        !rmsNormJob && !executeJob(&state)) {
        abortDistributedSoftmaxJob(&state);
        state.status = SFUStatus::InvalidDescriptor;
    }
    if (rowEngineJob) {
        uint64_t maxCycles = 0;
        uint64_t expSumCycles = 0;
        uint64_t normalizeCycles = 0;
        uint64_t maxStartCycles = 0;
        uint64_t maxEndCycles = 0;
        uint64_t expSumStartCycles = 0;
        uint64_t expSumEndCycles = 0;
        uint64_t normalizeStartCycles = 0;
        uint64_t normalizeEndCycles = 0;
        SFUJobDesc modeledDesc = state.desc;
        if (tensorRowEngineJob) {
            modeledDesc.rows = static_cast<uint32_t>(
                ceilDiv(state.desc.rows, state.desc.worker_cores));
        }
        state.rowEngineModeledCycles = rowEngineModeledCycles(
            modeledDesc, &maxCycles, &expSumCycles, &normalizeCycles,
            &maxStartCycles, &maxEndCycles, &expSumStartCycles, &expSumEndCycles,
            &normalizeStartCycles, &normalizeEndCycles);
        state.rowEngineIssueTick = getCurrentSimCycle();
        state.rowEngineStartTick = tensorRowEngineJob
            ? state.rowEngineIssueTick
            : std::max(state.rowEngineIssueTick, rowEngineFreeTick_);
        state.rowEngineReadyTick = 0;
        if (tensorRowEngineJob && state.attentionMode) {
            // 1/sqrt(D) is descriptor/setup state, not a per-tile datapath op.
            state.attentionRsqrtReadyTick = state.rowEngineIssueTick;
        }
        if (!tensorRowEngineJob) {
            const uint64_t modeledTicks = ceilMulDiv(
                state.rowEngineModeledCycles,
                rowEngineTimebaseTicksPerSecond_,
                rowEngineAcceleratorClockHz_);
            state.rowEngineReadyTick = state.rowEngineStartTick + modeledTicks;
            rowEngineFreeTick_ = state.rowEngineReadyTick;
        }
        state.status = SFUStatus::Pending;
        statRowEngineJobs_->addData(1);
        statRowEngineRows_->addData(state.desc.rows);
        statRowEngineMaxCycles_->addData(maxCycles);
        statRowEngineExpSumCycles_->addData(expSumCycles);
        statRowEngineNormalizeCycles_->addData(normalizeCycles);
        statRowEngineMaxStartCycles_->addData(maxStartCycles);
        statRowEngineMaxEndCycles_->addData(maxEndCycles);
        statRowEngineExpSumStartCycles_->addData(expSumStartCycles);
        statRowEngineExpSumEndCycles_->addData(expSumEndCycles);
        statRowEngineNormalizeStartCycles_->addData(normalizeStartCycles);
        statRowEngineNormalizeEndCycles_->addData(normalizeEndCycles);
        statRowEngineModeledCycles_->addData(state.rowEngineModeledCycles);
        statRowEngineQueueWaitCycles_->addData(ceilMulDiv(
            state.rowEngineStartTick - state.rowEngineIssueTick,
            rowEngineAcceleratorClockHz_,
            rowEngineTimebaseTicksPerSecond_));
        statRowEngineIssueTick_->addData(state.rowEngineIssueTick);
        statRowEngineStartTick_->addData(state.rowEngineStartTick);
        if (!tensorRowEngineJob) {
            statRowEngineReadyTick_->addData(state.rowEngineReadyTick);
        }
    }
    if (state.status != SFUStatus::Success && state.status != SFUStatus::Pending && verbose_ > 0) {
        output_.verbose(
            CALL_INFO,
            1,
            0,
            "SFU job rejected core=%" PRIu32 " status=%" PRIu64
            " input=0x%" PRIx64 " output=0x%" PRIx64
            " op=%" PRIu32 " dtype=%" PRIu32 " rows=%" PRIu32 " cols=%" PRIu32
            " chunk=%" PRIu32 " workers=%" PRIu32 " slot=%" PRIu32
            " active_workers=%" PRIu32 " flags=0x%" PRIx32 "\n",
            coreId_,
            static_cast<uint64_t>(state.status),
            state.desc.input0_addr,
            state.desc.output_addr,
            state.desc.op_type,
            state.desc.dtype,
            state.desc.rows,
            state.desc.cols,
            state.desc.chunk_elems,
            state.desc.worker_cores,
            state.desc.reserved0,
            activeWorkerCores_,
            state.desc.flags);
    }

    pendingJobOps_[tag] = state;
    if(convertJob) {
        const auto& d=state.desc;
        const size_t cols=(d.flags & SFU_JOB_FLAG_DISTRIBUTED_COLUMNS)
            ? workerColumnEnd(d.cols,d.reserved0,d.worker_cores)-workerColumnBegin(d.cols,d.reserved0,d.worker_cores) : d.cols;
        // Legacy functional descriptors have no timed SRAM transactions. Reserve
        // the real shared conversion capacity, then evaluate their existing
        // operand-rounding functions at completion. Production tensor inputs
        // instead convert actual ACKed context payload beat by beat.
        const uint64_t conversionId=state.conversionId;
        if(cols) submitInputConversion(size_t(d.rows)*cols,
            [this,tag,conversionId]{return pendingJobOps_.count(tag) && pendingJobOps_.at(tag).conversionPending &&
                pendingJobOps_.at(tag).conversionId==conversionId;},
            [](size_t,size_t){},[this,tag,rowEngineJob]{auto& op=pendingJobOps_.at(tag);op.conversionPending=false;
                if(rowEngineJob) {
                    const uint64_t ticks=ceilMulDiv(op.rowEngineModeledCycles,rowEngineTimebaseTicksPerSecond_,rowEngineAcceleratorClockHz_);
                    op.rowEngineReadyTick=std::max(op.rowEngineStartTick,getCurrentSimCycle())+ticks;
                    rowEngineFreeTick_=std::max(rowEngineFreeTick_,op.rowEngineReadyTick);
                } else {
                    op.status=SFUStatus::Success;
                    if(!executeJob(&op)) {abortDistributedSoftmaxJob(&op);op.status=SFUStatus::InvalidDescriptor;}
                    else statPrimitiveElems_->addData(op.processedElems);
                }
            });
        else {
            auto& op=pendingJobOps_[tag];op.conversionPending=false;op.status=SFUStatus::Success;
            if(!executeJob(&op))op.status=SFUStatus::InvalidDescriptor;
        }
    }

    if (rmsNormJob) {
        pendingJobOps_[tag].status = SFUStatus::Pending;
        startRmsNormJob(tag);
    }

    if (tensorRowEngineJob && state.status == SFUStatus::Pending &&
        !state.attentionMode &&
        !startTensorRowEngineJob(tag)) {
        pendingJobOps_[tag].status = SFUStatus::InvalidDescriptor;
    }

    ++inflight_;
    statOpsIssued_->addData(1);
    if (state.status == SFUStatus::Success || state.status == SFUStatus::Pending) {
        statPrimitiveElems_->addData(state.processedElems);
    }
    return true;
}

bool SFU::wait(uint64_t tag, uint64_t* status)
{
    SFUStatus opStatus = SFUStatus::Success;
    auto it = pendingSoftmaxOps_.find(tag);
    if (it != pendingSoftmaxOps_.end()) {
        SoftmaxOpState& state = it->second;
        if (state.status == SFUStatus::Pending && !state.conversionPending && tileGlobalStatsReady(state)) {
            state.normalizeReady = true;
            state.status = normalizeTile(&state) ? SFUStatus::Success : SFUStatus::InvalidDescriptor;
            if (state.status == SFUStatus::Success) {
                statPartialDone_->addData(state.rowStats.size());
            }
        }

        opStatus = state.status;
        if (opStatus == SFUStatus::Pending) {
            statCrossTileWaitCycles_->addData(1);
            if (status != nullptr) {
                *status = static_cast<uint64_t>(SFUStatus::Pending);
            }
            return false;
        }

        pendingSoftmaxOps_.erase(it);
    } else {
        auto primitiveIt = pendingPrimitiveOps_.find(tag);
        if (primitiveIt != pendingPrimitiveOps_.end()) {
            opStatus = primitiveIt->second.status;
            if(opStatus==SFUStatus::Pending) {if(status)*status=uint64_t(opStatus);return false;}
            pendingPrimitiveOps_.erase(primitiveIt);
        } else {
            auto batchIt = pendingPrimitiveBatchOps_.find(tag);
            if (batchIt != pendingPrimitiveBatchOps_.end()) {
                opStatus = batchIt->second.status;
                if(opStatus==SFUStatus::Pending) {if(status)*status=uint64_t(opStatus);return false;}
                pendingPrimitiveBatchOps_.erase(batchIt);
            } else {
                auto jobIt = pendingJobOps_.find(tag);
                if (jobIt != pendingJobOps_.end()) {
                    JobOpState& state = jobIt->second;
                    if(state.conversionPending) {if(status)*status=uint64_t(SFUStatus::Pending);return false;}
                    if (state.status == SFUStatus::Pending && state.rmsNormPhase == 5)
                        tryRmsNormVector(tag);
                    if (state.status == SFUStatus::Pending &&
                        state.desc.op_type == static_cast<uint32_t>(SFUJobOp::RMSNORM) &&
                        state.rmsNormPhase == 3 && state.rmsNormResult.completed &&
                        getCurrentSimCycle() >= state.rmsNormResult.readyTick) {
                        startRmsNormOutputDma(tag);
                    }
                    if (state.status == SFUStatus::Pending &&
                        (state.desc.flags & SFU_JOB_FLAG_ROW_ENGINE_MODEL) != 0) {
                        if ((state.desc.flags & SFU_JOB_FLAG_TENSOR_ROW_ENGINE) != 0) {
                            if (state.attentionMode && !state.tensorStarted) {
                                if (getCurrentSimCycle() >= state.attentionRsqrtReadyTick) {
                                    statAttentionRsqrtReadyTick_->addData(getCurrentSimCycle());
                                    if (!startTensorRowEngineJob(state.tag)) {
                                        state.status = SFUStatus::InvalidDescriptor;
                                    }
                                } else {
                                    statRowEngineWaitPolls_->addData(1);
                                }
                            }
                            if (state.tensorStarted) {
                                finishTensorJobIfReady(&state);
                            }
                        } else if (getCurrentSimCycle() >= state.rowEngineReadyTick) {
                            if (executeJob(&state)) {
                                state.status = SFUStatus::Success;
                                statRowEngineCompletedJobs_->addData(1);
                                statRowEngineCompletionObservedTick_->addData(getCurrentSimCycle());
                            } else {
                                state.status = SFUStatus::InvalidDescriptor;
                            }
                        } else {
                            statRowEngineWaitPolls_->addData(1);
                        }
                    }
                    if (state.status == SFUStatus::Pending &&
                        (state.desc.flags & SFU_JOB_FLAG_DISTRIBUTED_COLUMNS) != 0 &&
                        !advanceDistributedSoftmaxJob(&state)) {
                        abortDistributedSoftmaxJob(&state);
                        state.status = SFUStatus::InvalidDescriptor;
                    }
                    opStatus = state.status;
                    if (opStatus == SFUStatus::Pending) {
                        if ((state.desc.flags & SFU_JOB_FLAG_ROW_ENGINE_MODEL) == 0) {
                            statCrossTileWaitCycles_->addData(1);
                        }
                        if (status != nullptr) {
                            *status = static_cast<uint64_t>(SFUStatus::Pending);
                        }
                        return false;
                    }
                    if ((state.desc.flags & SFU_JOB_FLAG_TENSOR_ROW_ENGINE) != 0) {
                        statTensorGuestWaitObservedTick_->addData(getCurrentSimCycle());
                    }
                    clearDistributedReductionResponseInbox(state);
                    pendingJobOps_.erase(jobIt);
                }
            }
        }
    }

    if (inflight_ > 0) {
        --inflight_;
    }
    if (status != nullptr) {
        *status = static_cast<uint64_t>(opStatus);
    }
    return true;
}

bool SFU::completionTick(uint64_t tag, uint64_t* tick) const
{
    const auto it = pendingJobOps_.find(tag);
    if (it == pendingJobOps_.end()) return false;
    if (it->second.status == SFUStatus::Pending &&
        it->second.desc.op_type == static_cast<uint32_t>(SFUJobOp::RMSNORM) &&
        it->second.rmsNormPhase == 3 && it->second.rmsNormResult.completed) {
        if (tick != nullptr) *tick = it->second.rmsNormResult.readyTick;
        return true;
    }
    if (
        (it->second.desc.flags & SFU_JOB_FLAG_ROW_ENGINE_MODEL) == 0 ||
        it->second.status != SFUStatus::Pending) {
        return false;
    }
    if (tick != nullptr) {
        const JobOpState& state = it->second;
        if ((state.desc.flags & SFU_JOB_FLAG_TENSOR_ROW_ENGINE) != 0) {
            return false;
        }
        *tick = state.rowEngineReadyTick;
    }
    return true;
}

void SFU::startRmsNormJob(uint64_t tag)
{
    auto it = pendingJobOps_.find(tag);
    if (it == pendingJobOps_.end()) return;
    JobOpState& state = it->second;
    state.rmsNormPhase = 1;
    state.rowEngineIssueTick = getCurrentSimCycle();
    const SFUJobDesc& desc = state.desc;
    const size_t inputBytes = static_cast<size_t>(desc.elem_count) * sizeof(uint16_t);
    globalMem_->dma_read_from_host_to_globalmem(
        desc.input0_addr, inputBytes, desc.scratch_addr,
        [this, tag](bool ok) { onRmsNormInputDma(tag, ok); });
}

void SFU::onRmsNormInputDma(uint64_t tag, bool ok)
{
    auto it = pendingJobOps_.find(tag);
    if (it == pendingJobOps_.end() || it->second.status != SFUStatus::Pending ||
        it->second.rmsNormPhase != 1) return;
    JobOpState& state = it->second;
    if (!ok) {
        state.status = SFUStatus::GlobalMemoryUnavailable;
        return;
    }
    state.rmsNormPhase = 2;
    const SFUJobDesc& desc = state.desc;
    const size_t inputBytes = static_cast<size_t>(desc.elem_count) * sizeof(uint16_t);
    globalMem_->dma_read_from_host_to_globalmem(
        desc.input1_addr, static_cast<size_t>(desc.cols) * sizeof(uint16_t),
        desc.scratch_addr + inputBytes,
        [this, tag](bool gammaOk) { onRmsNormGammaDma(tag, gammaOk); });
}

void SFU::onRmsNormGammaDma(uint64_t tag, bool ok)
{
    auto it = pendingJobOps_.find(tag);
    if (it == pendingJobOps_.end() || it->second.status != SFUStatus::Pending ||
        it->second.rmsNormPhase != 2) return;
    JobOpState& state = it->second;
    if (!ok) {
        state.status = SFUStatus::GlobalMemoryUnavailable;
        return;
    }
    const SFUJobDesc& desc = state.desc;
    const size_t inputBytes = static_cast<size_t>(desc.elem_count) * sizeof(uint16_t);
    const size_t gammaBytes = static_cast<size_t>(desc.cols) * sizeof(uint16_t);
    std::vector<uint8_t> inputRaw;
    std::vector<uint8_t> gammaRaw;
    globalMem_->rd_from_globalmem(desc.scratch_addr, inputBytes, inputRaw);
    globalMem_->rd_from_globalmem(desc.scratch_addr + inputBytes,
                                  gammaBytes, gammaRaw);
    if (inputRaw.size() != inputBytes || gammaRaw.size() != gammaBytes) {
        state.status = SFUStatus::GlobalMemoryUnavailable;
        return;
    }
    std::vector<double> input(desc.elem_count);
    std::vector<double> gamma(desc.cols);
    for (size_t index = 0; index < input.size(); ++index) {
        uint16_t bits = 0;
        std::memcpy(&bits, inputRaw.data() + index * sizeof(bits), sizeof(bits));
        input[index] = golem_fp16_to_float(bits);
    }
    for (size_t index = 0; index < gamma.size(); ++index) {
        uint16_t bits = 0;
        std::memcpy(&bits, gammaRaw.data() + index * sizeof(bits), sizeof(bits));
        gamma[index] = golem_fp16_to_float(bits);
    }
    state.rmsNormInput = std::move(input);
    state.rmsNormGamma = std::move(gamma);
    state.rmsNormPhase = 5;
    tryRmsNormVector(tag);
}

void SFU::tryRmsNormVector(uint64_t tag)
{
    auto& state = pendingJobOps_.at(tag);
    const auto& desc = state.desc;
    SFUVectorRequest request{};
    request.op = SFUVectorOp::RmsNorm;
    request.input = &state.rmsNormInput;
    request.coefficients = &state.rmsNormGamma;
    request.rowWidth = desc.cols;
    const uint32_t epsilonBits = static_cast<uint32_t>(desc.reserved1);
    std::memcpy(&request.epsilon, &epsilonBits, sizeof(request.epsilon));
    if (!issueVectorOp(request, &state.rmsNormResult)) return; // Admission backpressure.
    state.rmsNormInput.clear(); state.rmsNormGamma.clear();
    state.rmsNormPhase = 3;
    state.processedElems = desc.elem_count;
    statPrimitiveElems_->addData(desc.elem_count);
}

void SFU::startRmsNormOutputDma(uint64_t tag)
{
    auto it = pendingJobOps_.find(tag);
    if (it == pendingJobOps_.end() || it->second.rmsNormPhase != 3) return;
    JobOpState& state = it->second;
    const SFUJobDesc& desc = state.desc;
    std::vector<uint8_t> output(state.rmsNormResult.values.size() * sizeof(uint16_t));
    for (size_t index = 0; index < state.rmsNormResult.values.size(); ++index) {
        const uint16_t bits = golem_float_to_fp16(
            static_cast<float>(state.rmsNormResult.values[index]));
        std::memcpy(output.data() + index * sizeof(bits), &bits, sizeof(bits));
    }
    const uint64_t outputLocal = desc.scratch_addr +
        static_cast<uint64_t>(desc.elem_count + desc.cols) * sizeof(uint16_t);
    globalMem_->wr_to_globalmem(outputLocal, output.size(), output);
    state.rmsNormResult.values.clear();
    state.rmsNormPhase = 4;
    globalMem_->dma_write_from_globalmem_to_host(
        outputLocal, desc.output_addr, output.size(),
        [this, tag](bool ok) {
            auto pending = pendingJobOps_.find(tag);
            if (pending == pendingJobOps_.end() ||
                pending->second.status != SFUStatus::Pending ||
                pending->second.rmsNormPhase != 4) return;
            JobOpState& completed = pending->second;
            completed.status = ok ? SFUStatus::Success :
                SFUStatus::GlobalMemoryUnavailable;
            const uint64_t elapsedCycles = ceilMulDiv(
                getCurrentSimCycle() - completed.rowEngineIssueTick,
                rowEngineAcceleratorClockHz_,
                rowEngineTimebaseTicksPerSecond_);
            output_.output(
                "[SFU_RMSNORM] core=%" PRIu32 " tag=%" PRIu64
                " rows=%" PRIu32 " cols=%" PRIu32
                " issue_tick=%" PRIu64 " vector_ready_tick=%" PRIu64
                " complete_tick=%" PRIu64 " elapsed_cycles=%" PRIu64
                " vector_cycles=%" PRIu64
                " status=%" PRIu64 "\n",
                coreId_, tag, completed.desc.rows, completed.desc.cols,
                completed.rowEngineIssueTick,
                completed.rmsNormResult.readyTick, getCurrentSimCycle(),
                elapsedCycles,
                completed.rmsNormResult.modeledCycles,
                static_cast<uint64_t>(completed.status));
        });
}

bool SFU::readPrimitiveDescriptor(uint64_t descAddr, SFUPrimitiveDesc* desc)
{
    if (globalMem_ == nullptr || desc == nullptr || descAddr == 0) {
        return false;
    }

    std::vector<uint8_t> raw;
    globalMem_->rd_from_globalmem(descAddr, sizeof(SFUPrimitiveDesc), raw);
    if (raw.size() != sizeof(SFUPrimitiveDesc)) {
        return false;
    }

    std::memcpy(desc, raw.data(), sizeof(SFUPrimitiveDesc));
    return true;
}

bool SFU::readPrimitiveBatchDescriptor(uint64_t descAddr, SFUPrimitiveBatchDesc* desc)
{
    if (globalMem_ == nullptr || desc == nullptr || descAddr == 0) {
        return false;
    }

    std::vector<uint8_t> raw;
    globalMem_->rd_from_globalmem(descAddr, sizeof(SFUPrimitiveBatchDesc), raw);
    if (raw.size() != sizeof(SFUPrimitiveBatchDesc)) {
        return false;
    }

    std::memcpy(desc, raw.data(), sizeof(SFUPrimitiveBatchDesc));
    return true;
}

bool SFU::readJobDescriptor(uint64_t descAddr, SFUJobDesc* desc)
{
    if (globalMem_ == nullptr || desc == nullptr || descAddr == 0) {
        return false;
    }

    std::vector<uint8_t> raw;
    globalMem_->rd_from_globalmem(descAddr, sizeof(SFUJobDesc), raw);
    if (raw.size() != sizeof(SFUJobDesc)) {
        return false;
    }

    std::memcpy(desc, raw.data(), sizeof(SFUJobDesc));
    return true;
}

bool SFU::readTensorJobParams(uint64_t paramsAddr, SFUSoftmaxJobParamsV1* params)
{
    if (globalMem_ == nullptr || params == nullptr || paramsAddr == 0) {
        return false;
    }
    std::vector<uint8_t> raw;
    globalMem_->rd_from_globalmem(paramsAddr, sizeof(SFUSoftmaxJobParamsV1), raw);
    if (raw.size() != sizeof(SFUSoftmaxJobParamsV1)) {
        return false;
    }
    std::memcpy(params, raw.data(), sizeof(SFUSoftmaxJobParamsV1));
    const bool legacy = params->version == SFU_SOFTMAX_JOB_PARAMS_VERSION &&
        params->flags == 0;
    const bool attention =
        params->version == SFU_SOFTMAX_JOB_PARAMS_VERSION_ATTENTION &&
        (params->flags & SFU_SOFTMAX_PARAMS_FLAG_ATTENTION) != 0 &&
        (params->flags & ~(SFU_SOFTMAX_PARAMS_FLAG_ATTENTION |
                           SFU_SOFTMAX_PARAMS_FLAG_CAUSAL)) == 0 &&
        params->reserved0 != 0;
    return params->magic == SFU_SOFTMAX_JOB_PARAMS_MAGIC &&
        (legacy || attention) &&
        params->size_bytes == sizeof(SFUSoftmaxJobParamsV1) &&
        params->hbm_layout == SFU_SOFTMAX_HBM_LAYOUT_BAND_STRIPED &&
        params->data_node_mask != 0 && params->node_stride_bytes != 0 &&
        params->rows_per_band != 0 && params->coordinator_core == coreId_;
}

SFUStatus SFU::validatePrimitiveDescriptor(const SFUPrimitiveDesc& desc) const
{
    if (desc.dtype != GOLEM_DTYPE_FP32_VALUE && desc.dtype != GOLEM_DTYPE_FP16_VALUE) {
        return SFUStatus::UnsupportedElemBytes;
    }
    if (desc.input0_gm_addr == 0 || desc.output_gm_addr == 0 || desc.elem_count == 0) {
        return SFUStatus::InvalidShape;
    }
    const uint32_t elemBytes = desc.dtype == GOLEM_DTYPE_FP16_VALUE ? 2 : sizeof(float);
    if (effectiveStride(desc.input0_stride_bytes) < elemBytes ||
        effectiveStride(desc.output_stride_bytes) < elemBytes) {
        return SFUStatus::InvalidShape;
    }

    switch (desc.op) {
        case static_cast<uint32_t>(SFUPrimitiveOp::EXP):
        case static_cast<uint32_t>(SFUPrimitiveOp::LOG):
        case static_cast<uint32_t>(SFUPrimitiveOp::RECIPROCAL):
        case static_cast<uint32_t>(SFUPrimitiveOp::RSQRT):
        case static_cast<uint32_t>(SFUPrimitiveOp::TANH):
        case static_cast<uint32_t>(SFUPrimitiveOp::SIGMOID):
        case static_cast<uint32_t>(SFUPrimitiveOp::REDUCE_MAX):
        case static_cast<uint32_t>(SFUPrimitiveOp::REDUCE_SUM):
            return SFUStatus::Success;
        default:
            return SFUStatus::InvalidDescriptor;
    }
}

SFUStatus SFU::validatePrimitiveBatchDescriptor(const SFUPrimitiveBatchDesc& desc) const
{
    if (desc.desc_array_gm_addr == 0 || desc.desc_count == 0 ||
        desc.desc_count > GOLEM_SFU_PRIMITIVE_BATCH_MAX_DESCS) {
        return SFUStatus::InvalidShape;
    }
    return SFUStatus::Success;
}

SFUStatus SFU::validateJobDescriptor(const SFUJobDesc& desc) const
{
    constexpr uint32_t supportedFlags = SFU_JOB_FLAG_DISTRIBUTED_COLUMNS |
        SFU_JOB_FLAG_DISTRIBUTED_ABORT | SFU_JOB_FLAG_ROW_ENGINE_MODEL |
        SFU_JOB_FLAG_TENSOR_ROW_ENGINE;
    if ((desc.flags & ~supportedFlags) != 0 ||
        ((desc.flags & SFU_JOB_FLAG_DISTRIBUTED_ABORT) != 0 &&
         (desc.flags & SFU_JOB_FLAG_DISTRIBUTED_COLUMNS) == 0)) {
        return SFUStatus::InvalidDescriptor;
    }
    if (desc.dtype != GOLEM_DTYPE_FP32_VALUE && desc.dtype != GOLEM_DTYPE_FP16_VALUE) {
        return SFUStatus::UnsupportedElemBytes;
    }
    if (desc.input0_addr == 0 || desc.output_addr == 0) {
        return SFUStatus::InvalidShape;
    }
    if (desc.worker_cores == 0 || desc.chunk_elems == 0) {
        return SFUStatus::InvalidShape;
    }
    if ((desc.flags & SFU_JOB_FLAG_DISTRIBUTED_COLUMNS) != 0) {
        if (desc.reserved0 >= desc.worker_cores ||
            desc.worker_cores > activeWorkerCores_ || desc.owner_core > coreId_ ||
            coreId_ - desc.owner_core >= desc.worker_cores ||
            coreId_ - desc.owner_core != desc.reserved0) {
            return SFUStatus::InvalidShape;
        }
    }
    const bool tensorRowEngine =
        (desc.flags & SFU_JOB_FLAG_TENSOR_ROW_ENGINE) != 0;
    if (tensorRowEngine &&
        ((desc.flags & SFU_JOB_FLAG_ROW_ENGINE_MODEL) == 0 ||
         desc.params_addr == 0 || desc.scratch_addr == 0 ||
         desc.owner_core != coreId_ || desc.worker_cores > activeWorkerCores_)) {
        return SFUStatus::InvalidShape;
    }
    if ((desc.flags & SFU_JOB_FLAG_ROW_ENGINE_MODEL) != 0 && !tensorRowEngine) {
        const uint64_t rowBytes = static_cast<uint64_t>(desc.cols) * sizeof(float);
        const uint64_t contextBytes = rowEngineScratchpadBytes_ / rowEngineContexts_;
        if ((desc.flags & SFU_JOB_FLAG_DISTRIBUTED_COLUMNS) != 0 ||
            desc.worker_cores != 1 || rowBytes > contextBytes) {
            return SFUStatus::InvalidShape;
        }
    }

    switch (desc.op_type) {
        case static_cast<uint32_t>(SFUJobOp::RMSNORM): {
            const uint64_t elements = static_cast<uint64_t>(desc.rows) * desc.cols;
            const uint64_t stagingBytes = (2 * elements + desc.cols) * sizeof(uint16_t);
            float epsilon = 0.0f;
            const uint32_t epsilonBits = static_cast<uint32_t>(desc.reserved1);
            std::memcpy(&epsilon, &epsilonBits, sizeof(epsilon));
            if (desc.dtype != SFU_JOB_DTYPE_FP16 || desc.flags != 0 ||
                desc.worker_cores != 1 || desc.owner_core != coreId_ ||
                desc.input1_addr == 0 || desc.scratch_addr == 0 ||
                desc.rows == 0 || desc.cols == 0 ||
                elements > 8192 || desc.elem_count != elements ||
                uint64_t(desc.cols) * 8 > rowScheduler_->rowCapacity() ||
                stagingBytes > rowScheduler_->stagingCapacity() ||
                desc.chunk_elems != desc.cols ||
                !std::isfinite(epsilon) || epsilon <= 0.0f ||
                stagingBytes > rowEngineScratchpadBytes_ ||
                globalMem_ == nullptr ||
                desc.scratch_addr < globalMem_->getBaseAddr() ||
                stagingBytes > globalMem_->getSize() ||
                desc.scratch_addr - globalMem_->getBaseAddr() >
                    globalMem_->getSize() - stagingBytes) {
                return SFUStatus::InvalidShape;
            }
            return SFUStatus::Success;
        }
        case static_cast<uint32_t>(SFUJobOp::SOFTMAX_ROW):
            if (desc.rows == 0 || desc.cols == 0) {
                return SFUStatus::InvalidShape;
            }
            return SFUStatus::Success;
        case static_cast<uint32_t>(SFUJobOp::ELEMENTWISE):
        case static_cast<uint32_t>(SFUJobOp::REDUCE):
            if (desc.elem_count == 0) {
                return SFUStatus::InvalidShape;
            }
            return SFUStatus::Success;
        default:
            return SFUStatus::InvalidDescriptor;
    }
}

bool SFU::executePrimitiveDesc(uint64_t descAddr, uint64_t tag, uint64_t* processedElems)
{
    PrimitiveOpState state = {};
    state.descAddr = descAddr;
    state.tag = tag;
    state.status = SFUStatus::Success;

    if (!readPrimitiveDescriptor(descAddr, &state.desc)) {
        return false;
    }
    state.status = validatePrimitiveDescriptor(state.desc);
    if (state.status != SFUStatus::Success) {
        return false;
    }
    if (!readPrimitiveInput(state.desc, &state.input0)) {
        return false;
    }
    if (!executePrimitive(&state)) {
        return false;
    }
    if (!writePrimitiveOutput(state.desc, state.output)) {
        return false;
    }
    if (processedElems != nullptr) {
        *processedElems = primitiveProcessedElems(state.desc);
    }
    return true;
}

bool SFU::readPrimitiveInput(const SFUPrimitiveDesc& desc, std::vector<float>* values)
{
    if (globalMem_ == nullptr || values == nullptr) {
        return false;
    }

    values->assign(desc.elem_count, 0.0f);
    const uint32_t stride = effectiveStride(desc.input0_stride_bytes);
    const uint32_t elemBytes = desc.dtype == GOLEM_DTYPE_FP16_VALUE ? 2 : sizeof(float);
    if (stride == elemBytes) {
        std::vector<uint8_t> raw;
        const size_t byteCount = static_cast<size_t>(desc.elem_count) * elemBytes;
        globalMem_->rd_from_globalmem(desc.input0_gm_addr, byteCount, raw);
        if (raw.size() != byteCount) {
            return false;
        }
        for (uint32_t i = 0; i < desc.elem_count; ++i) {
            if (elemBytes == 2) {
                uint16_t bits = 0;
                std::memcpy(&bits, raw.data() + i * 2, sizeof(bits));
                (*values)[i] = golem_fp16_to_float(bits);
            } else {
                std::memcpy(&(*values)[i], raw.data() + i * 4, sizeof(float));
            }
        }
        return true;
    }

    for (uint32_t i = 0; i < desc.elem_count; ++i) {
        std::vector<uint8_t> raw;
        globalMem_->rd_from_globalmem(desc.input0_gm_addr + static_cast<uint64_t>(i) * stride,
                                      elemBytes, raw);
        if (raw.size() != elemBytes) {
            return false;
        }
        float value = 0.0f;
        if (elemBytes == 2) {
            uint16_t bits = 0;
            std::memcpy(&bits, raw.data(), sizeof(bits));
            value = golem_fp16_to_float(bits);
        } else {
            std::memcpy(&value, raw.data(), sizeof(float));
        }
        (*values)[i] = value;
    }
    return true;
}

bool SFU::executePrimitive(PrimitiveOpState* state)
{
    if (state == nullptr) {
        return false;
    }

    for (float& value : state->input0) value = arithmetic_.round(value);
    if (state->desc.op == static_cast<uint32_t>(SFUPrimitiveOp::REDUCE_MAX)) {
        auto maxIt = std::max_element(state->input0.begin(), state->input0.end());
        if (maxIt == state->input0.end()) {
            return false;
        }
        state->output.assign(1, 0.0f);
        state->output[0] = *maxIt;
        return true;
    }
    if (state->desc.op == static_cast<uint32_t>(SFUPrimitiveOp::REDUCE_SUM)) {
        double sum = 0.0;
        for (float value : state->input0) {
            sum = arithmetic_.add(sum, static_cast<double>(value));
        }
        state->output.assign(1, 0.0f);
        state->output[0] = arithmetic_.fp16() ? arithmetic_.treeSum(state->input0) : static_cast<float>(sum);
        return true;
    }

    state->output.assign(state->input0.size(), 0.0f);
    for (size_t i = 0; i < state->input0.size(); ++i) {
        const float value = state->input0[i];
        switch (state->desc.op) {
            case static_cast<uint32_t>(SFUPrimitiveOp::EXP):
                state->output[i] = static_cast<float>(arithmetic_.exp(static_cast<double>(value)));
                break;
            case static_cast<uint32_t>(SFUPrimitiveOp::LOG):
                state->output[i] = static_cast<float>(arithmetic_.log(static_cast<double>(value)));
                break;
            case static_cast<uint32_t>(SFUPrimitiveOp::RECIPROCAL):
                state->output[i] = arithmetic_.reciprocal(value);
                break;
            case static_cast<uint32_t>(SFUPrimitiveOp::RSQRT):
                state->output[i] = arithmetic_.fp16() ? arithmetic_.rsqrt(value)
                    : 1.0f / static_cast<float>(std::sqrt(static_cast<double>(value)));
                break;
            case static_cast<uint32_t>(SFUPrimitiveOp::TANH):
                state->output[i] = static_cast<float>(arithmetic_.tanh(static_cast<double>(value)));
                break;
            case static_cast<uint32_t>(SFUPrimitiveOp::SIGMOID):
                state->output[i] = arithmetic_.reciprocal(arithmetic_.add(1.0f,
                    static_cast<float>(arithmetic_.exp(-static_cast<double>(value)))));
                break;
            default:
                return false;
        }
    }
    return true;
}

bool SFU::writePrimitiveOutput(const SFUPrimitiveDesc& desc, const std::vector<float>& values)
{
    const bool reductionOutput =
        (desc.op == static_cast<uint32_t>(SFUPrimitiveOp::REDUCE_MAX) ||
         desc.op == static_cast<uint32_t>(SFUPrimitiveOp::REDUCE_SUM)) &&
        values.size() == 1;
    if (globalMem_ == nullptr || (values.size() != desc.elem_count && !reductionOutput)) {
        return false;
    }

    const uint32_t stride = effectiveStride(desc.output_stride_bytes);
    const uint32_t elemBytes = desc.dtype == GOLEM_DTYPE_FP16_VALUE ? 2 : sizeof(float);
    if (stride == elemBytes) {
        std::vector<uint8_t> raw(values.size() * elemBytes);
        for (size_t i = 0; i < values.size(); ++i) {
            if (elemBytes == 2) {
                const uint16_t bits = golem_float_to_fp16(values[i]);
                std::memcpy(raw.data() + i * 2, &bits, sizeof(bits));
            } else {
                std::memcpy(raw.data() + i * 4, &values[i], sizeof(float));
            }
        }
        globalMem_->wr_to_globalmem(desc.output_gm_addr, raw.size(), raw);
        return true;
    }

    for (uint32_t i = 0; i < desc.elem_count; ++i) {
        std::vector<uint8_t> raw;
        if (elemBytes == 2) {
            const uint16_t bits = golem_float_to_fp16(values[i]);
            appendBytes(raw, bits);
        } else {
            appendBytes(raw, values[i]);
        }
        globalMem_->wr_to_globalmem(desc.output_gm_addr + static_cast<uint64_t>(i) * stride,
                                    raw.size(), raw);
    }
    return true;
}

uint64_t SFU::primitiveProcessedElems(const SFUPrimitiveDesc& desc) const
{
    if ((desc.flags & GOLEM_SFU_PRIMITIVE_FLAG_REPEAT_CHUNK) == 0) {
        return desc.elem_count;
    }
    return desc.input1_gm_addr > desc.elem_count ? desc.input1_gm_addr : desc.elem_count;
}

bool SFU::executeJob(JobOpState* state)
{
    if (state == nullptr) {
        return false;
    }

    switch (state->desc.op_type) {
        case static_cast<uint32_t>(SFUJobOp::SOFTMAX_ROW):
            if ((state->desc.flags & SFU_JOB_FLAG_DISTRIBUTED_COLUMNS) != 0) {
                if ((state->desc.flags & SFU_JOB_FLAG_DISTRIBUTED_ABORT) != 0) {
                    abortDistributedSoftmaxJob(state);
                    state->stage = SoftmaxJobStage::Complete;
                    state->status = SFUStatus::InvalidDescriptor;
                    return true;
                }
                return executeDistributedSoftmaxRowJob(state);
            }
            return executeSoftmaxRowJob(state);
        default:
            return false;
    }
}

bool SFU::executeSoftmaxRowJob(JobOpState* state)
{
    if (state == nullptr || globalMem_ == nullptr) {
        return false;
    }

    const SFUJobDesc& desc = state->desc;
    const uint32_t workerCores = state->desc.worker_cores;
    const uint32_t chunkElems = state->desc.chunk_elems;

    for (uint32_t rowBandBegin = 0; rowBandBegin < desc.rows;
         rowBandBegin += GOLEM_SFU_JOB_SOFTMAX_ROW_BAND_ROWS) {
        SoftmaxJobRowBandState band = {};
        band.rowBegin = rowBandBegin;
        band.rowEnd = std::min(desc.rows, rowBandBegin + GOLEM_SFU_JOB_SOFTMAX_ROW_BAND_ROWS);
        band.bandRows = band.rowEnd - band.rowBegin;
        const uint32_t bandRows = band.bandRows;
        band.localMax.assign(static_cast<size_t>(workerCores) * bandRows,
                             -std::numeric_limits<double>::infinity());
        band.localSum.assign(static_cast<size_t>(workerCores) * bandRows, 0.0);
        band.globalMax.assign(bandRows, -std::numeric_limits<double>::infinity());
        band.globalSum.assign(bandRows, 0.0);

        for (uint32_t worker = 0; worker < workerCores; ++worker) {
            const uint32_t begin = workerColumnBegin(desc.cols, worker, workerCores);
            const uint32_t end = workerColumnEnd(desc.cols, worker, workerCores);
            for (uint32_t col = begin; col < end; col += chunkElems) {
                const uint32_t chunkEnd = std::min(end, col + chunkElems);
                for (uint32_t rowIdx = band.rowBegin; rowIdx < band.rowEnd; ++rowIdx) {
                    std::vector<float> chunk;
                    if (!readSoftmaxJobChunk(globalMem_, desc, rowIdx, col, chunkEnd, &chunk)) {
                        return false;
                    }
                    statJobSoftmaxMaxChunks_->addData(1);
                    const uint32_t bandRow = rowIdx - band.rowBegin;
                    double& localMax = band.localMax[worker * bandRows + bandRow];
                    for (float value : chunk) {
                        localMax = std::max(localMax, arithmetic_.round(static_cast<double>(value)));
                    }
                }
            }
        }

        for (uint32_t bandRow = 0; bandRow < bandRows; ++bandRow) {
            for (uint32_t worker = 0; worker < workerCores; ++worker) {
                band.globalMax[bandRow] =
                    std::max(band.globalMax[bandRow],
                             band.localMax[worker * bandRows + bandRow]);
            }
        }

        for (uint32_t worker = 0; worker < workerCores; ++worker) {
            const uint32_t begin = workerColumnBegin(desc.cols, worker, workerCores);
            const uint32_t end = workerColumnEnd(desc.cols, worker, workerCores);
            for (uint32_t col = begin; col < end; col += chunkElems) {
                const uint32_t chunkEnd = std::min(end, col + chunkElems);
                for (uint32_t rowIdx = band.rowBegin; rowIdx < band.rowEnd; ++rowIdx) {
                    std::vector<float> chunk;
                    if (!readSoftmaxJobChunk(globalMem_, desc, rowIdx, col, chunkEnd, &chunk)) {
                        return false;
                    }
                    const uint32_t bandRow = rowIdx - band.rowBegin;
                    double& localSum = band.localSum[worker * bandRows + bandRow];
                    for (float& value : chunk) {
                        const double expValue =
                            arithmetic_.exp(arithmetic_.sub(static_cast<double>(value), band.globalMax[bandRow]));
                        value = static_cast<float>(expValue);
                        if (!arithmetic_.fp16()) localSum = arithmetic_.add(localSum, expValue);
                    }
                    if (arithmetic_.fp16()) localSum=arithmetic_.add(localSum,arithmetic_.treeSum(chunk));
                    if (!writeSoftmaxJobChunk(globalMem_, desc, rowIdx, col, chunk)) {
                        return false;
                    }
                    statJobSoftmaxSumChunks_->addData(1);
                }
            }
        }

        for (uint32_t bandRow = 0; bandRow < bandRows; ++bandRow) {
            for (uint32_t worker = 0; worker < workerCores; ++worker) {
                band.globalSum[bandRow] = arithmetic_.add(
                    band.globalSum[bandRow], band.localSum[worker * bandRows + bandRow]);
            }
            if (band.globalSum[bandRow] == 0.0) {
                return false;
            }
        }

        for (uint32_t worker = 0; worker < workerCores; ++worker) {
            const uint32_t begin = workerColumnBegin(desc.cols, worker, workerCores);
            const uint32_t end = workerColumnEnd(desc.cols, worker, workerCores);
            for (uint32_t col = begin; col < end; col += chunkElems) {
                const uint32_t chunkEnd = std::min(end, col + chunkElems);
                for (uint32_t rowIdx = band.rowBegin; rowIdx < band.rowEnd; ++rowIdx) {
                    std::vector<float> chunk;
                    if (!readSoftmaxJobOutputChunk(globalMem_, desc, rowIdx, col, chunkEnd, &chunk)) {
                        return false;
                    }
                    const uint32_t bandRow = rowIdx - band.rowBegin;
                    const float invSum = static_cast<float>(arithmetic_.reciprocal(band.globalSum[bandRow]));
                    for (float& value : chunk) {
                        value = arithmetic_.mul(value, invSum);
                    }
                    if (!writeSoftmaxJobChunk(globalMem_, desc, rowIdx, col, chunk)) {
                        return false;
                    }
                    statJobSoftmaxNormChunks_->addData(1);
                }
            }
        }

        for (uint32_t rowIdx = band.rowBegin; rowIdx < band.rowEnd; ++rowIdx) {
            statSoftmaxRows_->addData(1);
        }
    }

    state->processedElems = static_cast<uint64_t>(desc.rows) * desc.cols;
    return true;
}

uint64_t SFU::rowEngineModeledCycles(const SFUJobDesc& desc,
                                     uint64_t* maxCycles,
                                     uint64_t* expSumCycles,
                                     uint64_t* normalizeCycles,
                                     uint64_t* maxStartCycles,
                                     uint64_t* maxEndCycles,
                                     uint64_t* expSumStartCycles,
                                     uint64_t* expSumEndCycles,
                                     uint64_t* normalizeStartCycles,
                                     uint64_t* normalizeEndCycles) const
{
    const uint64_t rows = desc.rows;
    const uint64_t maxPerRow = ceilDiv(desc.cols, rowEngineVectorLanes_);
    const uint64_t expSumPerRow = ceilDiv(desc.cols, rowEngineExpLanes_);
    const uint64_t normalizePerRow = ceilDiv(desc.cols, rowEngineVectorLanes_);
    if (maxCycles != nullptr) {
        *maxCycles = rows * maxPerRow;
    }
    if (expSumCycles != nullptr) {
        *expSumCycles = rows * expSumPerRow;
    }
    if (normalizeCycles != nullptr) {
        *normalizeCycles = rows * normalizePerRow;
    }
    const uint64_t maxBeatLatency = scalePipeline_.latency +
        maxComparePipeline_.latency + maxReductionPipeline_.latency;
    const uint64_t expBeatLatency =
        expPipeline_.latency + sumReductionPipeline_.latency;
    const uint64_t onlineLatency = onlineMaxPipeline_.latency +
        onlineExpPipeline_.latency + onlineMulPipeline_.latency +
        onlineAddPipeline_.latency;
    const uint64_t maxStageLatency = maxPerRow * maxBeatLatency;
    const uint64_t expStageLatency = expSumPerRow * expBeatLatency;
    const uint64_t normalizeStageLatency = reciprocalPipeline_.latency +
        normalizePerRow * normalizePipeline_.latency;
    const uint64_t rowInterval = (rowEngineContexts_ > 1 && rows > 0)
        ? std::max({
            maxPerRow * scalePipeline_.initiationInterval,
            maxPerRow * maxComparePipeline_.initiationInterval,
            maxPerRow * maxReductionPipeline_.initiationInterval,
            expSumPerRow * expPipeline_.initiationInterval,
            expSumPerRow * sumReductionPipeline_.initiationInterval,
            normalizePerRow * normalizePipeline_.initiationInterval,
            onlineMaxPipeline_.initiationInterval,
            onlineExpPipeline_.initiationInterval,
            onlineMulPipeline_.initiationInterval,
            onlineAddPipeline_.initiationInterval,
            reciprocalPipeline_.initiationInterval})
        : (maxStageLatency + expStageLatency + onlineLatency +
           normalizeStageLatency);
    const uint64_t firstRow =
        maxStageLatency + expStageLatency + onlineLatency +
        normalizeStageLatency;
    if (maxStartCycles != nullptr) {
        *maxStartCycles = 0;
    }
    if (maxEndCycles != nullptr) {
        *maxEndCycles = rows == 0 ? 0 :
            (rows - 1) * rowInterval + maxStageLatency;
    }
    if (expSumStartCycles != nullptr) {
        *expSumStartCycles = maxStageLatency;
    }
    if (expSumEndCycles != nullptr) {
        *expSumEndCycles = rows == 0 ? 0 :
            (rows - 1) * rowInterval + maxStageLatency + expStageLatency;
    }
    if (normalizeStartCycles != nullptr) {
        *normalizeStartCycles = maxStageLatency + expStageLatency + onlineLatency;
    }
    if (normalizeEndCycles != nullptr) {
        *normalizeEndCycles = rows == 0 ? 0 : (rows - 1) * rowInterval + firstRow;
    }
    if (rowEngineContexts_ > 1 && rows > 0) {
        return firstRow + (rows - 1) * rowInterval;
    }
    return rows * firstRow;
}

bool SFU::finishTensorJobIfReady(JobOpState* state)
{
    if (state == nullptr || !state->tensorDmaComplete) {
        return false;
    }
    if (state->status == SFUStatus::Pending) {
        state->rowEngineReadyTick = getCurrentSimCycle();
        state->status = SFUStatus::Success;
        state->processedElems = static_cast<uint64_t>(state->desc.rows) * state->desc.cols;
        statRowEngineReadyTick_->addData(state->rowEngineReadyTick);
        statRowEngineCompletedJobs_->addData(1);
        statRowEngineCompletionObservedTick_->addData(getCurrentSimCycle());
    }
    return true;
}

uint64_t SFU::tensorWorkerHostAddress(const ControlTransportMessage& message,
                                      uint32_t row,
                                      bool output) const
{
    const uint64_t base = output ? message.outputAddr : message.inputAddr;
    const uint32_t band = row / message.rowsPerBand;
    const uint32_t rowInBand = row % message.rowsPerBand;
    const uint32_t nodeCount = __builtin_popcount(message.dataNodeMask);
    uint32_t selectedNode = 0;
    uint32_t ordinal = 0;
    for (uint32_t bit = 0; bit < 32; ++bit) {
        if ((message.dataNodeMask & (1u << bit)) == 0) {
            continue;
        }
        if (ordinal == band % nodeCount) {
            selectedNode = bit;
            break;
        }
        ++ordinal;
    }
    const uint64_t localBand = band / nodeCount;
    const uint64_t rowBytes = static_cast<uint64_t>(message.expectedCols) * sizeof(float);
    return base + static_cast<uint64_t>(selectedNode) * message.nodeStrideBytes +
        (localBand * message.rowsPerBand + rowInBand) * rowBytes;
}

void SFU::handleTensorRowDispatch(const ControlTransportMessage& message)
{
    if (message.workerCore != coreId_ || message.expectedRows == 0 ||
        message.expectedCols == 0 || message.rowsPerBand == 0 ||
        message.dataNodeMask == 0 || message.nodeStrideBytes == 0 ||
        globalMem_ == nullptr) {
        rejectTensorRowDispatch(message);
        return;
    }
    if (!tensorWorkerOps_.empty()) {
        rejectTensorRowDispatch(message);
        return;
    }
    const TensorWorkerKey key(0, message.tag, message.row);
    TensorWorkerState worker = {};
    worker.dispatch = message;
    worker.scratchAddr = globalMem_->getBaseAddr() + 0x2000;
    worker.nextRow = message.row;
    worker.rowsCompleted = 0;
    const uint64_t rowBytes = static_cast<uint64_t>(message.expectedCols) * sizeof(float);
    const uint32_t contextCount = std::min(message.expectedRows, rowEngineContexts_);
    if (rowBytes * contextCount > rowEngineScratchpadBytes_ ||
        worker.scratchAddr + rowBytes * contextCount >
            globalMem_->getBaseAddr() + globalMem_->getSize()) {
        rejectTensorRowDispatch(message);
        return;
    }
    worker.contexts.resize(contextCount);
    for (uint32_t contextIndex = 0; contextIndex < contextCount; ++contextIndex) {
        TensorWorkerState::Context& context = worker.contexts[contextIndex];
        context.scratchAddr = worker.scratchAddr + contextIndex * rowBytes;
    }
    if (!tensorWorkerOps_.emplace(key, std::move(worker)).second) {
        rejectTensorRowDispatch(message);
        return;
    }
    statTensorWorkerDispatchTick_->addData(getCurrentSimCycle());
    for (uint32_t contextIndex = 0; contextIndex < contextCount; ++contextIndex) {
        issueTensorInputDma(key, contextIndex);
    }
}

bool SFU::configureAttentionTileStorage(uint64_t base,uint64_t bytes)
{
    if(!globalMem_ || bytes<AttentionTileResidency::kBytes ||
       base<globalMem_->getBaseAddr() || base-globalMem_->getBaseAddr()>globalMem_->getSize() ||
       bytes>globalMem_->getSize()-(base-globalMem_->getBaseAddr()))return false;
    if(attentionTileStorageConfigured_)return base==attentionTileStorageBase_;
    if(!attentionScoreTiles_.configure(base) || !attentionPTiles_.configure(base))return false;
    attentionTileStorageConfigured_=true;attentionTileStorageBase_=base;
    output_.output("[ATTENTION_TILE_STORAGE] core=%u backend=ltcm base=%llu bytes=%llu score_p_alias=1 extra_capacity=0 independent_ports=0\n",
        coreId_,(unsigned long long)base,(unsigned long long)AttentionTileResidency::kBytes);
    return true;
}

bool SFU::reserveAttentionScoreSlot(uint32_t slot,const AttentionClusterTag& tag,size_t elements)
{
    return attentionClusterEnable_ && !attentionPTiles_.occupied(slot) &&
        attentionScoreTiles_.reserve(slot,tag,elements);
}

bool SFU::writeAttentionScoreBeatAsync(uint32_t slot,const AttentionClusterTag& tag,size_t offset,
    const std::vector<float>& values,uint64_t transferTag,AttentionScoreWriteCallback callback)
{
    if(!attentionClusterEnable_ || !callback || values.empty() ||
       !attentionScoreTiles_.reserveWrite(slot,tag,offset,values.size()))return false;
    std::vector<uint8_t> raw(values.size()*sizeof(float));
    std::memcpy(raw.data(),values.data(),raw.size());
    const size_t count=values.size();
    const bool accepted=globalMem_->localWriteAsync(attentionScoreTiles_.address(slot,offset),raw,
        LocalMemoryClient::SFU,transferTag,
        [this,slot,tag,offset,count,callback](bool ok,uint64_t returnedTag) {
            const bool visible=attentionScoreTiles_.finishWrite(slot,tag,offset,count,ok);
            if(visible){statAttentionClusterScoreLtcmProducerWrites_->addData(1);
                statAttentionClusterScoreLtcmProducerBytes_->addData(count*sizeof(float));}
            // Cancellation suppresses stale callbacks; accepted writes keep the
            // address leased until this ACK, even after cancellation.
            if(attentionScoreTiles_.reserved(slot,tag))callback(ok && visible,returnedTag);
        });
    if(!accepted){attentionScoreTiles_.finishWrite(slot,tag,offset,count,false);
        statAttentionClusterScoreLtcmBackpressureStalls_->addData(1);}
    return accepted;
}

bool SFU::releaseAttentionScoreSlot(uint32_t slot,const AttentionClusterTag& tag)
{return attentionScoreTiles_.release(slot,tag);}

AttentionClusterAdmission SFU::attentionPSlotAdmission(uint32_t slot,const AttentionClusterTag& tag,size_t elements) const
{
    if(!attentionClusterEnable_ || slot>=AttentionTileResidency::kSlots || !tag.generation ||
       !elements || elements>AttentionTileResidency::kElementsPerSlot ||
       !attentionScoreTiles_.reserved(slot,tag))return AttentionClusterAdmission::Invalid;
    if(!attentionPTiles_.occupied(slot))return AttentionClusterAdmission::Ready;
    return attentionPTiles_.reserved(slot,tag)?AttentionClusterAdmission::Invalid:AttentionClusterAdmission::Retry;
}

bool SFU::reserveAttentionPSlot(uint32_t slot,const AttentionClusterTag& tag,size_t elements)
{
    if(attentionPSlotAdmission(slot,tag,elements)!=AttentionClusterAdmission::Ready ||
       !attentionPTiles_.reserve(slot,tag,elements))return false;
    statAttentionClusterPLtcmReservations_->addData(1);return true;
}

bool SFU::readAttentionPRowAsync(uint32_t slot,const AttentionClusterTag& tag,size_t offset,
    size_t count,uint64_t transferTag,AttentionPReadCallback callback)
{
    if(!attentionClusterEnable_ || !callback || !attentionPTiles_.reserveRead(slot,tag,offset,count))return false;
    const bool accepted=globalMem_->localReadAsync(attentionPTiles_.address(slot,offset),count*sizeof(float),
        LocalMemoryClient::SFU,transferTag,
        [this,slot,tag,count,callback](bool ok,uint64_t returnedTag,const std::vector<uint8_t>& raw) {
            const bool visible=attentionPTiles_.finishRead(slot,tag);
            if(!visible)return;
            std::vector<float> values;
            ok=ok && raw.size()==count*sizeof(float);
            if(ok){values.resize(count);std::memcpy(values.data(),raw.data(),raw.size());
                statAttentionClusterPLtcmReads_->addData(1);statAttentionClusterPLtcmReadBytes_->addData(raw.size());}
            callback(ok,returnedTag,values);
        });
    if(!accepted){attentionPTiles_.finishRead(slot,tag);statAttentionClusterPLtcmBackpressureStalls_->addData(1);}
    return accepted;
}

bool SFU::releaseAttentionPSlot(uint32_t slot,const AttentionClusterTag& tag)
{
    if(!attentionPTiles_.release(slot,tag))return false;
    statAttentionClusterPLtcmReleases_->addData(1);return true;
}

void SFU::cancelAttentionClusterGeneration(uint64_t generation)
{
    attentionScoreTiles_.cancelGeneration(generation);
    attentionPTiles_.cancelGeneration(generation);
    for (auto it = tensorWorkerOps_.begin(); it != tensorWorkerOps_.end();) {
        if (it->second.generation == generation) {
            const uint64_t jobId = it->second.attentionJobId;
            const uint32_t headIndex = it->second.attentionOnlineHeadIndex;
            const uint32_t rowBegin = it->second.dispatch.row;
            const uint32_t rowEnd = rowBegin + it->second.dispatch.expectedRows;
            for (auto online = attentionOnlineContexts_.begin();
                 online != attentionOnlineContexts_.end();) {
                if (online->second.jobId == jobId &&
                    std::get<1>(online->first) == headIndex &&
                    online->second.globalRow >= rowBegin &&
                    online->second.globalRow < rowEnd) {
                    online = attentionOnlineContexts_.erase(online);
                } else {
                    ++online;
                }
            }
            if (attentionClusterEnable_ && it->second.localTileMode) {
                if (!attentionClusterSfuActivity_.leave(getCurrentSimCycle())) {
                    output_.fatal(
                        CALL_INFO, -1,
                        "Attention cluster SFU cancellation activity violation\n");
                }
            }
            it = tensorWorkerOps_.erase(it);
        } else {
            ++it;
        }
    }
}

void SFU::bindWorkerAlu(WorkerAlu* alu)
{
    if(!alu || workerAlu_ || !arithmetic_.fp16() || arithmetic_.backend()!=SFUNonlinearBackend::Lut || executionReplicas_!=1)
        output_.fatal(CALL_INFO,-1,"Worker ALU requires FP16 LUT and one fixed SFU bundle\n");
    workerAlu_=alu;
    rowScheduler_->bindWorkerAlu(alu);
    siluDirectPipeline_.configure(3,1,16);
    siluDirectPipeline_.configureReplicas(specialReplicas_);
    siluDirectPipeline_.rom=std::make_shared<TensorHardwarePipeline::RomPorts>(specialReplicas_);
    siluDirectPipeline_.defaultRomReads=rowEngineExpLanes_;
    vectorScheduler_->bindWorkerAlu(alu,&siluDirectPipeline_);
    output_.output("[WORKER_ALU_BIND] core=%u owner=worker reduction_uses_alu=1 sfufixed=1 silu_direct_rom_lanes=%u silu_latency=3 silu_ii=1\n",coreId_,rowEngineExpLanes_);
    output_.output("[WORKER_SPECIAL_POOL] core=%u count=%u exp_lanes_per_bank=%u reciprocal_lanes_per_bank=%u divide_lanes_per_bank=%u root_lanes_per_bank=1 silu_lanes_per_bank=%u buffers_scaled=0 row_ports_scaled=0 links_scaled=0 alu_scaled=0\n",
        coreId_,specialReplicas_,rowEngineExpLanes_,reciprocalLanes_,vectorOpLanes_,rowEngineExpLanes_);
}

bool SFU::issueVectorOp(const SFUVectorRequest& request,
                       SFUVectorResult* result)
{
    if (result == nullptr) return false;
    // An output slot cannot be reused while an accepted job owns its pointer.
    for (const auto& entry : vectorResults_) if (entry.second == result) return false;
    for (const auto& entry : rowResults_) if (entry.second == result) return false;
    uint64_t job = 0;
    const bool row = request.op == SFUVectorOp::Rope || request.op == SFUVectorOp::RmsNorm;
    const bool accepted = row ? rowScheduler_->submit(request, rowEngineCurrentCycle(), &job)
                              : vectorScheduler_->submit(request, rowEngineCurrentCycle(), &job);
    if (!accepted) return false;
    *result = SFUVectorResult{};
    result->readyTick = std::numeric_limits<uint64_t>::max();
    (row ? rowResults_ : vectorResults_).emplace(job, result);
    statVectorOps_->addData(1); statVectorElems_->addData(request.input->size());
    if (!vectorPumpScheduled_) {
        vectorPumpScheduled_ = true;
        rowEngineSelfLink_->send(1, new TensorRowEngineEvent(
            0, 0, 0, TensorRowEngineStage::Max, TensorRowEngineEventKind::VectorPump, 0));
    }
    return true;
}

void SFU::advanceVectorPipeline()
{
    vectorPumpScheduled_ = false;
    const uint64_t now = rowEngineCurrentCycle();
    const auto advanceRows = [this, now] {
        rowScheduler_->step(now, [this](const SFURowPipeline::Issue& issue) {
            if (!resourceTraceEnabled()) return;
            const uint64_t start = ceilMulDiv(issue.issueCycle, rowEngineTimebaseTicksPerSecond_, rowEngineAcceleratorClockHz_);
            const uint64_t done = ceilMulDiv(issue.completionCycle, rowEngineTimebaseTicksPerSecond_, rowEngineAcceleratorClockHz_);
            const char* resource = issue.port == SFURowPipeline::Port::Read ? "row_buffer_read" :
                issue.port == SFURowPipeline::Port::Write ? "row_buffer_write" : SFURowPipeline::name(issue.phase);
            traceResourceInterval("sfu_row", resource, coreId_, ++traceResourceSequence_,
                issue.job, issue.context, start, start, done, done, issue.bytes, 0, issue.first);
        });
    };
    const auto advanceVectors=[this,now] { vectorScheduler_->step(now, [this](const SFUVectorPipeline::Issue& issue) {
        if (!resourceTraceEnabled()) return;
        const char* resources[] = {"vector_negate", "exp", "vector_tail_multiply", "vector_add_one",
                                   "reciprocal", "vector_multiply", "vector_direct", "vector_gate_multiply"};
        const uint64_t start = ceilMulDiv(issue.issueCycle,
            rowEngineTimebaseTicksPerSecond_, rowEngineAcceleratorClockHz_);
        const uint64_t done = ceilMulDiv(issue.completionCycle,
            rowEngineTimebaseTicksPerSecond_, rowEngineAcceleratorClockHz_);
        traceResourceInterval("sfu_vector", workerAlu_ && issue.stage==SFUVectorPipeline::Exp ? "silu_direct_rom" : resources[issue.stage], coreId_,
            ++traceResourceSequence_, issue.job, 0, start, start, done, done,
            issue.elements * sizeof(float), 0, issue.first);
    });
    };
    // At most N arbitration rounds; finite per-bank II and queues enforce N
    // physical issues/cycle. Repeated rounds never advance simulated time.
    const uint32_t rounds=workerAlu_?4:executionReplicas_;
    for (uint32_t bank = 0; bank < rounds; ++bank) {
        if(workerAlu_) {
            if((now&1)==0){advanceRows();advanceVectors();}else{advanceVectors();advanceRows();}
        } else sharedVectorArbiter_.step(now,vectorOpPipeline_,advanceRows,advanceVectors);
    }
    for (auto& completion : rowScheduler_->takeCompleted()) {
        auto* result = rowResults_.at(completion.job);
        result->values = std::move(completion.values);
        result->modeledCycles = completion.completionCycle - completion.submittedCycle;
        result->readyTick = getCurrentSimCycle(); result->completed = true;
        if (resourceTraceEnabled()) {
            std::printf("[SFU_VECTOR_OP] core=%u op=%u job=%llu elements=%zu cycles=%llu submit_tick=%llu done_tick=%llu\n",
                coreId_, unsigned(completion.op), (unsigned long long)completion.job, result->values.size(),
                (unsigned long long)result->modeledCycles,
                (unsigned long long)ceilMulDiv(completion.submittedCycle, rowEngineTimebaseTicksPerSecond_, rowEngineAcceleratorClockHz_),
                (unsigned long long)result->readyTick);
            traceResourceInterval("sfu_model", completion.op == SFUVectorOp::Rope ? "rope_vector" : "norm_vector",
                coreId_, ++traceResourceSequence_, completion.job, 0,
                ceilMulDiv(completion.submittedCycle, rowEngineTimebaseTicksPerSecond_, rowEngineAcceleratorClockHz_),
                ceilMulDiv(completion.submittedCycle, rowEngineTimebaseTicksPerSecond_, rowEngineAcceleratorClockHz_),
                result->readyTick, result->readyTick, result->values.size() * 2, 0);
        }
        rowResults_.erase(completion.job);
    }
    for (auto& completion : vectorScheduler_->takeCompleted()) {
        auto* result = vectorResults_.at(completion.job);
        result->values = std::move(completion.values);
        result->modeledCycles = completion.completionCycle - completion.submittedCycle;
        result->readyTick = getCurrentSimCycle();
        result->completed = true;
        if (resourceTraceEnabled()) std::printf(
            "[SFU_VECTOR_OP] core=%u op=%u job=%llu elements=%zu cycles=%llu "
            "submit_tick=%llu done_tick=%llu\n", coreId_, unsigned(completion.op),
            (unsigned long long)completion.job, result->values.size(),
            (unsigned long long)result->modeledCycles,
            (unsigned long long)ceilMulDiv(completion.submittedCycle,
                rowEngineTimebaseTicksPerSecond_, rowEngineAcceleratorClockHz_),
            (unsigned long long)result->readyTick);
        if (resourceTraceEnabled()) traceResourceInterval("sfu_model",
            completion.op == SFUVectorOp::Silu ? "silu_vector" :
            completion.op == SFUVectorOp::Add ? "add_vector" :
            completion.op == SFUVectorOp::SiluMultiply ? "silu_multiply_vector" : "multiply_vector",
            coreId_, ++traceResourceSequence_, completion.job, 0,
            ceilMulDiv(completion.submittedCycle, rowEngineTimebaseTicksPerSecond_,
                rowEngineAcceleratorClockHz_),
            ceilMulDiv(completion.submittedCycle, rowEngineTimebaseTicksPerSecond_,
                rowEngineAcceleratorClockHz_),
            result->readyTick, result->readyTick, result->values.size() * sizeof(float), 0);
        vectorResults_.erase(completion.job);
    }
    if (vectorScheduler_->active() || rowScheduler_->active()) {
        vectorPumpScheduled_ = true;
        rowEngineSelfLink_->send(1, new TensorRowEngineEvent(
            0, 0, 0, TensorRowEngineStage::Max,
            TensorRowEngineEventKind::VectorPump, 0));
    }
}

AttentionClusterAdmission SFU::attentionTileAdmission(
    const AttentionTileRequest& request) const
{
    if (globalMem_ == nullptr || request.jobId == 0 || request.rows == 0 ||
        request.rows > 64 ||
        request.cols == 0 || request.headDim == 0 || request.numKvTiles == 0 ||
        request.kvTileIndex >= request.numKvTiles ||
        (!request.directScoreMode &&
         request.localScoreAddr < globalMem_->getBaseAddr()) ||
        (request.directScoreMode &&
         (request.generation == 0 || request.scoreSlot >= AttentionTileResidency::kSlots ||
          request.scoreTag.generation != request.generation)) ||
        (request.directPMode &&
         (!request.directScoreMode || request.pSlot >= AttentionTileResidency::kSlots ||
          request.pSlot != request.scoreSlot || !(request.pTag == request.scoreTag) ||
          request.pTag.generation != request.generation))) {
        return AttentionClusterAdmission::Invalid;
    }
    const uint64_t rowBytes = static_cast<uint64_t>(request.cols) * sizeof(float);
    const uint64_t tileBytes = rowBytes * request.rows;
    if (!request.directScoreMode &&
        (request.localScoreAddr + tileBytes < request.localScoreAddr ||
         request.localScoreAddr + tileBytes >
            globalMem_->getBaseAddr() + globalMem_->getSize() ||
         tileBytes > rowEngineScratchpadBytes_)) {
        return AttentionClusterAdmission::Invalid;
    }
    if(request.localPackedPAddr && (request.directScoreMode || request.directPMode ||
       request.localPackedPAddr<globalMem_->getBaseAddr() ||
       request.localPackedPAddr+tileBytes/2<request.localPackedPAddr ||
       request.localPackedPAddr+tileBytes/2>globalMem_->getBaseAddr()+globalMem_->getSize()))
        return AttentionClusterAdmission::Invalid;
    if (request.directScoreMode) {
        if (!attentionScoreTiles_.reserved(request.scoreSlot, request.scoreTag)) {
            return AttentionClusterAdmission::Invalid;
        }
        if (!attentionScoreTiles_.ready(request.scoreSlot, request.scoreTag)) {
            return AttentionClusterAdmission::Retry;
        }
    }
    if (request.directPMode &&
        !attentionPTiles_.reserved(request.pSlot, request.pTag)) {
        return AttentionClusterAdmission::Invalid;
    }

    const TensorWorkerKey key(
        request.generation, request.tag, request.globalRowBegin);
    if (tensorWorkerOps_.find(key) != tensorWorkerOps_.end()) {
        return AttentionClusterAdmission::Invalid;
    }
    const uint32_t contextCount = std::min(request.rows, rowEngineContexts_);
    // Validate the complete ownership set before mutating any online row. This
    // keeps a rejected concurrent request from partially advancing Softmax
    // state owned by another generation/query context.
    for (uint32_t index = 0; index < contextCount; ++index) {
        const uint32_t globalRow = request.globalRowBegin + index;
        const auto onlineIt = attentionOnlineContexts_.find(
            AttentionOnlineRowKey(request.jobId, request.onlineHeadIndex, globalRow));
        if (request.kvTileIndex != 0 &&
            (onlineIt == attentionOnlineContexts_.end() ||
             !onlineIt->second.valid)) {
            return AttentionClusterAdmission::Invalid;
        }
    }
    size_t activeContexts = 0;
    for (const auto& entry : tensorWorkerOps_) {
        activeContexts += entry.second.contexts.size();
    }
    return activeContexts + contextCount > rowEngineContexts_
        ? AttentionClusterAdmission::Retry
        : AttentionClusterAdmission::Ready;
}

bool SFU::issueAttentionTile(const AttentionTileRequest& request,
                             std::function<void(bool, const AttentionTileResult&)> callback)
{
    if (!callback) return false;
    const AttentionClusterAdmission admission = attentionTileAdmission(request);
    if (admission != AttentionClusterAdmission::Ready) {
        if (admission == AttentionClusterAdmission::Retry &&
            attentionClusterEnable_) {
            statAttentionClusterSfuBackpressureStalls_->addData(1);
        }
        return false;
    }

    const TensorWorkerKey key(
        request.generation, request.tag, request.globalRowBegin);
    TensorWorkerState worker = {};
    worker.dispatch.kind = ControlTransportMessageKind::AttentionDispatch;
    worker.dispatch.tag = request.tag;
    worker.dispatch.ownerCore = coreId_;
    worker.dispatch.workerCore = coreId_;
    worker.dispatch.row = request.globalRowBegin;
    worker.dispatch.expectedRows = request.rows;
    worker.dispatch.expectedCols = request.cols;
    worker.dispatch.rowsPerBand = request.rows;
    worker.dispatch.headDim = request.headDim;
    const double scale = arithmetic_.rsqrt(static_cast<double>(request.headDim));
    worker.dispatch.value = request.causal ? -scale : scale;
    worker.scratchAddr = request.localScoreAddr;
    worker.localPackedPAddr = request.localPackedPAddr;
    worker.nextRow = request.globalRowBegin;
    worker.rowsCompleted = 0;
    worker.localTileMode = true;
    worker.attentionJobId = request.jobId;
    worker.attentionOnlineHeadIndex = request.onlineHeadIndex;
    worker.attentionKvTileIndex = request.kvTileIndex;
    worker.attentionNumKvTiles = request.numKvTiles;
    worker.attentionKeyBegin = request.keyBegin;
    worker.attentionFirstTileForJob = request.firstTileForJob;
    worker.directScoreMode = request.directScoreMode;
    worker.generation = request.generation;
    worker.scoreSlot = request.scoreSlot;
    worker.scoreTag = request.scoreTag;
    worker.directPMode = request.directPMode;
    worker.pSlot = request.pSlot;
    worker.pTag = request.pTag;
    worker.tileStreamActive = tileStreamEnable_ && !request.directScoreMode &&
        !request.directPMode;
    if (worker.tileStreamActive) {
        const size_t tileElements = static_cast<size_t>(request.rows) * request.cols;
        worker.tileScoreValues.resize(tileElements);
        worker.tilePValues.assign(tileElements, 0.0f);
    }
    const char* bandEnv=std::getenv("GOLEM_ATTENTION_BAND_STREAM");
    worker.bandStream=worker.tileStreamActive && request.rows<=rowEngineContexts_ && globalMem_->localMaxRequestBytes()%(request.cols*sizeof(float))==0 && bandEnv && std::strcmp(bandEnv,"0")!=0;
    const char* outputEnv=std::getenv("GOLEM_ATTENTION_OUTPUT_BAND_ROWS");
    const size_t outputBand=outputEnv?std::stoul(outputEnv):0;
    worker.overlapOutput=outputBand && request.rows<=rowEngineContexts_ && worker.tileStreamActive && worker.localPackedPAddr &&
        outputBand*request.cols*2<=globalMem_->localMaxRequestBytes();
    if(worker.overlapOutput) {
        worker.outputDrain.configure(request.rows,outputBand);
        worker.attentionResult.observedPackedP.resize(size_t(request.rows)*request.cols*2);
    }
    worker.attentionResult.rows = request.rows;
    worker.localTileCallback = std::move(callback);
    const uint32_t contextCount = std::min(request.rows, rowEngineContexts_);
    for (uint32_t index = 0; index < contextCount; ++index) {
        const uint32_t globalRow = request.globalRowBegin + index;
        AttentionOnlineRowContext& online = attentionOnlineContexts_[
            AttentionOnlineRowKey(request.jobId, request.onlineHeadIndex, globalRow)];
        if (request.kvTileIndex == 0) {
            online.valid = true;
            online.jobId = request.jobId;
            online.globalRow = globalRow;
            online.m = -std::numeric_limits<double>::infinity();
            online.l = 0.0;
        }
    }
    worker.contexts.resize(contextCount);
    if (!tensorWorkerOps_.emplace(key, std::move(worker)).second) {
        return false;
    }

    if (attentionClusterEnable_ &&
        !attentionClusterSfuActivity_.enter(getCurrentSimCycle())) {
        output_.fatal(CALL_INFO, -1,
                      "Attention cluster SFU activity order violation\n");
    }

    statAttentionJobs_->addData(1);
    rowEngineSelfLink_->send(
        1,
        new TensorRowEngineEvent(request.tag, request.globalRowBegin, 0,
                                 TensorRowEngineStage::Max,
                                 TensorRowEngineEventKind::AttentionStart, 0,
                                 request.generation));
    return true;
}

void SFU::rejectTensorRowDispatch(const ControlTransportMessage& message)
{
    statRetryEvents_->addData(1);
    if (globalMem_ == nullptr) {
        return;
    }
    ControlTransportMessage completion = message;
    completion.kind = ControlTransportMessageKind::TensorRowComplete;
    completion.sendCycle = getCurrentSimCycle();
    completion.value = 0.0;
    if (!globalMem_->sendControlMessage(completion.ownerCore, completion)) {
        statRetryEvents_->addData(1);
    }
}

uint64_t SFU::rowEngineCurrentCycle() const
{
    return ceilMulDiv(
        getCurrentSimCycle(), rowEngineAcceleratorClockHz_, rowEngineTimebaseTicksPerSecond_);
}

void SFU::scheduleAttentionTileStreamEvent(
    const TensorWorkerKey& key, TensorRowEngineEventKind kind,
    uint64_t localTag, uint64_t readyCycle)
{
    auto workerIt = tensorWorkerOps_.find(key);
    if (workerIt == tensorWorkerOps_.end() || rowEngineSelfLink_ == nullptr) {
        return;
    }
    const uint64_t now = rowEngineCurrentCycle();
    rowEngineSelfLink_->send(
        std::max<uint64_t>(1, readyCycle > now ? readyCycle - now : 1),
        new TensorRowEngineEvent(
            std::get<1>(key), std::get<2>(key), 0,
            TensorRowEngineStage::Max, kind, localTag,
            workerIt->second.generation));
}

void SFU::issueAttentionTileStreamRead(const TensorWorkerKey& key)
{
    auto workerIt = tensorWorkerOps_.find(key);
    if (workerIt == tensorWorkerOps_.end() || globalMem_ == nullptr ||
        !workerIt->second.tileStreamActive) {
        return;
    }
    TensorWorkerState& worker = workerIt->second;
    const size_t tileBytes = worker.tileScoreValues.size() * sizeof(float);
    if (tileBytes == 0) {
        finishTensorWorker(key, false);
        return;
    }
    worker.pendingTileStreamTag = nextTensorLocalTag_++;
    const uint64_t localTag = worker.pendingTileStreamTag;
    const size_t offset = worker.tileStreamOffsetBytes;
    const size_t chunkBytes = std::min(tileBytes - offset, globalMem_->localMaxRequestBytes());
    if (offset == 0) worker.tileStreamReadyCycle = rowEngineCurrentCycle() +
        tileStreamBaseLatencyCycles_ + ceilDiv(tileBytes, tileStreamBytesPerCycle_);
    const bool accepted = globalMem_->localReadAsync(
        worker.scratchAddr + offset, chunkBytes, LocalMemoryClient::SFU, localTag,
        [this, key, tileBytes, offset, chunkBytes](bool ok, uint64_t tag,
                              const std::vector<uint8_t>& raw) {
            auto it = tensorWorkerOps_.find(key);
            if (it == tensorWorkerOps_.end()) return;
            TensorWorkerState& callbackWorker = it->second;
            if (!ok || tag != callbackWorker.pendingTileStreamTag ||
                raw.size() != chunkBytes || callbackWorker.tileStreamOffsetBytes != offset ||
                callbackWorker.tileScoreValues.size() * sizeof(float) != tileBytes) {
                finishTensorWorker(key, false);
                return;
            }
            std::memcpy(reinterpret_cast<uint8_t*>(callbackWorker.tileScoreValues.data()) + offset,
                        raw.data(), chunkBytes);
            callbackWorker.tileStreamOffsetBytes += chunkBytes;
            if(callbackWorker.bandStream) {
                // Existing tile payload buffer, no additional FIFO. Publish only
                // whole rows whose real LTCM reads have ACKed.
                const size_t rowBytes=callbackWorker.dispatch.expectedCols*sizeof(float);
                const uint32_t first=offset/rowBytes;
                const uint32_t end=callbackWorker.tileStreamOffsetBytes/rowBytes;
                for(uint32_t row=first;row<end && row<callbackWorker.contexts.size();++row)
                    issueTensorInputDma(key,row);
            }
            if (callbackWorker.tileStreamOffsetBytes < tileBytes) {
                issueAttentionTileStreamRead(key);
                return;
            }
            callbackWorker.tileStreamOffsetBytes = 0;
            scheduleAttentionTileStreamEvent(
                key, TensorRowEngineEventKind::TileStreamReadDone, tag,
                callbackWorker.tileStreamReadyCycle);
        });
    if (accepted) {
        ++tensorTileStreamReadRequests_;
        return;
    }
    ++tensorLocalRetryEvents_;
    scheduleAttentionTileStreamEvent(
        key, TensorRowEngineEventKind::TileStreamReadRetry, localTag,
        rowEngineCurrentCycle() + 1);
}

void SFU::scheduleAttentionRowDispatch(const TensorWorkerKey& key)
{
    auto workerIt = tensorWorkerOps_.find(key);
    if (workerIt == tensorWorkerOps_.end() || rowEngineSelfLink_ == nullptr ||
        !workerIt->second.tileStreamActive ||
        workerIt->second.contexts.empty()) {
        finishTensorWorker(key, false);
        return;
    }
    const uint32_t contextCount = workerIt->second.contexts.size();
    const uint64_t pendingTag = workerIt->second.pendingTileStreamTag;
    const uint64_t generation = workerIt->second.generation;
    issueTensorInputDma(key, 0);
    ++tensorRowDispatches_;
    if (tensorWorkerOps_.find(key) == tensorWorkerOps_.end()) return;
    for (uint32_t index = 1; index < contextCount; ++index) {
        rowEngineSelfLink_->send(
            static_cast<uint64_t>(index) * rowDispatchIntervalCycles_,
            new TensorRowEngineEvent(
                std::get<1>(key), std::get<2>(key), index,
                TensorRowEngineStage::Max,
                TensorRowEngineEventKind::RowDispatch,
                pendingTag, generation));
    }
}

void SFU::issueAttentionTileStreamWrite(const TensorWorkerKey& key)
{
    auto workerIt = tensorWorkerOps_.find(key);
    if (workerIt == tensorWorkerOps_.end() || globalMem_ == nullptr ||
        !workerIt->second.tileStreamActive) {
        return;
    }
    TensorWorkerState& worker = workerIt->second;
    const size_t tileBytes = worker.tilePValues.size() * (worker.localPackedPAddr ? 2 : sizeof(float));
    if (tileBytes == 0) {
        finishTensorWorker(key, false);
        return;
    }
    const size_t offset = worker.tileStreamOffsetBytes;
    const size_t chunkBytes = std::min(tileBytes - offset, globalMem_->localMaxRequestBytes());
    std::vector<uint8_t> raw(chunkBytes);
    if (worker.localPackedPAddr) {
        for(size_t j=0;j<chunkBytes/2;++j) {
            const uint16_t bits=golem_float_to_fp16(worker.tilePValues[offset/2+j]);
            std::memcpy(raw.data()+j*2,&bits,2);
        }
    } else std::memcpy(raw.data(), reinterpret_cast<const uint8_t*>(worker.tilePValues.data()) + offset, chunkBytes);
    worker.pendingTileStreamTag = nextTensorLocalTag_++;
    const uint64_t localTag = worker.pendingTileStreamTag;
    if (offset == 0) worker.tileStreamReadyCycle = rowEngineCurrentCycle() +
        tileStreamBaseLatencyCycles_ + ceilDiv(tileBytes, tileStreamBytesPerCycle_);
    const bool accepted = globalMem_->localWriteAsync(
        (worker.localPackedPAddr ? worker.localPackedPAddr : worker.scratchAddr) + offset, raw, LocalMemoryClient::SFU, localTag,
        [this, key, tileBytes, offset, chunkBytes, raw](bool ok, uint64_t tag) {
            auto it = tensorWorkerOps_.find(key);
            if (it == tensorWorkerOps_.end()) return;
            TensorWorkerState& callbackWorker = it->second;
            if (!ok || tag != callbackWorker.pendingTileStreamTag ||
                callbackWorker.tileStreamOffsetBytes != offset) {
                finishTensorWorker(key, false);
                return;
            }
            if(callbackWorker.localPackedPAddr) {
                // Observation is published only after the physical write ACK.
                auto& observed=callbackWorker.attentionResult.observedPackedP;
                if(offset==0)observed.resize(tileBytes);
                std::copy(raw.begin(),raw.end(),observed.begin()+offset);
            }
            callbackWorker.tileStreamOffsetBytes += chunkBytes;
            if (callbackWorker.tileStreamOffsetBytes < tileBytes) {
                issueAttentionTileStreamWrite(key);
                return;
            }
            callbackWorker.tileStreamOffsetBytes = 0;
            scheduleAttentionTileStreamEvent(
                key, TensorRowEngineEventKind::TileStreamWriteDone, tag,
                callbackWorker.tileStreamReadyCycle);
        });
    if (accepted) {
        ++tensorTileStreamWriteRequests_;
        return;
    }
    ++tensorLocalRetryEvents_;
    scheduleAttentionTileStreamEvent(
        key, TensorRowEngineEventKind::TileStreamWriteRetry, localTag,
        rowEngineCurrentCycle() + 1);
}

void SFU::pumpAttentionPackedOutput(const TensorWorkerKey& key)
{
    auto it=tensorWorkerOps_.find(key);
    if(it==tensorWorkerOps_.end())return;
    auto& w=it->second;
    if(!w.overlapOutput || w.outputRetryScheduled)return;
    size_t first=0,count=0;
    if(!w.outputDrain.reserve(first,count)) {
        if(w.outputDrain.done() && w.rowsCompleted==w.dispatch.expectedRows)finishTensorWorker(key,true);
        return;
    }
    const size_t offset=first*w.dispatch.expectedCols*2,bytes=count*w.dispatch.expectedCols*2;
    std::vector<uint8_t> raw(bytes);
    for(size_t j=0;j<bytes/2;++j) {
        const uint16_t bits=golem_float_to_fp16(w.tilePValues[offset/2+j]);
        std::memcpy(raw.data()+j*2,&bits,2);
    }
    const uint64_t tag=w.pendingOutputTag=nextTensorLocalTag_++;
    const uint64_t submit=getCurrentSimCycle();
    const bool accepted=globalMem_->localWriteAsync(w.localPackedPAddr+offset,raw,
        LocalMemoryClient::SFU,tag,[this,key,first,count,offset,raw,tag,submit](bool ok,uint64_t returned) {
            auto found=tensorWorkerOps_.find(key);if(found==tensorWorkerOps_.end())return;
            auto& state=found->second;
            if(!ok || returned!=tag || state.pendingOutputTag!=tag){finishTensorWorker(key,false);return;}
            state.outputDrain.complete(first,count);
            std::copy(raw.begin(),raw.end(),state.attentionResult.observedPackedP.begin()+offset);
            tensorNormalizeLocalWriteBytes_+=raw.size();
            traceResourceInterval("attention_output","band_write",coreId_,tag,state.attentionJobId,
                state.generation,submit,submit,getCurrentSimCycle(),getCurrentSimCycle(),raw.size(),0,state.localPackedPAddr+offset);
            pumpAttentionPackedOutput(key);
        });
    if(accepted){++tensorTileStreamWriteRequests_;return;}
    w.outputDrain.cancel();w.outputRetryScheduled=true;++tensorLocalRetryEvents_;
    rowEngineSelfLink_->send(1,new TensorRowEngineEvent(std::get<1>(key),std::get<2>(key),0,
        TensorRowEngineStage::Max,TensorRowEngineEventKind::PackedOutputRetry,tag,w.generation));
}

void SFU::issueTensorInputDma(const TensorWorkerKey& key, uint32_t contextIndex)
{
    auto workerIt = tensorWorkerOps_.find(key);
    if (workerIt == tensorWorkerOps_.end() || globalMem_ == nullptr ||
        contextIndex >= workerIt->second.contexts.size()) {
        return;
    }
    TensorWorkerState& worker = workerIt->second;
    TensorWorkerState::Context& context = worker.contexts[contextIndex];
    const uint32_t bandEnd = worker.dispatch.row + worker.dispatch.expectedRows;
    if (context.busy || worker.nextRow >= bandEnd) {
        return;
    }

    context.busy = true;
    context.row = worker.nextRow++;
    traceAttentionMark(key,contextIndex,"row_begin");
    context.laneValues.clear();
    context.laneValues.reserve(rowEngineVectorLanes_);
    const uint64_t rowBytes = static_cast<uint64_t>(worker.dispatch.expectedCols) * sizeof(float);
    if (worker.localTileMode) {
        auto onlineIt = attentionOnlineContexts_.find(
            AttentionOnlineRowKey(worker.attentionJobId,
                worker.attentionOnlineHeadIndex, context.row));
        if (worker.attentionKvTileIndex == 0) {
            AttentionOnlineRowContext& online = attentionOnlineContexts_[
                AttentionOnlineRowKey(worker.attentionJobId,
                    worker.attentionOnlineHeadIndex, context.row)];
            online.valid = true;
            online.jobId = worker.attentionJobId;
            online.globalRow = context.row;
            online.m = -std::numeric_limits<double>::infinity();
            online.l = 0.0;
        } else if (onlineIt == attentionOnlineContexts_.end() ||
                   !onlineIt->second.valid) {
            finishTensorWorker(key, false);
            return;
        }
        context.scratchAddr = worker.scratchAddr +
            static_cast<uint64_t>(context.row - worker.dispatch.row) * rowBytes;
        beginTensorRowStage(key, contextIndex, TensorRowEngineStage::Max);
        return;
    }
    const uint64_t inputAddr = tensorWorkerHostAddress(worker.dispatch, context.row, false);
    globalMem_->dma_read_from_host_to_globalmem(
        inputAddr,
        rowBytes,
        context.scratchAddr,
        [this, key, contextIndex](bool ok) {
            auto it = tensorWorkerOps_.find(key);
            if (it == tensorWorkerOps_.end() || contextIndex >= it->second.contexts.size()) {
                return;
            }
            if (!ok) {
                finishTensorWorker(key, false);
                return;
            }
            statTensorInputDmaReadyTick_->addData(getCurrentSimCycle());
            beginTensorRowStage(key, contextIndex, TensorRowEngineStage::Max);
        });
}

void SFU::beginTensorRowStage(const TensorWorkerKey& key,
                              uint32_t contextIndex,
                              TensorRowEngineStage stage)
{
    auto workerIt = tensorWorkerOps_.find(key);
    if (workerIt == tensorWorkerOps_.end() || contextIndex >= workerIt->second.contexts.size()) {
        return;
    }
    TensorWorkerState::Context& context = workerIt->second.contexts[contextIndex];
    context.stage = stage;
    context.chunkBegin = 0;
    traceAttentionMark(key,contextIndex,"stage_begin");
    context.laneValues.clear();
    if (stage == TensorRowEngineStage::Max) {
        context.rowMax = -std::numeric_limits<float>::infinity();
        if (workerIt->second.localTileMode) {
            TensorWorkerState& worker = workerIt->second;
            if (worker.tileStreamActive) {
                const size_t rowIndex = context.row - worker.dispatch.row;
                const size_t begin = rowIndex * worker.dispatch.expectedCols;
                const size_t end = begin + worker.dispatch.expectedCols;
                if (end > worker.tileScoreValues.size()) {
                    finishTensorWorker(key, false);
                    return;
                }
                context.residentValues.assign(
                    worker.tileScoreValues.begin() + begin,
                    worker.tileScoreValues.begin() + end);
            } else if (!worker.directScoreMode) {
                context.residentValues.assign(
                    worker.dispatch.expectedCols, 0.0f);
            } else {
                context.residentValues.clear();
            }
        }
    } else if (stage == TensorRowEngineStage::ExpSum) {
        context.rowSum = 0.0;
        context.reductionPartials.clear();
        context.invSum = 0.0f;
        context.prefetchedSoftmaxSubChunk = UINT32_MAX;
        context.prefetchedSoftmaxSubDone = 0;
        context.chunkReductionWidth = 0;
        context.chunkReductionValue = 0.0f;
        context.chunkReductionActive = false;
        context.chunkReductionWaiting = false;
    } else {
        if (!workerIt->second.localTileMode &&
            (context.rowSum == 0.0 || context.invSum == 0.0f)) {
            finishTensorWorker(key, false);
            return;
        }
        context.invSum = workerIt->second.localTileMode
            ? context.tileWeightScale
            : context.invSum;
    }
    issueTensorLocalRead(key, contextIndex);
}

void SFU::scheduleTensorLocalRetry(const TensorWorkerKey& key,
                                   uint32_t contextIndex,
                                   TensorRowEngineEventKind kind)
{
    auto workerIt = tensorWorkerOps_.find(key);
    if (workerIt == tensorWorkerOps_.end() || rowEngineSelfLink_ == nullptr ||
        contextIndex >= workerIt->second.contexts.size()) {
        return;
    }
    const TensorWorkerState::Context& context = workerIt->second.contexts[contextIndex];
    ++tensorLocalRetryEvents_;
    rowEngineSelfLink_->send(
        1,
        new TensorRowEngineEvent(std::get<1>(key), std::get<2>(key),
                                 contextIndex, context.stage,
                                 kind, context.pendingLocalTag,
                                 workerIt->second.generation));
}

void SFU::issueTensorLocalRead(const TensorWorkerKey& key, uint32_t contextIndex)
{
    auto workerIt = tensorWorkerOps_.find(key);
    if (workerIt == tensorWorkerOps_.end() || globalMem_ == nullptr ||
        contextIndex >= workerIt->second.contexts.size()) {
        return;
    }
    TensorWorkerState& worker = workerIt->second;
    TensorWorkerState::Context& context = worker.contexts[contextIndex];
    const uint32_t remaining = worker.dispatch.expectedCols - context.chunkBegin;
    const uint32_t hardwareLanes =
        context.stage == TensorRowEngineStage::ExpSum
            ? rowEngineExpLanes_ : rowEngineVectorLanes_;
    const uint32_t chunkElems = std::min(hardwareLanes, remaining);
    const size_t chunkBytes = static_cast<size_t>(chunkElems) * sizeof(float);
    context.pendingLocalTag = nextTensorLocalTag_++;
    context.inputConverted = context.stage != TensorRowEngineStage::Max;
    context.conversionPending = false;
    const uint64_t localTag = context.pendingLocalTag;
    const bool rowResident = worker.localTileMode &&
        (!worker.directScoreMode ||
         context.residentValues.size() == worker.dispatch.expectedCols);
    if (rowResident &&
        (context.stage != TensorRowEngineStage::Max || worker.tileStreamActive ||
         worker.directScoreMode)) {
        if (context.residentValues.size() != worker.dispatch.expectedCols) {
            finishTensorWorker(key, false);
            return;
        }
        context.laneValues.assign(
            context.residentValues.begin() + context.chunkBegin,
            context.residentValues.begin() + context.chunkBegin + chunkElems);
        tensorLaneBufferHighWater_ = std::max<uint64_t>(
            tensorLaneBufferHighWater_, context.laneValues.size());
        scheduleTensorRowStage(key, contextIndex, context.stage);
        return;
    }
    if (worker.directScoreMode) {
        const size_t begin=size_t(context.row-worker.dispatch.row)*worker.dispatch.expectedCols;
        const bool whole=context.stage==TensorRowEngineStage::Max && context.chunkBegin==0 && context.residentValues.empty();
        const size_t offset=begin+(whole?0:context.chunkBegin),count=whole?worker.dispatch.expectedCols:chunkElems;
        if(!attentionScoreTiles_.canRead(worker.scoreSlot,worker.scoreTag,offset,count)){
            finishTensorWorker(key,false);return;
        }
        const auto slot=worker.scoreSlot;const auto tag=worker.scoreTag;
        if(!attentionScoreTiles_.reserveRead(slot,tag,offset,count)){finishTensorWorker(key,false);return;}
        const bool accepted=globalMem_->localReadAsync(attentionScoreTiles_.address(slot,offset),count*sizeof(float),
            LocalMemoryClient::SFU,localTag,
            [this,key,contextIndex,slot,tag,localTag,count,chunkElems,whole](bool ok,uint64_t returnedTag,const std::vector<uint8_t>& raw) {
                const bool visible=attentionScoreTiles_.finishRead(slot,tag);
                if(!visible)return;
                auto it=tensorWorkerOps_.find(key);if(it==tensorWorkerOps_.end() || contextIndex>=it->second.contexts.size())return;
                auto& c=it->second.contexts[contextIndex];
                if(!ok || returnedTag!=localTag || c.pendingLocalTag!=localTag || raw.size()!=count*sizeof(float)){
                    finishTensorWorker(key,false);return;
                }
                std::vector<float> values(count);std::memcpy(values.data(),raw.data(),raw.size());
                if(whole){c.residentValues=std::move(values);c.laneValues.assign(c.residentValues.begin(),c.residentValues.begin()+chunkElems);}
                else c.laneValues=std::move(values);
                statAttentionClusterScoreLtcmReads_->addData(1);statAttentionClusterScoreLtcmReadBytes_->addData(raw.size());
                tensorLaneBufferHighWater_=std::max<uint64_t>(tensorLaneBufferHighWater_,c.laneValues.size());
                scheduleTensorRowStage(key,contextIndex,c.stage);
            });
        if(!accepted){attentionScoreTiles_.finishRead(slot,tag);scheduleTensorLocalRetry(key,contextIndex,TensorRowEngineEventKind::LocalReadRetry);}
        return;
    }
    traceAttentionMark(key,contextIndex,"local_read_submit");
    const bool accepted = globalMem_->localReadAsync(
        context.scratchAddr + static_cast<uint64_t>(context.chunkBegin) * sizeof(float),
        chunkBytes,
        LocalMemoryClient::SFU,
        localTag,
        [this, key, contextIndex, chunkElems, chunkBytes](
            bool ok, uint64_t tag, const std::vector<uint8_t>& raw) {
            auto it = tensorWorkerOps_.find(key);
            if (it == tensorWorkerOps_.end() || contextIndex >= it->second.contexts.size()) {
                return;
            }
            TensorWorkerState::Context& callbackContext = it->second.contexts[contextIndex];
            if (!ok || tag != callbackContext.pendingLocalTag || raw.size() != chunkBytes) {
                finishTensorWorker(key, false);
                return;
            }
            callbackContext.laneValues.resize(chunkElems);
            std::memcpy(callbackContext.laneValues.data(), raw.data(), chunkBytes);
            if (chunkElems > tensorLaneBufferHighWater_) {
                tensorLaneBufferHighWater_ = chunkElems;
            }
            if (callbackContext.stage == TensorRowEngineStage::Max) {
                tensorMaxLocalReadBytes_ += chunkBytes;
            } else if (callbackContext.stage == TensorRowEngineStage::ExpSum) {
                tensorExpSumLocalReadBytes_ += chunkBytes;
            } else {
                tensorNormalizeLocalReadBytes_ += chunkBytes;
            }
            traceAttentionMark(key,contextIndex,"local_read_done");
            scheduleTensorRowStage(key, contextIndex, callbackContext.stage);
        });
    if (!accepted) {
        scheduleTensorLocalRetry(key, contextIndex, TensorRowEngineEventKind::LocalReadRetry);
    }
}

void SFU::issueTensorLocalWrite(const TensorWorkerKey& key, uint32_t contextIndex)
{
    auto workerIt = tensorWorkerOps_.find(key);
    if (workerIt == tensorWorkerOps_.end() || globalMem_ == nullptr ||
        contextIndex >= workerIt->second.contexts.size()) {
        return;
    }
    TensorWorkerState& worker = workerIt->second;
    TensorWorkerState::Context& context = worker.contexts[contextIndex];
    if (worker.tileStreamActive &&
        context.stage == TensorRowEngineStage::Normalize) {
        const size_t rowIndex = context.row - worker.dispatch.row;
        const size_t begin = rowIndex * worker.dispatch.expectedCols +
            context.chunkBegin;
        const size_t end = begin + context.laneValues.size();
        if (end > worker.tilePValues.size()) {
            finishTensorWorker(key, false);
            return;
        }
        std::copy(context.laneValues.begin(), context.laneValues.end(),
                  worker.tilePValues.begin() + begin);
        advanceTensorRowChunk(key, contextIndex);
        return;
    }
    std::vector<uint8_t> raw(context.laneValues.size() * sizeof(float));
    std::memcpy(raw.data(), context.laneValues.data(), raw.size());
    context.pendingLocalTag = nextTensorLocalTag_++;
    const uint64_t localTag = context.pendingLocalTag;
    const size_t chunkBytes = raw.size();
    if(worker.directPMode && context.stage==TensorRowEngineStage::Normalize) {
        const size_t rowIndex=context.row-worker.dispatch.row;
        if(context.residentValues.size()!=worker.dispatch.expectedCols){finishTensorWorker(key,false);return;}
        // Each row's initial score read has ACKed before this in-place P write.
        std::copy(context.laneValues.begin(),context.laneValues.end(),context.residentValues.begin()+context.chunkBegin);
        if(context.chunkBegin+context.laneValues.size()<worker.dispatch.expectedCols){advanceTensorRowChunk(key,contextIndex);return;}
        const size_t begin=rowIndex*worker.dispatch.expectedCols,count=worker.dispatch.expectedCols;
        const auto slot=worker.pSlot;const auto tag=worker.pTag;
        if(!attentionPTiles_.reserveWrite(slot,tag,begin,count)){finishTensorWorker(key,false);return;}
        std::vector<uint8_t> payload(count*sizeof(float));std::memcpy(payload.data(),context.residentValues.data(),payload.size());
        const bool accepted=globalMem_->localWriteAsync(attentionPTiles_.address(slot,begin),payload,
            LocalMemoryClient::SFU,localTag,[this,key,contextIndex,slot,tag,begin,count,localTag](bool ok,uint64_t returnedTag) {
                const bool visible=attentionPTiles_.finishWrite(slot,tag,begin,count,ok);
                if(!visible && !attentionPTiles_.reserved(slot,tag))return;
                auto it=tensorWorkerOps_.find(key);if(it==tensorWorkerOps_.end() || contextIndex>=it->second.contexts.size())return;
                if(!ok || !visible || returnedTag!=localTag || it->second.contexts[contextIndex].pendingLocalTag!=localTag){finishTensorWorker(key,false);return;}
                statAttentionClusterPLtcmWrites_->addData(1);statAttentionClusterPLtcmWriteBytes_->addData(count*sizeof(float));
                advanceTensorRowChunk(key,contextIndex);
            });
        if(!accepted){attentionPTiles_.finishWrite(slot,tag,begin,count,false);scheduleTensorLocalRetry(key,contextIndex,TensorRowEngineEventKind::LocalWriteRetry);}
        return;
    }
    traceAttentionMark(key,contextIndex,"local_write_submit");
    const bool accepted = globalMem_->localWriteAsync(
        context.scratchAddr + static_cast<uint64_t>(context.chunkBegin) * sizeof(float),
        raw,
        LocalMemoryClient::SFU,
        localTag,
        [this, key, contextIndex, chunkBytes](bool ok, uint64_t tag) {
            auto it = tensorWorkerOps_.find(key);
            if (it == tensorWorkerOps_.end() || contextIndex >= it->second.contexts.size()) {
                return;
            }
            TensorWorkerState::Context& callbackContext = it->second.contexts[contextIndex];
            if (!ok || tag != callbackContext.pendingLocalTag) {
                finishTensorWorker(key, false);
                return;
            }
            if (callbackContext.stage == TensorRowEngineStage::Max) {
                tensorMaxLocalWriteBytes_ += chunkBytes;
            } else if (callbackContext.stage == TensorRowEngineStage::ExpSum) {
                tensorExpSumLocalWriteBytes_ += chunkBytes;
            } else {
                tensorNormalizeLocalWriteBytes_ += chunkBytes;
            }
            traceAttentionMark(key,contextIndex,"local_write_done");
            advanceTensorRowChunk(key, contextIndex);
        });
    if (!accepted) {
        scheduleTensorLocalRetry(key, contextIndex, TensorRowEngineEventKind::LocalWriteRetry);
    }
}

void SFU::submitInputConversion(size_t count, std::function<bool()> valid,
    std::function<void(size_t,size_t)> convert, std::function<void()> done)
{
    if (!inputConversionPort_) throw std::logic_error("SFU conversion requires a bound TileEngine");
    inputConversionPort_->submitInputConversion(count,std::move(valid),std::move(convert),std::move(done));
}

void SFU::scheduleTensorRowStage(const TensorWorkerKey& key,
                                 uint32_t contextIndex,
                                 TensorRowEngineStage stage)
{
    auto workerIt = tensorWorkerOps_.find(key);
    if (workerIt == tensorWorkerOps_.end() || rowEngineSelfLink_ == nullptr ||
        contextIndex >= workerIt->second.contexts.size() ||
        !workerIt->second.contexts[contextIndex].busy) {
        finishTensorWorker(key, false);
        return;
    }

    TensorWorkerState::Context& context = workerIt->second.contexts[contextIndex];
    if (context.stage != stage || context.laneValues.empty()) {
        finishTensorWorker(key, false);
        return;
    }
    if (inputConversionEnabled_ && stage == TensorRowEngineStage::Max && !context.inputConverted) {
        if (context.conversionPending) return;
        context.conversionPending = true;
        traceAttentionMark(key,contextIndex,"convert_submit");
        const uint64_t tag=context.pendingLocalTag;
        auto valid=[this,key,contextIndex,tag]() {
            auto it=tensorWorkerOps_.find(key);
            return it!=tensorWorkerOps_.end() && contextIndex<it->second.contexts.size() &&
                it->second.contexts[contextIndex].busy &&
                it->second.contexts[contextIndex].stage==TensorRowEngineStage::Max &&
                it->second.contexts[contextIndex].pendingLocalTag==tag;
        };
        submitInputConversion(context.laneValues.size(),valid,
            [this,key,contextIndex](size_t begin,size_t count) {
                auto& values=tensorWorkerOps_.at(key).contexts[contextIndex].laneValues;
                for(size_t i=begin;i<begin+count;++i) values[i]=TEInputConversionAPI::round(values[i]);
            },[this,key,contextIndex]() {
                auto& c=tensorWorkerOps_.at(key).contexts[contextIndex];
                traceAttentionMark(key,contextIndex,"convert_done");
                c.conversionPending=false;c.inputConverted=true;
                scheduleTensorRowStage(key,contextIndex,c.stage);
            });
        return;
    }
    scheduleTensorHardwareOperation(
        key, contextIndex,
        stage == TensorRowEngineStage::Max
            ? TensorRowEngineEventKind::ScaleDone
            : TensorRowEngineEventKind::ResourceDone);
}

TensorHardwarePipeline* SFU::tensorHardwarePipeline(
    TensorRowEngineStage stage, TensorRowEngineEventKind completionKind)
{
    if (completionKind == TensorRowEngineEventKind::ScaleDone)
        return &scalePipeline_;
    if (completionKind == TensorRowEngineEventKind::MaxCompareDone)
        return &maxComparePipeline_;
    if (completionKind == TensorRowEngineEventKind::MaxReductionDone)
        return &maxReductionPipeline_;
    if (completionKind == TensorRowEngineEventKind::SumReductionDone)
        return &sumReductionPipeline_;
    if (completionKind == TensorRowEngineEventKind::OnlineMaxDone)
        return &onlineMaxPipeline_;
    if (completionKind == TensorRowEngineEventKind::OnlineExpDone)
        return &onlineExpPipeline_;
    if (completionKind == TensorRowEngineEventKind::OnlineMulDone)
        return &onlineMulPipeline_;
    if (completionKind == TensorRowEngineEventKind::OnlineAddDone)
        return &onlineAddPipeline_;
    if (completionKind == TensorRowEngineEventKind::ReciprocalDone) {
        return &reciprocalPipeline_;
    }
    if (completionKind != TensorRowEngineEventKind::ResourceDone) return nullptr;
    if (stage == TensorRowEngineStage::ExpSum) return &expPipeline_;
    if (stage == TensorRowEngineStage::Normalize) return &normalizePipeline_;
    return nullptr;
}

void SFU::traceAttentionMath(const TensorWorkerKey& key,uint32_t index,
    const char* channel,const char* op,uint64_t attempt,uint64_t specialBegin,
    uint64_t inputDone,uint64_t issue,uint64_t computeDone,uint64_t visible,size_t elements)
{
    static const bool enabled=[] {const char* s=std::getenv("GOLEM_ATTENTION_MATH_TRACE");return s&&std::strcmp(s,"0")!=0;}();
    if(!enabled||!resourceTraceEnabled())return;
    auto it=tensorWorkerOps_.find(key);if(it==tensorWorkerOps_.end()||!it->second.localTileMode||index>=it->second.contexts.size())return;
    const auto ticks=[this](uint64_t c){return ceilMulDiv(c,rowEngineTimebaseTicksPerSecond_,rowEngineAcceleratorClockHz_);};
    if(!resourceTraceLocationSelected(coreId_,ticks(attempt),ticks(visible)))return;
    const auto&w=it->second;const auto&c=w.contexts[index];
    std::printf("[ATTENTION_MATH] core=%u tag=%llu job=%llu kv=%u row=%u context=%u chunk=%u stage=%u channel=%s op=%s attempt=%llu special_begin=%llu input_done=%llu issue=%llu compute_done=%llu visible=%llu elements=%zu local_tag=%llu\n",
        coreId_,(unsigned long long)std::get<1>(key),(unsigned long long)w.attentionJobId,w.attentionKvTileIndex,c.row,index,c.chunkBegin,unsigned(c.stage),channel,op,
        (unsigned long long)attempt,(unsigned long long)specialBegin,(unsigned long long)inputDone,(unsigned long long)issue,(unsigned long long)computeDone,(unsigned long long)visible,elements,(unsigned long long)c.pendingLocalTag);
}

void SFU::traceAttentionMark(const TensorWorkerKey& key,uint32_t index,const char* event)
{
    auto now=rowEngineCurrentCycle();traceAttentionMath(key,index,"mark",event,now,now,now,now,now,now,0);
}

void SFU::scheduleTensorHardwareOperation(
    const TensorWorkerKey& key, uint32_t contextIndex,
    TensorRowEngineEventKind completionKind)
{
    auto workerIt = tensorWorkerOps_.find(key);
    if (workerIt == tensorWorkerOps_.end() || rowEngineSelfLink_ == nullptr ||
        contextIndex >= workerIt->second.contexts.size()) {
        return;
    }
    TensorWorkerState::Context& context = workerIt->second.contexts[contextIndex];
    TensorHardwarePipeline* pipeline =
        tensorHardwarePipeline(context.stage, completionKind);
    if (!context.busy || pipeline == nullptr) {
        finishTensorWorker(key, false);
        return;
    }

    if(workerAlu_) {
        const uint64_t now=rowEngineCurrentCycle();
        if(!context.aluProgramActive) {
            context.aluProgram.clear();context.aluMicroIndex=0;context.aluSpecial={};
            auto add=[&](AluOp op,size_t count){if(count)context.aluProgram.emplace_back(int(op),count);};
            auto tree=[&](AluOp op,size_t n){for(;n>1;n=(n+1)/2)add(op,n/2);};
            const auto& w=workerIt->second;const size_t n=context.laneValues.size();
            switch(completionKind) {
            case TensorRowEngineEventKind::ScaleDone:
                if(w.dispatch.value!=0.0){add(AluOp::Mul,n);if(w.dispatch.value<0.0)add(AluOp::Compare,n);}break;
            case TensorRowEngineEventKind::MaxCompareDone:break; // no arithmetic in legacy callback
            case TensorRowEngineEventKind::MaxReductionDone:tree(AluOp::Max,n);add(AluOp::Max,1);break;
            case TensorRowEngineEventKind::SumReductionDone:
                tree(AluOp::Add,n?n:context.reductionPartials.size());break;
            case TensorRowEngineEventKind::OnlineMaxDone:add(AluOp::Max,1);break;
            case TensorRowEngineEventKind::OnlineExpDone:
                add(AluOp::Sub,1);context.aluProgram.emplace_back(100,1);break;
            case TensorRowEngineEventKind::OnlineMulDone:add(AluOp::Mul,2);break;
            case TensorRowEngineEventKind::OnlineAddDone:add(AluOp::Add,1);break;
            case TensorRowEngineEventKind::ReciprocalDone:
                context.aluProgram.emplace_back(101,1);if(w.localTileMode)add(AluOp::Mul,2);break;
            case TensorRowEngineEventKind::ResourceDone:
                if(context.stage==TensorRowEngineStage::ExpSum){
                    if(!attentionSoftmaxOverlap_ ||
                       context.prefetchedSoftmaxSubChunk!=context.chunkBegin)
                        add(AluOp::Sub,n);
                    const char* predEnv=std::getenv("GOLEM_ATTENTION_EXP_PREDICATION");
                    const size_t active=(predEnv && std::strcmp(predEnv,"0")!=0 && w.localTileMode && w.dispatch.value<0.0)
                        ? attentionExpActiveLanes(context.row,w.attentionKeyBegin,context.chunkBegin,n):n;
                    if(active)context.aluProgram.emplace_back(100,active);
                }
                else if(context.stage==TensorRowEngineStage::Normalize)add(AluOp::Mul,n);
                break;
            default:output_.fatal(CALL_INFO,-1,"Unsupported ALU Attention operation\n");
            }
            context.aluProgramActive=true;
        }
        context.pendingHardwareCompletionKind=completionKind;
        if(context.aluMicroIndex==context.aluProgram.size()) {
            context.aluProgramActive=false;
            rowEngineSelfLink_->send(1,new TensorRowEngineEvent(std::get<1>(key),std::get<2>(key),contextIndex,
                context.stage,completionKind,context.pendingLocalTag,workerIt->second.generation));
            return;
        }
        const auto micro=context.aluProgram[context.aluMicroIndex];uint64_t done=0,first=now;
        if(!context.traceMathAttempt)context.traceMathAttempt=now;
        const char* unit=nullptr;
        if(micro.first<100) {
            WorkerAlu::Grant grant;
            if(!workerAlu_->reserve(AluOp(micro.first),micro.second,now,&grant)) {
                rowEngineSelfLink_->send(1,new TensorRowEngineEvent(std::get<1>(key),std::get<2>(key),contextIndex,
                    context.stage,TensorRowEngineEventKind::HardwareRetry,context.pendingLocalTag,workerIt->second.generation));return;
            }
            done=grant.done;first=grant.first;unit=WorkerAlu::name(AluOp(micro.first));
        } else {
            if (attentionSoftmaxOverlap_ && micro.first == 100 &&
                context.stage == TensorRowEngineStage::ExpSum) {
                if (context.prefetchedSoftmaxSubChunk == context.chunkBegin &&
                    now < context.prefetchedSoftmaxSubDone) {
                    rowEngineSelfLink_->send(context.prefetchedSoftmaxSubDone - now,
                        new TensorRowEngineEvent(std::get<1>(key), std::get<2>(key),
                            contextIndex, context.stage,
                            TensorRowEngineEventKind::HardwareRetry,
                            context.pendingLocalTag, workerIt->second.generation));
                    return;
                }
                const uint32_t nextChunk = context.chunkBegin +
                    static_cast<uint32_t>(context.laneValues.size());
                if (nextChunk < workerIt->second.dispatch.expectedCols &&
                    context.prefetchedSoftmaxSubChunk != nextChunk) {
                    const size_t nextCount = std::min<size_t>(rowEngineExpLanes_,
                        workerIt->second.dispatch.expectedCols - nextChunk);
                    WorkerAlu::Grant grant;
                    const bool prefetchAccepted = workerAlu_->reserve(AluOp::Sub, nextCount, now, &grant);
                    const char* nonblockingEnv = std::getenv("GOLEM_ATTENTION_NONBLOCKING_PREFETCH");
                    const bool nonblocking = nonblockingEnv && std::strcmp(nonblockingEnv,"0") != 0;
                    if (!prefetchAccepted && !nonblocking) {
                        rowEngineSelfLink_->send(1, new TensorRowEngineEvent(
                            std::get<1>(key), std::get<2>(key), contextIndex,
                            context.stage, TensorRowEngineEventKind::HardwareRetry,
                            context.pendingLocalTag, workerIt->second.generation));
                        return;
                    }
                    // Failed speculation never gates ready demand work. If no
                    // prefetch is accepted, the next chunk issues its own Sub.
                    if (prefetchAccepted) {
                    context.prefetchedSoftmaxSubChunk = nextChunk;
                    context.prefetchedSoftmaxSubDone = grant.done;
                    traceAttentionMath(key,contextIndex,"prefetch","sub",now,now,now,grant.first,grant.done,grant.done,nextCount);
                    if (resourceTraceEnabled()) {
                        const uint64_t start = ceilMulDiv(
                            grant.first, rowEngineTimebaseTicksPerSecond_,
                            rowEngineAcceleratorClockHz_);
                        const uint64_t end = ceilMulDiv(
                            grant.done, rowEngineTimebaseTicksPerSecond_,
                            rowEngineAcceleratorClockHz_);
                        traceResourceInterval("worker_alu", "sub", coreId_,
                            ++traceResourceSequence_, context.pendingLocalTag,
                            workerIt->second.generation, start, start, end, end,
                            nextCount * sizeof(float) * 2, 0, 0, contextIndex);
                    }
                    }
                }
            }
            if (attentionSoftmaxOverlap_ && micro.first == 100 &&
                context.stage == TensorRowEngineStage::ExpSum &&
                context.prefetchedSoftmaxSubChunk == context.chunkBegin &&
                now < context.prefetchedSoftmaxSubDone) {
                rowEngineSelfLink_->send(context.prefetchedSoftmaxSubDone - now,
                    new TensorRowEngineEvent(std::get<1>(key), std::get<2>(key),
                        contextIndex, context.stage,
                        TensorRowEngineEventKind::HardwareRetry,
                        context.pendingLocalTag, workerIt->second.generation));
                return;
            }
            auto& p=micro.first==100?expPipeline_:reciprocalPipeline_;
            if(!workerAlu_->special(p,micro.second,1,now,context.aluSpecial,done)) {
                rowEngineSelfLink_->send(1,new TensorRowEngineEvent(std::get<1>(key),std::get<2>(key),contextIndex,
                    context.stage,TensorRowEngineEventKind::HardwareRetry,context.pendingLocalTag,workerIt->second.generation));return;
            }
            if (attentionSoftmaxOverlap_ && micro.first == 100 && context.stage == TensorRowEngineStage::ExpSum &&
                context.prefetchedSoftmaxSubChunk == context.chunkBegin) {
                context.prefetchedSoftmaxSubChunk = UINT32_MAX;
                context.prefetchedSoftmaxSubDone = 0;
            }
            unit=micro.first==100?"exp":"reciprocal";
        }
        if(resourceTraceEnabled()) {
            const uint64_t start=ceilMulDiv(first,rowEngineTimebaseTicksPerSecond_,rowEngineAcceleratorClockHz_);
            const uint64_t end=ceilMulDiv(done,rowEngineTimebaseTicksPerSecond_,rowEngineAcceleratorClockHz_);
            traceResourceInterval(micro.first<100?"worker_alu":"sfu",unit,coreId_,++traceResourceSequence_,
                context.pendingLocalTag,workerIt->second.generation,start,start,end,end,micro.second*2,0,0,contextIndex);
        }
        if(micro.first<100)traceAttentionMath(key,contextIndex,"main",unit,context.traceMathAttempt,now,now,first,done,done,micro.second);
        else {const auto&s=context.aluSpecial;traceAttentionMath(key,contextIndex,"main",unit,context.traceMathAttempt,s.traceAttempt,s.traceInputDone,s.tracePipelineIssue,s.computeDone,done,micro.second);}
        context.traceMathAttempt=0;
        context.aluSpecial={};
        ++context.aluMicroIndex;
        const bool last=context.aluMicroIndex==context.aluProgram.size();
        if(last)context.aluProgramActive=false;
        rowEngineSelfLink_->send(std::max<uint64_t>(1,done-now),new TensorRowEngineEvent(std::get<1>(key),std::get<2>(key),contextIndex,
            context.stage,last?completionKind:TensorRowEngineEventKind::HardwareRetry,context.pendingLocalTag,workerIt->second.generation));
        return;
    }
    if (resourceTraceEnabled() && context.traceHardwareSubmit == 0)
        context.traceHardwareSubmit = getCurrentSimCycle();
    const uint64_t now = rowEngineCurrentCycle();
    uint64_t completionCycle = 0;
    context.pendingHardwareCompletionKind = completionKind;
    if (!pipeline->reserve(now, &completionCycle)) {
        ++tensorHardwareBackpressureEvents_;
        rowEngineSelfLink_->send(
            pipeline->retryDelay(now),
            new TensorRowEngineEvent(
                std::get<1>(key), std::get<2>(key), contextIndex, context.stage,
                TensorRowEngineEventKind::HardwareRetry,
                context.pendingLocalTag, workerIt->second.generation));
        return;
    }

    const uint64_t issueCycle = completionCycle - pipeline->latency;
    const uint64_t issueTick = ceilMulDiv(
        issueCycle, rowEngineTimebaseTicksPerSecond_, rowEngineAcceleratorClockHz_);
    if (resourceTraceEnabled()) {
        context.traceHardwareRequest = ++traceResourceSequence_;
        context.traceHardwareStart = issueTick;
        const char* resource = "unknown";
        if (pipeline == &scalePipeline_) resource = "scale";
        else if (pipeline == &maxComparePipeline_) resource = "max_compare";
        else if (pipeline == &maxReductionPipeline_) resource = "max_reduce";
        else if (pipeline == &sumReductionPipeline_) resource = "sum_reduce";
        else if (pipeline == &expPipeline_) resource = "exp";
        else if (pipeline == &normalizePipeline_) resource = "normalize";
        else if (pipeline == &onlineMaxPipeline_) resource = "online_max";
        else if (pipeline == &onlineExpPipeline_) resource = "online_exp";
        else if (pipeline == &onlineMulPipeline_) resource = "online_mul";
        else if (pipeline == &onlineAddPipeline_) resource = "online_add";
        else if (pipeline == &reciprocalPipeline_) resource = "reciprocal";
        context.traceHardwareResource = resource;
    }
    if ((completionKind == TensorRowEngineEventKind::ScaleDone ||
         completionKind == TensorRowEngineEventKind::ResourceDone) &&
        context.chunkBegin == 0) {
        if (context.stage == TensorRowEngineStage::Max) {
            statTensorMaxStartTick_->addData(issueTick);
        } else if (context.stage == TensorRowEngineStage::ExpSum) {
            statTensorExpSumStartTick_->addData(issueTick);
        } else {
            statTensorNormalizeStartTick_->addData(issueTick);
        }
    }
    rowEngineSelfLink_->send(
        std::max<uint64_t>(1, completionCycle - now),
        new TensorRowEngineEvent(
            std::get<1>(key), std::get<2>(key), contextIndex, context.stage,
            completionKind, context.pendingLocalTag, workerIt->second.generation));
}

void SFU::advanceTensorRowChunk(const TensorWorkerKey& key, uint32_t contextIndex)
{
    auto workerIt = tensorWorkerOps_.find(key);
    if (workerIt == tensorWorkerOps_.end() || contextIndex >= workerIt->second.contexts.size()) {
        return;
    }
    TensorWorkerState::Context& context = workerIt->second.contexts[contextIndex];
    context.chunkBegin += context.laneValues.size();
    context.laneValues.clear();
    if (context.chunkBegin < workerIt->second.dispatch.expectedCols) {
        issueTensorLocalRead(key, contextIndex);
        return;
    }
    if (context.stage == TensorRowEngineStage::Max) {
        statTensorMaxDoneTick_->addData(getCurrentSimCycle());
        if (workerIt->second.dispatch.value != 0.0) {
            statAttentionScaleMaskDoneTick_->addData(getCurrentSimCycle());
        }
        if (arithmetic_.fp16() && workerIt->second.localTileMode)
            scheduleTensorHardwareOperation(key,contextIndex,TensorRowEngineEventKind::OnlineMaxDone);
        else beginTensorRowStage(key, contextIndex, TensorRowEngineStage::ExpSum);
    } else if (context.stage == TensorRowEngineStage::ExpSum) {
        statTensorExpSumDoneTick_->addData(getCurrentSimCycle());
        if (context.chunkReductionActive) {
            context.chunkReductionWaiting = true;
            return;
        }
        scheduleTensorHardwareOperation(
            key, contextIndex,
            arithmetic_.fp16() ? TensorRowEngineEventKind::SumReductionDone :
                (workerIt->second.localTileMode ? TensorRowEngineEventKind::OnlineMaxDone
                : TensorRowEngineEventKind::ReciprocalDone));
    } else {
        statTensorNormalizeDoneTick_->addData(getCurrentSimCycle());
        statTensorComputeDoneTick_->addData(getCurrentSimCycle());
        completeTensorRow(key, contextIndex);
    }
}

void SFU::pumpTensorChunkReduction(const TensorWorkerKey& key, uint32_t contextIndex)
{
    auto it = tensorWorkerOps_.find(key);
    if (it == tensorWorkerOps_.end() || contextIndex >= it->second.contexts.size()) return;
    auto& context = it->second.contexts[contextIndex];
    if (!context.busy || !context.chunkReductionActive) return;
    const uint64_t now = rowEngineCurrentCycle();
    uint64_t delay = 1;
    if (context.chunkReductionWidth > 1) {
        WorkerAlu::Grant grant;
        if (workerAlu_->reserve(AluOp::Add, context.chunkReductionWidth / 2, now, &grant)) {
            traceAttentionMath(key,contextIndex,"reduce","add",now,now,now,grant.first,grant.done,grant.done,grant.elements);
            context.chunkReductionWidth = (context.chunkReductionWidth + 1) / 2;
            delay = std::max<uint64_t>(1, grant.done - now);
            if (resourceTraceEnabled()) {
                const auto ticks = [&](uint64_t cycle) {
                    return ceilMulDiv(cycle, rowEngineTimebaseTicksPerSecond_, rowEngineAcceleratorClockHz_);
                };
                traceResourceInterval("worker_alu", "softmax_chunk_reduce", coreId_,
                    ++traceResourceSequence_, context.pendingLocalTag, it->second.generation,
                    ticks(now), ticks(grant.first), ticks(grant.done), ticks(grant.done),
                    grant.elements * 2, 0, 0, contextIndex);
            }
        }
    } else {
        context.reductionPartials.push_back(context.chunkReductionValue);
        context.chunkReductionActive = false;
        if (context.chunkReductionWaiting) {
            context.chunkReductionWaiting = false;
            scheduleTensorHardwareOperation(key, contextIndex, TensorRowEngineEventKind::SumReductionDone);
        }
        return;
    }
    rowEngineSelfLink_->send(delay, new TensorRowEngineEvent(
        std::get<1>(key), std::get<2>(key), contextIndex, context.stage,
        TensorRowEngineEventKind::ChunkReductionPump, context.pendingLocalTag, it->second.generation));
}

void SFU::issueTensorOnlineAlpha(const TensorWorkerKey& key, uint32_t contextIndex)
{
    auto workerIt = tensorWorkerOps_.find(key);
    if (workerIt == tensorWorkerOps_.end() || rowEngineSelfLink_ == nullptr ||
        !workerAlu_ || contextIndex >= workerIt->second.contexts.size()) {
        return;
    }
    TensorWorkerState& worker = workerIt->second;
    TensorWorkerState::Context& context = worker.contexts[contextIndex];
    const uint64_t now = rowEngineCurrentCycle();
    const char* predEnv=std::getenv("GOLEM_ATTENTION_EXP_PREDICATION");
    if(predEnv && std::strcmp(predEnv,"0")!=0 && worker.attentionKvTileIndex==0) {
        // Initial m=-inf implies alpha=0. Keep the normal completion/join and
        // all downstream FP16 Mul/Add boundaries; no fabricated ROM service.
        rowEngineSelfLink_->send(1,new TensorRowEngineEvent(std::get<1>(key),std::get<2>(key),
            contextIndex,context.stage,TensorRowEngineEventKind::OnlineAlphaDone,
            context.pendingLocalTag,worker.generation));
        return;
    }
    if (!context.onlineAlphaSubIssued) {
        WorkerAlu::Grant grant;
        if (!workerAlu_->reserve(AluOp::Sub, 1, now, &grant)) {
            rowEngineSelfLink_->send(1, new TensorRowEngineEvent(
                std::get<1>(key), std::get<2>(key), contextIndex,
                context.stage, TensorRowEngineEventKind::OnlineAlphaRetry,
                context.pendingLocalTag, worker.generation));
            return;
        }
        if (resourceTraceEnabled()) {
            const uint64_t start = ceilMulDiv(
                grant.first, rowEngineTimebaseTicksPerSecond_,
                rowEngineAcceleratorClockHz_);
            const uint64_t end = ceilMulDiv(
                grant.done, rowEngineTimebaseTicksPerSecond_,
                rowEngineAcceleratorClockHz_);
            traceResourceInterval("worker_alu", "sub", coreId_,
                ++traceResourceSequence_, context.pendingLocalTag,
                worker.generation, start, start, end, end, sizeof(float) * 2,
                0, 0, contextIndex);
        }
        context.onlineAlphaSubIssued = true;
        traceAttentionMath(key,contextIndex,"alpha","sub",now,now,now,grant.first,grant.done,grant.done,1);
        if (grant.done > now) {
            rowEngineSelfLink_->send(grant.done - now, new TensorRowEngineEvent(
                std::get<1>(key), std::get<2>(key), contextIndex,
                context.stage, TensorRowEngineEventKind::OnlineAlphaRetry,
                context.pendingLocalTag, worker.generation));
            return;
        }
    }
    uint64_t done = 0;
    if (!workerAlu_->special(expPipeline_, 1, 1, now,
                             context.onlineAlphaSpecial, done)) {
        rowEngineSelfLink_->send(1, new TensorRowEngineEvent(
            std::get<1>(key), std::get<2>(key), contextIndex,
            context.stage, TensorRowEngineEventKind::OnlineAlphaRetry,
            context.pendingLocalTag, worker.generation));
        return;
    }
    {const auto&s=context.onlineAlphaSpecial;traceAttentionMath(key,contextIndex,"alpha","exp",s.traceAttempt,s.traceAttempt,s.traceInputDone,s.tracePipelineIssue,s.computeDone,done,1);}
    if (resourceTraceEnabled()) {
        const uint64_t computeDone = context.onlineAlphaSpecial.computeDone
            ? context.onlineAlphaSpecial.computeDone : done;
        const uint64_t start = ceilMulDiv(
            computeDone - std::min(computeDone, expPipeline_.latency),
            rowEngineTimebaseTicksPerSecond_, rowEngineAcceleratorClockHz_);
        const uint64_t end = ceilMulDiv(
            computeDone, rowEngineTimebaseTicksPerSecond_,
            rowEngineAcceleratorClockHz_);
        traceResourceInterval("sfu", "exp", coreId_,
            ++traceResourceSequence_, context.pendingLocalTag,
            worker.generation, start, start, end, end, sizeof(float), 0, 0,
            contextIndex);
    }
    rowEngineSelfLink_->send(std::max<uint64_t>(1, done - now),
        new TensorRowEngineEvent(std::get<1>(key), std::get<2>(key),
            contextIndex, context.stage, TensorRowEngineEventKind::OnlineAlphaDone,
            context.pendingLocalTag, worker.generation));
}

void SFU::completeTensorRow(const TensorWorkerKey& key, uint32_t contextIndex)
{
    auto workerIt = tensorWorkerOps_.find(key);
    if (workerIt == tensorWorkerOps_.end() || contextIndex >= workerIt->second.contexts.size()) {
        return;
    }
    TensorWorkerState& worker = workerIt->second;
    TensorWorkerState::Context& mutableContext = worker.contexts[contextIndex];
    if (worker.localTileMode) {
        traceAttentionMark(key,contextIndex,"row_done");
        const uint32_t resultIndex = mutableContext.row - worker.dispatch.row;
        if (resultIndex >= worker.attentionResult.oldOutputScale.size()) {
            finishTensorWorker(key, false);
            return;
        }
        worker.attentionResult.oldOutputScale[resultIndex] = mutableContext.oldOutputScale;
        mutableContext.busy = false;
        mutableContext.laneValues.clear();
        mutableContext.residentValues.clear();
        worker.rowsCompleted += 1;
        statSoftmaxRows_->addData(1);
        if(worker.overlapOutput) {
            worker.outputDrain.ready(resultIndex);
            pumpAttentionPackedOutput(key);
            return;
        }
        if (worker.rowsCompleted == worker.dispatch.expectedRows) {
            if (worker.tileStreamActive) {
                issueAttentionTileStreamWrite(key);
            } else {
                finishTensorWorker(key, true);
            }
        } else if (!worker.bandStream) {
            // Band mode assigns each row once after its source read ACK;
            // a completed early row must not pull an unread future row.
            issueTensorInputDma(key, contextIndex);
        }
        return;
    }
    const TensorWorkerState::Context& context = mutableContext;
    const size_t rowBytes = static_cast<size_t>(workerIt->second.dispatch.expectedCols) * sizeof(float);
    const uint64_t outputAddr = tensorWorkerHostAddress(
        workerIt->second.dispatch, context.row, true);
    globalMem_->dma_write_from_globalmem_to_host(
        context.scratchAddr,
        outputAddr,
        rowBytes,
        [this, key, contextIndex](bool ok) {
            auto it = tensorWorkerOps_.find(key);
            if (it == tensorWorkerOps_.end() || contextIndex >= it->second.contexts.size()) {
                return;
            }
            if (!ok) {
                finishTensorWorker(key, false);
                return;
            }
            statTensorOutputDmaAckTick_->addData(getCurrentSimCycle());
            statSoftmaxRows_->addData(1);
            TensorWorkerState& worker = it->second;
            TensorWorkerState::Context& callbackContext = worker.contexts[contextIndex];
            callbackContext.busy = false;
            callbackContext.laneValues.clear();
            worker.rowsCompleted += 1;
            if (worker.rowsCompleted == worker.dispatch.expectedRows) {
                finishTensorWorker(key, true);
                return;
            }
            issueTensorInputDma(key, contextIndex);
        });
}

void SFU::handleTensorRowEngineEvent(SST::Event* event)
{
    auto* rowEvent = static_cast<TensorRowEngineEvent*>(event);
    if (rowEvent->kind() == TensorRowEngineEventKind::VectorPump) {
        delete rowEvent;
        advanceVectorPipeline();
        return;
    }
    const TensorWorkerKey key(
        rowEvent->generation(), rowEvent->tag(), rowEvent->bandRow());
    const uint32_t contextIndex = rowEvent->context();
    const TensorRowEngineStage stage = rowEvent->stage();
    const TensorRowEngineEventKind kind = rowEvent->kind();
    const uint64_t localTag = rowEvent->localTag();
    const uint64_t generation = rowEvent->generation();
    delete rowEvent;

    auto workerIt = tensorWorkerOps_.find(key);
    if (workerIt == tensorWorkerOps_.end() ||
        contextIndex >= workerIt->second.contexts.size() ||
        workerIt->second.generation != generation) {
        return;
    }
    TensorWorkerState& worker = workerIt->second;
    if(kind==TensorRowEngineEventKind::PackedOutputRetry) {
        if(worker.overlapOutput && worker.outputRetryScheduled && localTag==worker.pendingOutputTag) {
            worker.outputRetryScheduled=false;pumpAttentionPackedOutput(key);
        }
        return;
    }
    if (kind == TensorRowEngineEventKind::AttentionStart) {
        if (worker.attentionFirstTileForJob) {
            statAttentionRsqrtReadyTick_->addData(getCurrentSimCycle());
        }
        if (worker.tileStreamActive) {
            issueAttentionTileStreamRead(key);
        } else {
            for (uint32_t index = 0; index < worker.contexts.size(); ++index) {
                issueTensorInputDma(key, index);
            }
        }
        return;
    }
    if (kind == TensorRowEngineEventKind::RowDispatch) {
        if (!worker.tileStreamActive ||
            localTag != worker.pendingTileStreamTag) {
            return;
        }
        issueTensorInputDma(key, contextIndex);
        ++tensorRowDispatches_;
        return;
    }
    if (kind == TensorRowEngineEventKind::TileStreamReadRetry ||
        kind == TensorRowEngineEventKind::TileStreamReadDone ||
        kind == TensorRowEngineEventKind::TileStreamWriteRetry ||
        kind == TensorRowEngineEventKind::TileStreamWriteDone) {
        if (!worker.tileStreamActive ||
            localTag != worker.pendingTileStreamTag) {
            return;
        }
        if (kind == TensorRowEngineEventKind::TileStreamReadRetry) {
            issueAttentionTileStreamRead(key);
            return;
        }
        if (kind == TensorRowEngineEventKind::TileStreamWriteRetry) {
            issueAttentionTileStreamWrite(key);
            return;
        }
        if (kind == TensorRowEngineEventKind::TileStreamReadDone) {
            tensorMaxLocalReadBytes_ +=
                worker.tileScoreValues.size() * sizeof(float);
            if(!worker.bandStream)scheduleAttentionRowDispatch(key);
            return;
        }
        tensorNormalizeLocalWriteBytes_ +=
            worker.tilePValues.size() * sizeof(float);
        finishTensorWorker(key, true);
        return;
    }
    TensorWorkerState::Context& context = worker.contexts[contextIndex];
    if (kind == TensorRowEngineEventKind::ChunkReductionPump) {
        // The row remains owned until the reduction drains. Chunk tags can
        // advance meanwhile; worker generation and row stage guard this event.
        if (context.stage == TensorRowEngineStage::ExpSum)
            pumpTensorChunkReduction(key, contextIndex);
        return;
    }
    if (kind == TensorRowEngineEventKind::OnlineAlphaRetry ||
        kind == TensorRowEngineEventKind::OnlineAlphaDone) {
        if (!context.busy || context.stage != TensorRowEngineStage::ExpSum) return;
        if (kind == TensorRowEngineEventKind::OnlineAlphaRetry) {
            issueTensorOnlineAlpha(key, contextIndex);
            return;
        }
        auto onlineIt = attentionOnlineContexts_.find(
            AttentionOnlineRowKey(worker.attentionJobId,
                worker.attentionOnlineHeadIndex, context.row));
        if (onlineIt == attentionOnlineContexts_.end() || !onlineIt->second.valid ||
            onlineIt->second.jobId != worker.attentionJobId ||
            onlineIt->second.globalRow != context.row) {
            finishTensorWorker(key, false);
            return;
        }
        const AttentionOnlineRowContext& online = onlineIt->second;
        context.pendingAlpha = std::isinf(online.m) && online.m < 0.0
            ? 0.0 : arithmetic_.exp(arithmetic_.sub(online.m, context.pendingMNew));
        context.pendingBeta = 1.0;
        context.onlineAlphaReady = true;
        traceAttentionMark(key,contextIndex,"alpha_ready");
        if (context.onlineRowSumReady)
            scheduleTensorHardwareOperation(
                key, contextIndex, TensorRowEngineEventKind::OnlineMulDone);
        return;
    }
    if (!context.busy || context.stage != stage || context.pendingLocalTag != localTag) {
        return;
    }
    if (resourceTraceEnabled() && context.traceHardwareRequest != 0 &&
        kind == context.pendingHardwareCompletionKind) {
        traceResourceInterval("sfu", context.traceHardwareResource, coreId_,
            context.traceHardwareRequest, localTag, generation, context.traceHardwareSubmit,
            context.traceHardwareStart, getCurrentSimCycle(), getCurrentSimCycle(),
            context.laneValues.size() * sizeof(float), 0, 0, contextIndex);
        context.traceHardwareRequest = context.traceHardwareSubmit = 0;
    }
    if (kind == TensorRowEngineEventKind::LocalReadRetry) {
        issueTensorLocalRead(key, contextIndex);
        return;
    }
    if (kind == TensorRowEngineEventKind::LocalWriteRetry) {
        issueTensorLocalWrite(key, contextIndex);
        return;
    }
    if (kind == TensorRowEngineEventKind::HardwareRetry) {
        scheduleTensorHardwareOperation(
            key, contextIndex, context.pendingHardwareCompletionKind);
        return;
    }
    auto numericTrace = [&](const char* phase, const std::vector<float>& values) {
        if (worker.localTileMode) traceAttentionNumeric(coreId_, worker.attentionJobId,
            worker.attentionOnlineHeadIndex, worker.attentionKvTileIndex,
            context.row, context.chunkBegin, phase, values);
    };
    if (kind == TensorRowEngineEventKind::ScaleDone) {
        numericTrace("qk", context.laneValues);
        if (worker.dispatch.value != 0.0) {
            if (context.chunkBegin == 0) {
                statAttentionScaleMaskStartTick_->addData(getCurrentSimCycle());
            }
            const bool causal = worker.dispatch.value < 0.0;
            const float scale = arithmetic_.round(static_cast<float>(std::abs(worker.dispatch.value)));
            uint64_t masked = 0;
            for (uint32_t lane = 0; lane < context.laneValues.size(); ++lane) {
                const uint32_t col = context.chunkBegin + lane;
                context.laneValues[lane] = arithmetic_.mul(context.laneValues[lane], scale);
                if (causal && worker.attentionKeyBegin + col > context.row) {
                    context.laneValues[lane] = -std::numeric_limits<float>::infinity();
                    ++masked;
                }
            }
            statAttentionScaledElements_->addData(context.laneValues.size());
            statAttentionMaskedElements_->addData(masked);
        }
        numericTrace("scaled", context.laneValues);
        // ALU mode already charged all scale/mask operations. MaxCompareDone
        // performs no arithmetic; the next real operation is the MAX tree.
        const bool fuseEmpty = workerAlu_ && attentionFusedControl_;
        if(fuseEmpty)++attentionEmptyCommandsElided_;
        scheduleTensorHardwareOperation(key, contextIndex, fuseEmpty ?
            TensorRowEngineEventKind::MaxReductionDone : TensorRowEngineEventKind::MaxCompareDone);
        return;
    }
    if (kind == TensorRowEngineEventKind::MaxCompareDone) {
        scheduleTensorHardwareOperation(
            key, contextIndex, TensorRowEngineEventKind::MaxReductionDone);
        return;
    }
    if (kind == TensorRowEngineEventKind::MaxReductionDone) {
        for (float& value : context.laneValues) value = arithmetic_.round(value);
        context.rowMax = std::max(
            context.rowMax,
            *std::max_element(context.laneValues.begin(), context.laneValues.end()));
        const bool rowResident = worker.localTileMode;
        if (rowResident) {
            std::copy(context.laneValues.begin(), context.laneValues.end(),
                      context.residentValues.begin() + context.chunkBegin);
        }
        if (worker.dispatch.value != 0.0 && !rowResident) {
            issueTensorLocalWrite(key, contextIndex);
        } else {
            advanceTensorRowChunk(key, contextIndex);
        }
        return;
    }
    if (kind == TensorRowEngineEventKind::SumReductionDone) {
        if (arithmetic_.fp16() && context.laneValues.empty()) {
            context.rowSum=arithmetic_.treeSum(context.reductionPartials);
            context.reductionPartials.clear();
            if (worker.localTileMode && workerAlu_ && attentionSoftmaxOverlap_) {
                context.onlineRowSumReady = true;
                traceAttentionMark(key,contextIndex,"rowsum_ready");
                if (context.onlineAlphaReady)
                    scheduleTensorHardwareOperation(
                        key, contextIndex, TensorRowEngineEventKind::OnlineMulDone);
                return;
            }
            scheduleTensorHardwareOperation(key,contextIndex,worker.localTileMode ?
                TensorRowEngineEventKind::OnlineExpDone : TensorRowEngineEventKind::ReciprocalDone);
            return;
        }
        numericTrace("exp", context.laneValues);
        if (arithmetic_.fp16()) context.reductionPartials.push_back(arithmetic_.treeSum(context.laneValues));
        else for (const float value : context.laneValues)
            context.rowSum = arithmetic_.add(context.rowSum, static_cast<double>(value));
        if (worker.localTileMode) {
            std::copy(context.laneValues.begin(), context.laneValues.end(),
                      context.residentValues.begin() + context.chunkBegin);
            advanceTensorRowChunk(key, contextIndex);
        } else {
            issueTensorLocalWrite(key, contextIndex);
        }
        return;
    }
    if (kind == TensorRowEngineEventKind::OnlineMaxDone) {
        auto onlineIt = attentionOnlineContexts_.find(
            AttentionOnlineRowKey(worker.attentionJobId,
                worker.attentionOnlineHeadIndex, context.row));
        if (onlineIt == attentionOnlineContexts_.end()) {
            finishTensorWorker(key, false);
            return;
        }
        AttentionOnlineRowContext& online = onlineIt->second;
        if (!online.valid || online.jobId != worker.attentionJobId ||
            online.globalRow != context.row) {
            finishTensorWorker(key, false);
            return;
        }
        context.pendingMNew = std::max(
            online.m, static_cast<double>(context.rowMax));
        if (arithmetic_.fp16()) {
            context.onlineAlphaSubIssued = false;
            context.onlineAlphaSpecial = {};
            context.onlineAlphaReady = false;
            context.onlineRowSumReady = false;
            context.pendingAlpha = 1.0;
            if (workerAlu_ && attentionSoftmaxOverlap_)
                issueTensorOnlineAlpha(key, contextIndex);
            beginTensorRowStage(key,contextIndex,TensorRowEngineStage::ExpSum);
        }
        else scheduleTensorHardwareOperation(
            key, contextIndex, TensorRowEngineEventKind::OnlineExpDone);
        return;
    }
    if (kind == TensorRowEngineEventKind::OnlineExpDone) {
        AttentionOnlineRowContext& online = attentionOnlineContexts_.at(
            AttentionOnlineRowKey(worker.attentionJobId,
                worker.attentionOnlineHeadIndex, context.row));
        context.pendingAlpha = std::isinf(online.m) && online.m < 0.0
            ? 0.0 : arithmetic_.exp(arithmetic_.sub(online.m, context.pendingMNew));
        context.pendingBeta = arithmetic_.fp16() ? 1.0 : arithmetic_.exp(arithmetic_.sub(
            context.rowMax, context.pendingMNew));
        scheduleTensorHardwareOperation(
            key, contextIndex, TensorRowEngineEventKind::OnlineMulDone);
        return;
    }
    if (kind == TensorRowEngineEventKind::OnlineMulDone) {
        AttentionOnlineRowContext& online = attentionOnlineContexts_.at(
            AttentionOnlineRowKey(worker.attentionJobId,
                worker.attentionOnlineHeadIndex, context.row));
        context.pendingOldTerm = arithmetic_.mul(online.l, context.pendingAlpha);
        context.pendingTileTerm = arithmetic_.mul(context.rowSum, context.pendingBeta);
        scheduleTensorHardwareOperation(
            key, contextIndex, TensorRowEngineEventKind::OnlineAddDone);
        return;
    }
    if (kind == TensorRowEngineEventKind::OnlineAddDone) {
        AttentionOnlineRowContext& online = attentionOnlineContexts_.at(
            AttentionOnlineRowKey(worker.attentionJobId,
                worker.attentionOnlineHeadIndex, context.row));
        context.pendingLNew = arithmetic_.add(context.pendingOldTerm, context.pendingTileTerm);
        if (!(context.pendingLNew > 0.0) ||
            !std::isfinite(context.pendingLNew)) {
            finishTensorWorker(key, false);
            return;
        }
        numericTrace("state", std::vector<float>{context.rowMax,
            static_cast<float>(context.rowSum), static_cast<float>(context.pendingMNew),
            static_cast<float>(context.pendingLNew), static_cast<float>(context.pendingAlpha),
            static_cast<float>(context.pendingBeta)});
        online.m = context.pendingMNew;
        online.l = context.pendingLNew;
        if (worker.attentionKvTileIndex + 1 == worker.attentionNumKvTiles) {
            scheduleTensorHardwareOperation(
                key, contextIndex, TensorRowEngineEventKind::ReciprocalDone);
        } else {
            context.oldOutputScale = static_cast<float>(context.pendingAlpha);
            context.tileWeightScale = static_cast<float>(context.pendingBeta);
            beginTensorRowStage(key, contextIndex, TensorRowEngineStage::Normalize);
        }
        return;
    }
    if (kind == TensorRowEngineEventKind::ReciprocalDone) {
        if (worker.localTileMode) {
            const double normalization = arithmetic_.reciprocal(context.pendingLNew);
            context.oldOutputScale = static_cast<float>(
                arithmetic_.mul(context.pendingAlpha, normalization));
            context.tileWeightScale = static_cast<float>(
                arithmetic_.mul(context.pendingBeta, normalization));
        } else {
            context.invSum = static_cast<float>(arithmetic_.reciprocal(context.rowSum));
        }
        beginTensorRowStage(key, contextIndex, TensorRowEngineStage::Normalize);
        return;
    }
    if (context.laneValues.empty()) {
        finishTensorWorker(key, false);
        return;
    }
    if (stage == TensorRowEngineStage::ExpSum) {
        const bool overlapReduction = attentionReductionOverlap_ && workerAlu_ &&
            arithmetic_.fp16() && worker.localTileMode;
        if (overlapReduction && context.chunkReductionActive) {
            rowEngineSelfLink_->send(1, new TensorRowEngineEvent(
                std::get<1>(key), std::get<2>(key), contextIndex, stage, kind,
                localTag, generation));
            return;
        }
        for (float& value : context.laneValues) {
            value = arithmetic_.exp(arithmetic_.sub(value,
                arithmetic_.fp16() && worker.localTileMode ? context.pendingMNew : context.rowMax));
        }
        if (overlapReduction) {
            numericTrace("exp", context.laneValues);
            // Functional value only: publish the partial after every tree level
            // has completed on WorkerAlu. Reuse the resident exp payload in place.
            context.chunkReductionValue = arithmetic_.treeSum(context.laneValues);
            context.chunkReductionWidth = context.laneValues.size();
            context.chunkReductionActive = true;
            std::copy(context.laneValues.begin(), context.laneValues.end(),
                context.residentValues.begin() + context.chunkBegin);
            pumpTensorChunkReduction(key, contextIndex);
            advanceTensorRowChunk(key, contextIndex);
            return;
        }
        scheduleTensorHardwareOperation(
            key, contextIndex, TensorRowEngineEventKind::SumReductionDone);
        return;
    }
    for (float& value : context.laneValues) {
        value = arithmetic_.mul(value, context.invSum);
    }
    numericTrace("p", context.laneValues);
    numericTrace("scales", std::vector<float>{context.oldOutputScale, context.tileWeightScale});
    issueTensorLocalWrite(key, contextIndex);
}

void SFU::finishTensorWorker(const TensorWorkerKey& key, bool ok)
{
    auto workerIt = tensorWorkerOps_.find(key);
    if (workerIt == tensorWorkerOps_.end()) {
        return;
    }
    ControlTransportMessage completion = workerIt->second.dispatch;
    const bool localTileMode = workerIt->second.localTileMode;
    const bool finalAttentionTile = localTileMode &&
        workerIt->second.attentionKvTileIndex + 1 == workerIt->second.attentionNumKvTiles;
    const uint64_t attentionJobId = workerIt->second.attentionJobId;
    const uint32_t attentionHeadIndex =
        workerIt->second.attentionOnlineHeadIndex;
    const uint32_t attentionRowBegin = workerIt->second.dispatch.row;
    const uint32_t attentionRows = workerIt->second.dispatch.expectedRows;
    const AttentionTileResult attentionResult = workerIt->second.attentionResult;
    std::function<void(bool, const AttentionTileResult&)> callback =
        std::move(workerIt->second.localTileCallback);
    if (!ok && localTileMode) {
        uint32_t ownedContexts = 0;
        for (const auto& entry : attentionOnlineContexts_) {
            const AttentionOnlineRowContext& online = entry.second;
            if (online.valid && online.jobId == attentionJobId &&
                std::get<1>(entry.first) == attentionHeadIndex &&
                online.globalRow >= attentionRowBegin &&
                online.globalRow - attentionRowBegin < attentionRows) {
                ++ownedContexts;
            }
        }
        output_.output(
            "Attention SFU failure core=%" PRIu32 " kv_tile=%" PRIu32
            " rows_completed=%" PRIu32 " owned_contexts=%" PRIu32 "\n",
            coreId_, workerIt->second.attentionKvTileIndex,
            workerIt->second.rowsCompleted, ownedContexts);
    }
    if (attentionClusterEnable_ && localTileMode &&
        !attentionClusterSfuActivity_.leave(getCurrentSimCycle())) {
        output_.fatal(CALL_INFO, -1,
                      "Attention cluster SFU activity underflow/order violation\n");
    }
    tensorWorkerOps_.erase(workerIt);
    if (localTileMode) {
        if (finalAttentionTile) {
            for (auto online = attentionOnlineContexts_.begin();
                 online != attentionOnlineContexts_.end();) {
                if (online->second.jobId == attentionJobId &&
                    std::get<1>(online->first) == attentionHeadIndex &&
                    online->second.globalRow >= attentionRowBegin &&
                    online->second.globalRow - attentionRowBegin < attentionRows) {
                    online = attentionOnlineContexts_.erase(online);
                } else {
                    ++online;
                }
            }
        }
        callback(ok, attentionResult);
        if (!ok) {
            statRetryEvents_->addData(1);
        }
        return;
    }
    completion.kind = ControlTransportMessageKind::TensorRowComplete;
    completion.sendCycle = getCurrentSimCycle();
    completion.value = ok ? 1.0 : 0.0;
    if (!globalMem_->sendControlMessage(completion.ownerCore, completion)) {
        statRetryEvents_->addData(1);
    }
    if (!ok) {
        statRetryEvents_->addData(1);
    }
}

void SFU::handleTensorRowComplete(const ControlTransportMessage& message)
{
    const auto staleDrop = [this]() {
        statControlTransportStaleDropped_->addData(1);
        statRetryEvents_->addData(1);
    };
    auto it = pendingJobOps_.find(message.tag);
    if (it == pendingJobOps_.end() || message.ownerCore != coreId_ ||
        (message.value != 0.0 && message.value != 1.0) ||
        (it->second.desc.flags & SFU_JOB_FLAG_TENSOR_ROW_ENGINE) == 0) {
        staleDrop();
        return;
    }
    JobOpState& state = it->second;
    const uint32_t rowsPerBand = state.tensorParams.rows_per_band;
    if (state.status != SFUStatus::Pending || rowsPerBand == 0 ||
        message.jobId != state.desc.job_id || message.row >= state.desc.rows ||
        message.row % rowsPerBand != 0 || message.rowsPerBand != rowsPerBand ||
        message.expectedWorkers != state.desc.worker_cores ||
        message.expectedCols != state.desc.cols) {
        staleDrop();
        return;
    }
    const uint32_t band = message.row / rowsPerBand;
    const uint32_t expectedRows = std::min(rowsPerBand, state.desc.rows - message.row);
    if (band >= state.tensorCompletionSeen.size() ||
        message.workerSlot != band % state.desc.worker_cores ||
        message.expectedRows != expectedRows || state.tensorCompletionSeen[band] != 0) {
        staleDrop();
        return;
    }
    state.tensorCompletionSeen[band] = 1;
    statTensorCompletionReceivedTick_->addData(getCurrentSimCycle());
    if (message.value == 0.0) {
        state.status = SFUStatus::InvalidDescriptor;
        return;
    }
    state.tensorRowsCompleted += message.expectedRows;
    if (state.tensorRowsCompleted > state.desc.rows) {
        state.status = SFUStatus::InvalidDescriptor;
        return;
    }
    if (state.tensorRowsCompleted == state.desc.rows &&
        std::all_of(state.tensorCompletionSeen.begin(), state.tensorCompletionSeen.end(),
                    [](uint8_t seen) { return seen != 0; })) {
        state.tensorDmaComplete = true;
        finishTensorJobIfReady(&state);
    }
}

bool SFU::startTensorRowEngineJob(uint64_t tag)
{
    auto it = pendingJobOps_.find(tag);
    if (it == pendingJobOps_.end() || globalMem_ == nullptr) {
        return false;
    }
    JobOpState& state = it->second;
    const uint32_t rowsPerBand = state.tensorParams.rows_per_band;
    if (rowsPerBand == 0 || state.desc.worker_cores == 0 ||
        !explicitDistributedReductionEnabled() ||
        !globalMem_->controlNetworkAvailable()) {
        return false;
    }
    const uint32_t bands = static_cast<uint32_t>(ceilDiv(state.desc.rows, rowsPerBand));
    const uint32_t contextCount = std::min(rowsPerBand, rowEngineContexts_);
    const uint64_t rowBytes = static_cast<uint64_t>(state.desc.cols) * sizeof(float);
    const uint64_t scratchAddr = globalMem_->getBaseAddr() + 0x2000;
    if (bands > state.desc.worker_cores ||
        rowBytes * contextCount > rowEngineScratchpadBytes_ ||
        scratchAddr + rowBytes * contextCount >
            globalMem_->getBaseAddr() + globalMem_->getSize()) {
        return false;
    }
    state.tensorRowsCompleted = 0;
    state.tensorDmaComplete = false;
    state.tensorStarted = true;
    state.tensorCompletionSeen.assign(bands, 0);
    for (uint32_t band = 0; band < bands; ++band) {
        ControlTransportMessage dispatch = {};
        dispatch.kind = ControlTransportMessageKind::TensorRowDispatch;
        dispatch.jobId = state.desc.job_id;
        dispatch.tag = tag;
        dispatch.ownerCore = coreId_;
        dispatch.workerSlot = band % state.desc.worker_cores;
        dispatch.workerCore = dispatch.workerSlot;
        dispatch.row = band * rowsPerBand;
        dispatch.expectedWorkers = state.desc.worker_cores;
        dispatch.expectedRows = std::min(rowsPerBand, state.desc.rows - dispatch.row);
        dispatch.expectedCols = state.desc.cols;
        dispatch.sendCycle = getCurrentSimCycle();
        dispatch.inputAddr = state.desc.input0_addr;
        dispatch.outputAddr = state.desc.output_addr;
        dispatch.nodeStrideBytes = state.tensorParams.node_stride_bytes;
        dispatch.dataNodeMask = state.tensorParams.data_node_mask;
        dispatch.rowsPerBand = rowsPerBand;
        dispatch.value = state.attentionMode
            ? (state.attentionCausal ? -state.attentionScale : state.attentionScale)
            : 0.0;
        statTensorBandDispatchTick_->addData(getCurrentSimCycle());
        if (!globalMem_->sendControlMessage(dispatch.workerSlot, dispatch)) {
            return false;
        }
    }
    return true;
}

bool SFU::executeDistributedSoftmaxRowJob(JobOpState* state)
{
    if (state == nullptr || globalMem_ == nullptr) {
        return false;
    }
    if (explicitDistributedReductionEnabled() && !globalMem_->controlNetworkAvailable()) {
        return false;
    }

    const SFUJobDesc& desc = state->desc;
    state->workerSlot = desc.reserved0;
    state->colBegin = workerColumnBegin(desc.cols, state->workerSlot, desc.worker_cores);
    state->colEnd = workerColumnEnd(desc.cols, state->workerSlot, desc.worker_cores);
    const uint32_t localCols = state->colEnd - state->colBegin;
    if (localCols == 0) {
        return false;
    }

    state->localMax.assign(desc.rows, -std::numeric_limits<double>::infinity());
    state->maxResponseSeen.assign(desc.rows, 0);
    state->sumResponseSeen.assign(desc.rows, 0);
    for (uint32_t col = state->colBegin; col < state->colEnd; col += desc.chunk_elems) {
        const uint32_t chunkEnd = std::min(state->colEnd, col + desc.chunk_elems);
        for (uint32_t row = 0; row < desc.rows; ++row) {
            std::vector<float> chunk;
            if (!readDistributedSoftmaxJobChunk(globalMem_,
                                                 desc.input0_addr,
                                                 desc.rows,
                                                 localCols,
                                                 row,
                                                 col - state->colBegin,
                                                 chunkEnd - state->colBegin,
                                                 &chunk)) {
                return false;
            }
            statJobSoftmaxMaxChunks_->addData(1);
            for (float value : chunk) {
                state->localMax[row] =
                    std::max(state->localMax[row], arithmetic_.round(static_cast<double>(value)));
            }
        }
    }

    for (uint32_t row = 0; row < desc.rows; ++row) {
        DistributedReducerResult result = DistributedReducerResult::Invalid;
        if (explicitDistributedReductionEnabled()) {
            ControlTransportMessage message;
            message.kind = ControlTransportMessageKind::MaxRequest;
            message.jobId = desc.job_id;
            message.tag = state->tag;
            message.ownerCore = desc.owner_core;
            message.workerSlot = state->workerSlot;
            message.row = row;
            message.expectedWorkers = desc.worker_cores;
            message.expectedRows = desc.rows;
            message.expectedCols = desc.cols;
            message.value = state->localMax[row];
            if (!globalMem_->sendControlMessage(desc.owner_core, message)) {
                abortDistributedSoftmaxJob(state);
                return false;
            }
            recordDistributedReductionRequest(true);
            result = DistributedReducerResult::Accepted;
        } else {
            result = submitDistributedSoftmaxMax(desc.job_id,
                                                 state->tag,
                                                 desc.owner_core,
                                                 row,
                                                 state->workerSlot,
                                                 desc.worker_cores,
                                                 desc.rows,
                                                 desc.cols,
                                                 state->localMax[row], arithmetic_);
        }
        if (result == DistributedReducerResult::Aborted) {
            observeDistributedSoftmaxJobAbort(state);
            return false;
        }
        if (result != DistributedReducerResult::Accepted) {
            return false;
        }
        if (!explicitDistributedReductionEnabled()) {
            recordDistributedReductionRequest(true);
        }
    }
    statPartialSubmits_->addData(desc.rows);
    state->processedElems = static_cast<uint64_t>(desc.rows) * localCols;
    state->stage = SoftmaxJobStage::MaxSubmitted;
    state->status = SFUStatus::Pending;
    return true;
}

bool SFU::advanceDistributedSoftmaxJob(JobOpState* state)
{
    if (state == nullptr || globalMem_ == nullptr) {
        return false;
    }

    const SFUJobDesc& desc = state->desc;
    const uint32_t localCols = state->colEnd - state->colBegin;
    if (state->stage == SoftmaxJobStage::MaxSubmitted) {
        std::vector<double> globalMax(desc.rows, 0.0);
        if (explicitDistributedReductionEnabled()) {
            std::vector<DistributedReductionResponseInboxKey> responseKeys;
            responseKeys.reserve(desc.rows);
            for (uint32_t row = 0; row < desc.rows; ++row) {
                if (distributedSoftmaxRowAborted(distributedSoftmaxReducerKey(
                        desc.job_id, state->tag, desc.owner_core, row))) {
                    observeDistributedSoftmaxJobAbort(state);
                    return false;
                }
                const DistributedReductionResponseInboxKey key(
                    desc.job_id,
                    state->tag,
                    desc.owner_core,
                    row,
                    state->workerSlot,
                    ControlTransportMessageKind::MaxResponse);
                if (distributedReductionResponseInbox_.find(key) ==
                    distributedReductionResponseInbox_.end()) {
                    return true;
                }
                responseKeys.push_back(key);
            }
            for (uint32_t row = 0; row < desc.rows; ++row) {
                auto response = distributedReductionResponseInbox_.find(responseKeys[row]);
                globalMax[row] = response->second.value;
                distributedReductionResponseInbox_.erase(response);
                state->maxResponseSeen[row] = 1;
            }
        } else {
            for (uint32_t row = 0; row < desc.rows; ++row) {
                double reducedMax = 0.0;
                const auto result = distributedSoftmaxMaxReady(desc.job_id,
                                                               state->tag,
                                                               desc.owner_core,
                                                               row,
                                                               state->workerSlot,
                                                               &reducedMax);
                if (result == DistributedReducerResult::Pending) {
                    return true;
                }
                if (result == DistributedReducerResult::Aborted) {
                    observeDistributedSoftmaxJobAbort(state);
                    return false;
                }
                if (result != DistributedReducerResult::Ready) {
                    return false;
                }
                globalMax[row] = reducedMax;
                if (row < state->maxResponseSeen.size() && state->maxResponseSeen[row] == 0) {
                    recordDistributedReductionResponse(true);
                    state->maxResponseSeen[row] = 1;
                }
            }
        }

        state->localSum.assign(desc.rows, 0.0);
        for (uint32_t col = state->colBegin; col < state->colEnd; col += desc.chunk_elems) {
            const uint32_t chunkEnd = std::min(state->colEnd, col + desc.chunk_elems);
            for (uint32_t row = 0; row < desc.rows; ++row) {
                std::vector<float> chunk;
                if (!readDistributedSoftmaxJobChunk(globalMem_,
                                                     desc.input0_addr,
                                                     desc.rows,
                                                     localCols,
                                                     row,
                                                     col - state->colBegin,
                                                     chunkEnd - state->colBegin,
                                                     &chunk)) {
                    return false;
                }
                for (float& value : chunk) {
                    const double expValue =
                        arithmetic_.exp(arithmetic_.sub(static_cast<double>(value), globalMax[row]));
                    value = static_cast<float>(expValue);
                    state->localSum[row] = arithmetic_.add(state->localSum[row], expValue);
                }
                if (!writeDistributedSoftmaxJobChunk(globalMem_,
                                                      desc.output_addr,
                                                      desc.rows,
                                                      localCols,
                                                      row,
                                                      col - state->colBegin,
                                                      chunk)) {
                    return false;
                }
                statJobSoftmaxSumChunks_->addData(1);
            }
        }
        for (uint32_t row = 0; row < desc.rows; ++row) {
            DistributedReducerResult result = DistributedReducerResult::Invalid;
            if (explicitDistributedReductionEnabled()) {
                ControlTransportMessage message;
                message.kind = ControlTransportMessageKind::SumRequest;
                message.jobId = desc.job_id;
                message.tag = state->tag;
                message.ownerCore = desc.owner_core;
                message.workerSlot = state->workerSlot;
                message.row = row;
                message.expectedWorkers = desc.worker_cores;
                message.expectedRows = desc.rows;
                message.expectedCols = desc.cols;
                message.value = state->localSum[row];
                if (!globalMem_->sendControlMessage(desc.owner_core, message)) {
                    abortDistributedSoftmaxJob(state);
                    return false;
                }
                recordDistributedReductionRequest(false);
                result = DistributedReducerResult::Accepted;
            } else {
                result = submitDistributedSoftmaxSum(desc.job_id,
                                                     state->tag,
                                                     desc.owner_core,
                                                     row,
                                                     state->workerSlot,
                                                     desc.worker_cores,
                                                     desc.rows,
                                                     desc.cols,
                                                     state->localSum[row], arithmetic_);
            }
            if (result == DistributedReducerResult::Aborted) {
                observeDistributedSoftmaxJobAbort(state);
                return false;
            }
            if (result != DistributedReducerResult::Accepted) {
                return false;
            }
            if (!explicitDistributedReductionEnabled()) {
                recordDistributedReductionRequest(false);
            }
        }
        statPartialSubmits_->addData(desc.rows);
        state->stage = SoftmaxJobStage::SumSubmitted;
        return true;
    }

    if (state->stage == SoftmaxJobStage::SumSubmitted) {
        std::vector<double> globalSum(desc.rows, 0.0);
        if (explicitDistributedReductionEnabled()) {
            std::vector<DistributedReductionResponseInboxKey> responseKeys;
            responseKeys.reserve(desc.rows);
            for (uint32_t row = 0; row < desc.rows; ++row) {
                if (distributedSoftmaxRowAborted(distributedSoftmaxReducerKey(
                        desc.job_id, state->tag, desc.owner_core, row))) {
                    observeDistributedSoftmaxJobAbort(state);
                    return false;
                }
                const DistributedReductionResponseInboxKey key(
                    desc.job_id,
                    state->tag,
                    desc.owner_core,
                    row,
                    state->workerSlot,
                    ControlTransportMessageKind::SumResponse);
                if (distributedReductionResponseInbox_.find(key) ==
                    distributedReductionResponseInbox_.end()) {
                    return true;
                }
                responseKeys.push_back(key);
            }
            for (uint32_t row = 0; row < desc.rows; ++row) {
                auto response = distributedReductionResponseInbox_.find(responseKeys[row]);
                globalSum[row] = response->second.value;
                distributedReductionResponseInbox_.erase(response);
                state->sumResponseSeen[row] = 1;
                if (globalSum[row] == 0.0) {
                    return false;
                }
            }
        } else {
            for (uint32_t row = 0; row < desc.rows; ++row) {
                double reducedSum = 0.0;
                const auto result = distributedSoftmaxSumReady(desc.job_id,
                                                               state->tag,
                                                               desc.owner_core,
                                                               row,
                                                               state->workerSlot,
                                                               &reducedSum);
                if (result == DistributedReducerResult::Pending) {
                    return true;
                }
                if (result == DistributedReducerResult::Aborted) {
                    observeDistributedSoftmaxJobAbort(state);
                    return false;
                }
                if (result != DistributedReducerResult::Ready) {
                    return false;
                }
                globalSum[row] = reducedSum;
                if (row < state->sumResponseSeen.size() && state->sumResponseSeen[row] == 0) {
                    recordDistributedReductionResponse(false);
                    state->sumResponseSeen[row] = 1;
                }
                if (globalSum[row] == 0.0) {
                    return false;
                }
            }
        }

        for (uint32_t col = state->colBegin; col < state->colEnd; col += desc.chunk_elems) {
            const uint32_t chunkEnd = std::min(state->colEnd, col + desc.chunk_elems);
            for (uint32_t row = 0; row < desc.rows; ++row) {
                std::vector<float> chunk;
                if (!readDistributedSoftmaxJobChunk(globalMem_,
                                                     desc.output_addr,
                                                     desc.rows,
                                                     localCols,
                                                     row,
                                                     col - state->colBegin,
                                                     chunkEnd - state->colBegin,
                                                     &chunk)) {
                    return false;
                }
                const float invSum = static_cast<float>(arithmetic_.reciprocal(globalSum[row]));
                for (float& value : chunk) {
                    value = arithmetic_.mul(value, invSum);
                }
                if (!writeDistributedSoftmaxJobChunk(globalMem_,
                                                      desc.output_addr,
                                                      desc.rows,
                                                      localCols,
                                                      row,
                                                      col - state->colBegin,
                                                      chunk)) {
                    return false;
                }
                statJobSoftmaxNormChunks_->addData(1);
            }
        }
        for (uint32_t row = 0; row < desc.rows; ++row) {
            const auto result = markDistributedSoftmaxNormalized(desc.job_id,
                                                                 state->tag,
                                                                 desc.owner_core,
                                                                 row,
                                                                 state->workerSlot,
                                                                 desc.worker_cores,
                                                                 desc.rows,
                                                                 desc.cols);
            if (result == DistributedReducerResult::Aborted) {
                observeDistributedSoftmaxJobAbort(state);
                return false;
            }
            if (result != DistributedReducerResult::Accepted) {
                return false;
            }
            statSoftmaxRows_->addData(1);
        }
        statPartialDone_->addData(desc.rows);
        state->stage = SoftmaxJobStage::Complete;
        state->status = SFUStatus::Success;
        return true;
    }

    return state->stage == SoftmaxJobStage::Complete;
}

void SFU::abortDistributedSoftmaxJob(JobOpState* state)
{
    if (state == nullptr ||
        (state->desc.flags & SFU_JOB_FLAG_DISTRIBUTED_COLUMNS) == 0) {
        return;
    }
    clearDistributedReductionResponseInbox(*state);
    if (state->distributedAbortObserved ||
        state->desc.worker_cores == 0 || state->desc.reserved0 >= state->desc.worker_cores) {
        return;
    }
    auto& rows = distributedSoftmaxReducerRows();
    const auto existingKeys = collectDistributedSoftmaxJobKeys(state->desc.job_id,
                                                               state->tag,
                                                               state->desc.owner_core);
    for (const auto& key : existingKeys) {
        auto it = rows.find(key);
        if (it == rows.end()) {
            continue;
        }
        it->second.aborted = true;
        markDistributedSoftmaxRowAborted(key);
        clearDistributedReductionResponseFanout(key);
        if (state->desc.reserved0 < it->second.expectedWorkers) {
            (void)observeDistributedSoftmaxAbort(key, &it->second, state->desc.reserved0);
        }
    }
    for (uint32_t row = 0; row < state->desc.rows; ++row) {
        const auto key = distributedSoftmaxReducerKey(state->desc.job_id,
                                                      state->tag,
                                                      state->desc.owner_core,
                                                      row);
        if (std::find(existingKeys.begin(), existingKeys.end(), key) != existingKeys.end()) {
            continue;
        }
        abortDistributedSoftmaxRow(state->desc.job_id,
                                   state->tag,
                                   state->desc.owner_core,
                                   row,
                                   state->desc.reserved0,
                                   state->desc.worker_cores,
                                   state->desc.rows,
                                   state->desc.cols);
    }
}

void SFU::clearDistributedReductionResponseInbox(const JobOpState& state)
{
    for (auto it = distributedReductionResponseInbox_.begin();
         it != distributedReductionResponseInbox_.end();) {
        const DistributedReductionResponseInboxKey& key = it->first;
        if (std::get<0>(key) == state.desc.job_id && std::get<1>(key) == state.tag &&
            std::get<2>(key) == state.desc.owner_core) {
            it = distributedReductionResponseInbox_.erase(it);
        } else {
            ++it;
        }
    }
}

void SFU::observeDistributedSoftmaxJobAbort(JobOpState* state)
{
    if (state == nullptr || state->distributedAbortObserved ||
        (state->desc.flags & SFU_JOB_FLAG_DISTRIBUTED_COLUMNS) == 0) {
        return;
    }
    auto& rows = distributedSoftmaxReducerRows();
    const auto keys = collectDistributedSoftmaxJobKeys(state->desc.job_id,
                                                       state->tag,
                                                       state->desc.owner_core);
    for (const auto& key : keys) {
        auto it = rows.find(key);
        if (it != rows.end() && it->second.aborted) {
            (void)observeDistributedSoftmaxAbort(key, &it->second, state->desc.reserved0);
        }
    }
    state->distributedAbortObserved = true;
}

bool SFU::readSoftmaxDescriptor(uint64_t descAddr, SFUSoftmaxTileDesc* desc)
{
    if (globalMem_ == nullptr || desc == nullptr || descAddr == 0) {
        return false;
    }

    std::vector<uint8_t> raw;
    globalMem_->rd_from_globalmem(descAddr, sizeof(SFUSoftmaxTileDesc), raw);
    if (raw.size() != sizeof(SFUSoftmaxTileDesc)) {
        return false;
    }

    std::memcpy(desc, raw.data(), sizeof(SFUSoftmaxTileDesc));
    return true;
}

SFUStatus SFU::validateSoftmaxDescriptor(const SFUSoftmaxTileDesc& desc) const
{
    if (desc.elem_bytes != 2 && desc.elem_bytes != sizeof(float)) {
        return SFUStatus::UnsupportedElemBytes;
    }
    if (desc.local_input_gm_addr == 0 || desc.local_output_gm_addr == 0 ||
        desc.global_m == 0 || desc.global_n == 0 ||
        desc.block_m == 0 || desc.block_n == 0 ||
        desc.valid_m == 0 || desc.valid_n == 0 ||
        desc.n_tiles_per_row == 0 ||
        desc.valid_m > desc.block_m || desc.valid_n > desc.block_n) {
        return SFUStatus::InvalidShape;
    }

    const uint64_t firstRow = static_cast<uint64_t>(desc.m_tile) * desc.block_m;
    const uint64_t firstCol = static_cast<uint64_t>(desc.n_tile) * desc.block_n;
    if (firstRow + desc.valid_m > desc.global_m || firstCol + desc.valid_n > desc.global_n) {
        return SFUStatus::InvalidShape;
    }
    return SFUStatus::Success;
}

bool SFU::readInputTile(const SFUSoftmaxTileDesc& desc, std::vector<float>* values)
{
    if (globalMem_ == nullptr || values == nullptr) {
        return false;
    }

    const size_t elemCount = static_cast<size_t>(desc.block_m) * desc.block_n;
    const size_t byteCount = elemCount * desc.elem_bytes;
    std::vector<uint8_t> raw;
    globalMem_->rd_from_globalmem(desc.local_input_gm_addr, byteCount, raw);
    if (raw.size() != byteCount) {
        return false;
    }

    values->assign(elemCount, 0.0f);
    for (size_t i = 0; i < elemCount; ++i) {
        float value = 0.0f;
        if (desc.elem_bytes == 2) {
            uint16_t bits = 0;
            std::memcpy(&bits, raw.data() + i * 2, sizeof(bits));
            value = golem_fp16_to_float(bits);
        } else {
            std::memcpy(&value, raw.data() + i * sizeof(float), sizeof(float));
        }
        (*values)[i] = value;
    }
    return true;
}

void SFU::computeTileStats(SoftmaxOpState* state)
{
    if (state == nullptr) {
        return;
    }

    const SFUSoftmaxTileDesc& desc = state->desc;
    state->rowStats.clear();
    state->rowStats.reserve(desc.valid_m);
    for (uint32_t row = 0; row < desc.valid_m; ++row) {
        double tile_m = -std::numeric_limits<double>::infinity();
        for (uint32_t col = 0; col < desc.valid_n; ++col) {
            const size_t idx = tilePackedIndex(desc, row, col);
            tile_m = std::max(tile_m, arithmetic_.round(static_cast<double>(state->inputTile[idx])));
        }

        double tile_l = 0.0;
        for (uint32_t col = 0; col < desc.valid_n; ++col) {
            const size_t idx = tilePackedIndex(desc, row, col);
            tile_l = arithmetic_.add(tile_l, arithmetic_.exp(arithmetic_.sub(
                static_cast<double>(state->inputTile[idx]), tile_m)));
        }

        state->rowStats.push_back(SFUTileRowStats{
            static_cast<uint32_t>(desc.m_tile * desc.block_m + row),
            tile_m,
            tile_l,
        });
        statSoftmaxRows_->addData(1);
    }
}

bool SFU::mergeTileStats(SoftmaxOpState* state)
{
    if (state == nullptr) {
        return false;
    }

    bool allReady = true;
    auto& rows = softmaxReducerRows();
    for (const auto& row : state->rowStats) {
        const SoftmaxReducerKey key(state->desc.job_id, row.global_row);
        auto& rowState = rows[key];
        if (rowState.n_tiles_expected == 0) {
            rowState.n_tiles_expected = state->desc.n_tiles_per_row;
        }

        const double m_new = std::max(rowState.m_acc, row.tile_m);
        const double l_new = arithmetic_.add(
            arithmetic_.mul(rowState.l_acc, arithmetic_.exp(arithmetic_.sub(rowState.m_acc, m_new))),
            arithmetic_.mul(row.tile_l, arithmetic_.exp(arithmetic_.sub(row.tile_m, m_new))));
        rowState.m_acc = m_new;
        rowState.l_acc = l_new;
        rowState.partials_seen += 1;
        rowState.ready = rowState.partials_seen >= rowState.n_tiles_expected;
        allReady = allReady && rowState.ready;
    }
    return allReady;
}

bool SFU::tileGlobalStatsReady(const SoftmaxOpState& state) const
{
    const auto& rows = softmaxReducerRows();
    for (const auto& row : state.rowStats) {
        const SoftmaxReducerKey key(state.desc.job_id, row.global_row);
        auto it = rows.find(key);
        if (it == rows.end() || !it->second.ready) {
            return false;
        }
    }
    return true;
}

bool SFU::normalizeTile(SoftmaxOpState* state)
{
    if (state == nullptr || globalMem_ == nullptr) {
        return false;
    }

    const SFUSoftmaxTileDesc& desc = state->desc;
    const size_t elemCount = static_cast<size_t>(desc.block_m) * desc.block_n;
    std::vector<float> outputTile(elemCount, 0.0f);

    auto& rows = softmaxReducerRows();
    for (uint32_t row = 0; row < desc.block_m; ++row) {
        const uint32_t globalRow = static_cast<uint32_t>(desc.m_tile * desc.block_m + row);
        const SoftmaxReducerKey key(desc.job_id, globalRow);
        auto rowIt = rows.find(key);
        if (row < desc.valid_m && (rowIt == rows.end() || !rowIt->second.ready || rowIt->second.l_acc == 0.0)) {
            return false;
        }

        for (uint32_t col = 0; col < desc.block_n; ++col) {
            if (row < desc.valid_m && col < desc.valid_n) {
                const auto& rowState = rowIt->second;
                const size_t idx = tilePackedIndex(desc, row, col);
                const double normalized =
                    arithmetic_.div(arithmetic_.exp(arithmetic_.sub(
                        static_cast<double>(state->inputTile[idx]), rowState.m_acc)), rowState.l_acc);
                outputTile[idx] = static_cast<float>(normalized);
            }
        }
    }

    std::vector<uint8_t> out;
    out.reserve(elemCount * desc.elem_bytes);
    for (const float value : outputTile) {
        if (desc.elem_bytes == 2) {
            const uint16_t bits = golem_float_to_fp16(value);
            appendBytes(out, bits);
        } else {
            appendBytes(out, value);
        }
    }
    globalMem_->wr_to_globalmem(desc.local_output_gm_addr, out.size(), out);

    for (const auto& row : state->rowStats) {
        const SoftmaxReducerKey key(desc.job_id, row.global_row);
        auto it = rows.find(key);
        if (it != rows.end()) {
            it->second.normalizes_done += 1;
            if (it->second.normalizes_done >= it->second.n_tiles_expected) {
                rows.erase(it);
            }
        }
    }
    return true;
}

void SFU::bindGlobalMemory(GlobalMemoryAPI* globalMem)
{
    globalMem_ = globalMem;
}

void SFU::setCoreInfo(uint32_t coreId, uint32_t activeWorkerCores)
{
    coreId_ = coreId;
    activeWorkerCores_ = activeWorkerCores == 0 ? 1 : activeWorkerCores;
}

void SFU::receiveControlMessage(const ControlTransportMessage& message)
{
    handleControlTransportMessage(message);
}

} // namespace Golem
} // namespace SST
