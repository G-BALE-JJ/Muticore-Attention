// Copyright 2009-2025 NTESS. Under the terms
// of Contract DE-NA0003525 with NTESS, the U.S.
// Government retains certain rights in this software.

#ifndef _H_XTILEMC_ISA
#define _H_XTILEMC_ISA

#include <sst/elements/golem/isa/precision.h>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace XTileMC {

constexpr uint8_t kOpcodeCustom0 = 0x0b;
constexpr uint8_t kFunct3Submit = 0x7;
constexpr uint8_t kFunct3Wait = 0x3;
constexpr uint8_t kFunc7Submit = 0x15;
constexpr uint8_t kFunc7Wait = 0x16;

constexpr uint32_t kDescriptorMagic = 0x31434d54u; // "TMC1" in little endian.
constexpr uint16_t kAbiMajor = 0;
constexpr uint16_t kAbiMinor = 1;
constexpr uint32_t kDescriptorAlignment = 8;
constexpr uint32_t kMaxDescriptorBytes = 4096;

enum class Status : uint32_t {
    Success = 0,
    InvalidDescriptor = 1,
    Unsupported = 2,
    QueueFull = 3,
    BadToken = 4,
    ExecutionFault = 5,
};

// Every v0.1 descriptor starts with this fixed wire header. The versioned
// payload immediately follows it and is selected by abi_major/abi_minor.
struct alignas(8) DescriptorHeaderV01 {
    uint32_t magic = kDescriptorMagic;
    uint16_t abi_major = kAbiMajor;
    uint16_t abi_minor = kAbiMinor;
    uint32_t header_bytes = sizeof(DescriptorHeaderV01);
    uint32_t payload_bytes = 0;
    uint32_t flags = 0;
    uint32_t reserved = 0;
};

// v0.1 payload for the current TileMC worker-window executor. Offsets are
// asserted below because this structure is an ISA-visible memory contract.
struct alignas(8) WorkerDescriptorV01 {
    uint32_t worker_slot = 0;
    uint32_t task_count = 0;
    uint32_t active_worker_cores = 0;
    uint32_t total_groups = 0;
    uint32_t data_memory_node_count = 0;
    uint32_t reserved0 = 0;
    uint64_t mem_node_size = 0;
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;
    uint32_t hw_input_size = 0;
    uint32_t hw_output_size = 0;
    uint32_t block_m = 0;
    uint32_t block_n = 0;
    uint32_t block_k = 0;
    uint32_t elem_bytes = 0;
    uint64_t mat_stride_bytes = 0;
    uint64_t vec_stride_bytes = 0;
    uint64_t off_gemm_mat_base = 0;
    uint64_t off_gemm_vec_base = 0;
    uint64_t off_gemm_out_base = 0;
    uint64_t local_mat_ping_gm_addr = 0;
    uint64_t local_mat_pong_gm_addr = 0;
    uint64_t local_mat_slot2_gm_addr = 0;
    uint64_t local_mat_slot3_gm_addr = 0;
    uint64_t local_vec_ping_gm_addr = 0;
    uint64_t local_vec_pong_gm_addr = 0;
    uint64_t local_vec_slot2_gm_addr = 0;
    uint64_t local_vec_slot3_gm_addr = 0;
    uint64_t local_mat_slot_stride_bytes = 0;
    uint64_t local_vec_slot_stride_bytes = 0;
    uint32_t local_slot_count = 2;
    uint32_t reserved1 = 0;
    uint64_t local_accum_gm_addr = 0;
    uint64_t local_out_gm_addr = 0;
    uint64_t finished_mailbox_addr = 0;
    uint32_t a_reuse_n_tiles = 1;
    uint32_t n_group_count = 0;
    uint32_t b_reuse_m_tiles = 1;
    uint32_t m_group_count = 0;
    uint32_t data_node_map_mode = 0;
    uint64_t descriptor_start_cycle = 0;
};

struct alignas(8) TaskDescriptorV01 {
    DescriptorHeaderV01 header;
    WorkerDescriptorV01 payload;
};

struct alignas(8) WorkerDescriptorV02 {
    WorkerDescriptorV01 worker;
    PrecisionSpecV02 precision;
};
struct alignas(8) TaskDescriptorV02 {
    DescriptorHeaderV01 header;
    WorkerDescriptorV02 payload;
};
static_assert(sizeof(WorkerDescriptorV02) == 288, "v0.2 worker size changed");
static_assert(sizeof(TaskDescriptorV02) == 312, "v0.2 descriptor size changed");
static_assert(offsetof(WorkerDescriptorV02, precision) == 256, "v0.2 precision offset changed");
static_assert(offsetof(TaskDescriptorV02, payload) == 24, "v0.2 payload offset changed");
static_assert(std::is_trivially_copyable<TaskDescriptorV02>::value, "v0.2 wire copy must be stable");

static_assert(std::is_standard_layout<DescriptorHeaderV01>::value,
              "XTileMC descriptor header must have a stable layout");
static_assert(sizeof(DescriptorHeaderV01) == 24,
              "XTileMC v0.1 descriptor header size changed");
static_assert(offsetof(DescriptorHeaderV01, payload_bytes) == 12,
              "XTileMC v0.1 descriptor header layout changed");
static_assert(std::is_standard_layout<WorkerDescriptorV01>::value,
              "XTileMC worker descriptor must have a stable layout");
static_assert(std::is_trivially_copyable<WorkerDescriptorV01>::value,
              "XTileMC worker descriptor must be copied as wire bytes");
static_assert(sizeof(WorkerDescriptorV01) == 256,
              "XTileMC v0.1 worker descriptor size changed");
static_assert(offsetof(WorkerDescriptorV01, mem_node_size) == 24,
              "XTileMC v0.1 worker descriptor layout changed");
static_assert(offsetof(WorkerDescriptorV01, mat_stride_bytes) == 72,
              "XTileMC v0.1 worker descriptor layout changed");
static_assert(offsetof(WorkerDescriptorV01, local_accum_gm_addr) == 200,
              "XTileMC v0.1 worker descriptor layout changed");
static_assert(offsetof(WorkerDescriptorV01, descriptor_start_cycle) == 248,
              "XTileMC v0.1 worker descriptor layout changed");
static_assert(std::is_trivially_copyable<TaskDescriptorV01>::value,
              "XTileMC descriptor must be copied as wire bytes");
static_assert(sizeof(TaskDescriptorV01) == 280,
              "XTileMC v0.1 task descriptor size changed");
static_assert(offsetof(TaskDescriptorV01, payload) == 24,
              "XTileMC v0.1 task descriptor layout changed");

constexpr uint32_t descriptorBytes(uint32_t payload_bytes) {
    return static_cast<uint32_t>(sizeof(DescriptorHeaderV01)) + payload_bytes;
}

constexpr Status validateDescriptor(
    const DescriptorHeaderV01& header,
    uint64_t submitted_bytes,
    uint32_t expected_payload_bytes) {
    if (header.magic != kDescriptorMagic ||
        header.header_bytes != sizeof(DescriptorHeaderV01) ||
        header.reserved != 0 ||
        header.payload_bytes != expected_payload_bytes) {
        return Status::InvalidDescriptor;
    }
    if (header.abi_major != kAbiMajor || header.abi_minor != kAbiMinor ||
        header.flags != 0) {
        return Status::Unsupported;
    }
    const uint64_t descriptor_bytes = static_cast<uint64_t>(header.header_bytes) +
                                      static_cast<uint64_t>(header.payload_bytes);
    if (descriptor_bytes != submitted_bytes || descriptor_bytes > kMaxDescriptorBytes) {
        return Status::InvalidDescriptor;
    }
    return Status::Success;
}

// Separate validation keeps the v0.1 guest instruction path unchanged.
constexpr Status validateDescriptorV02(
    const DescriptorHeaderV01& header,
    uint64_t submitted_bytes,
    uint32_t expected_payload_bytes) {
    if (header.magic != kDescriptorMagic ||
        header.header_bytes != sizeof(DescriptorHeaderV01) ||
        header.reserved != 0 ||
        header.payload_bytes != expected_payload_bytes) {
        return Status::InvalidDescriptor;
    }
    if (header.abi_major != kAbiMajor || header.abi_minor != 2 ||
        header.flags != 0) {
        return Status::Unsupported;
    }
    const uint64_t descriptor_bytes = static_cast<uint64_t>(header.header_bytes) +
                                      static_cast<uint64_t>(header.payload_bytes);
    if (descriptor_bytes != submitted_bytes || descriptor_bytes > kMaxDescriptorBytes) {
        return Status::InvalidDescriptor;
    }
    return Status::Success;
}

// tm.submit returns a positive token or a negated Status value.
constexpr int64_t submitError(Status status) {
    return -static_cast<int64_t>(status);
}

constexpr bool submitSucceeded(int64_t result) {
    return result > 0;
}

constexpr Status submitStatus(int64_t result) {
    return result > 0 ? Status::Success
                      : (result < 0 ? static_cast<Status>(-result)
                                    : Status::ExecutionFault);
}

} // namespace XTileMC

#endif
