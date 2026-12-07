// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cerrno>
#include <cinttypes>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <fcntl.h>
#include <linux/idxd.h>
#include <memory>
#include <mutex>
#include <optional>
#include <pthread.h>
#include <stdexcept>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <unordered_set>
#include <vector>
#include <x86intrin.h>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "gdrdrv_xproc.h"

namespace py = pybind11;

namespace {

constexpr int kDsaPriorityP0 = 0;
constexpr int kDsaPriorityP1 = 1;
constexpr int kDsaPriorityP2 = 2;
constexpr int kDsaPriorityP3 = 3;
constexpr int kDsaNumPriorities = 4;

constexpr uint64_t kGpuPageShift = 16;
constexpr uint64_t kGpuPageSize = 1ULL << kGpuPageShift;
constexpr uint64_t kGpuPageMask = ~(kGpuPageSize - 1);
constexpr size_t kDsaPortalSize = 0x1000;
constexpr size_t kDsaBatchDepth = 2;
constexpr uint64_t kDsaAlignMask = 7ULL;
constexpr int64_t kDsaCompletionTimeoutNs = 10LL * 1000 * 1000 * 1000;
constexpr unsigned int kDsaTimeoutPollInterval = 4096u;
constexpr unsigned int kEnqcmdMaxRetries = 1000000u;

[[noreturn]] void fatal_abort(const char* file, int line, const char* fmt, ...) {
    std::fprintf(stderr, "[lmcache_layerwise._dsa FATAL] %s:%d: ", file, line);
    va_list args;
    va_start(args, fmt);
    std::vfprintf(stderr, fmt, args);
    va_end(args);
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
    std::abort();
}

#define DSA_XPROC_CHECK(cond, fmt, ...)                                      \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fatal_abort(__FILE__, __LINE__, fmt, ##__VA_ARGS__);             \
        }                                                                    \
    } while (0)

enum class BaseKind : int {
    kPerLayer = 0,
    kPerPlaneLayer = 1,
};

struct BlockAddressing {
    BaseKind base_kind = BaseKind::kPerLayer;
    uint64_t kv_stride = 0;
    uint64_t block_stride = 0;
    uint64_t block_bytes = 0;
};

// Format integers match LMCache csrc/engine_kv_format.h EngineKVFormat.
bool resolve_dsa_block_addressing(
    int engine_kv_format,
    int kv_size,
    int num_blocks,
    int block_size,
    int num_heads,
    int head_size,
    int element_size,
    int block_stride_elems,
    BlockAddressing& out) {
    if (kv_size <= 0 || num_blocks <= 0 || block_size <= 0 || num_heads <= 0 ||
        head_size <= 0 || element_size <= 0 || block_stride_elems < 0) {
        return false;
    }
    const uint64_t elem = static_cast<uint64_t>(element_size);
    const uint64_t tight = static_cast<uint64_t>(block_size) *
                           static_cast<uint64_t>(num_heads) *
                           static_cast<uint64_t>(head_size) * elem;
    const uint64_t blk = block_stride_elems > 0
                             ? static_cast<uint64_t>(block_stride_elems) * elem
                             : tight;
    const uint64_t kv = static_cast<uint64_t>(kv_size);
    const uint64_t nb = static_cast<uint64_t>(num_blocks);

    switch (engine_kv_format) {
        case 1:  // NL_X_TWO_NB_BS_NH_HS
            out = {BaseKind::kPerLayer, nb * blk, blk, tight};
            return true;
        case 2:  // NL_X_NB_TWO_BS_NH_HS
            out = {BaseKind::kPerLayer, blk, kv * blk, tight};
            return true;
        case 3:   // NL_X_NB_BS_HS
        case 5:   // NL_X_NBBS_ONE_HS
        case 11:  // NL_X_NB_BS_NH_TWO_HS
        case 13:  // NL_X_NB_BS_NH_CS
        case 18:  // NL_X_NB_BS_NH_HS
            out = {BaseKind::kPerLayer, 0, blk, tight};
            return true;
        case 4:  // TWO_X_NL_X_NBBS_NH_HS
        case 9:  // TWO_X_NL_X_NB_BS_NH_HS
            out = {BaseKind::kPerPlaneLayer, 0, blk, tight};
            return true;
        case 6:   // NL_X_TWO_NB_NH_BS_HS (single-head HND only)
        case 15:  // NL_X_TWO_NB_NH_ONE_BS_HS
            if (num_heads != 1) {
                return false;
            }
            out = {BaseKind::kPerLayer, nb * blk, blk, tight};
            return true;
        case 7:   // NL_X_NB_TWO_NH_BS_HS (single-head HND only)
        case 19:  // NL_X_NB_TWO_NH_ONE_BS_HS
            if (num_heads != 1) {
                return false;
            }
            out = {BaseKind::kPerLayer, blk, kv * blk, tight};
            return true;
        case 10:  // NL_X_NB_NH_BS_TWO_HS (single-head HND only)
        case 12:  // NL_X_NB_NH_BS_CS
            if (num_heads != 1) {
                return false;
            }
            out = {BaseKind::kPerLayer, 0, blk, tight};
            return true;
        default:
            return false;
    }
}

bool is_format_supported(int engine_kv_format, int num_heads) {
    BlockAddressing unused;
    return resolve_dsa_block_addressing(
        engine_kv_format, 1, 1, 1, num_heads, 1, 1, 0, unused);
}

static inline unsigned char dsa_enqcmd(
    struct dsa_hw_desc* desc, volatile void* reg) {
    unsigned char retry;
    asm volatile(".byte 0xf2, 0x0f, 0x38, 0xf8, 0x02\t\n"
                 "setz %0\t\n"
                 : "=r"(retry)
                 : "a"(reg), "d"(desc));
    return retry;
}

static inline void dsa_movdir64b(struct dsa_hw_desc* desc, volatile void* reg) {
    asm volatile(".byte 0x66, 0x0f, 0x38, 0xf8, 0x02\t\n"
                 :
                 : "a"(reg), "d"(desc));
}

static bool read_sysfs_string(
    const std::string& wq_name, const char* attr, std::string& out) {
    char path[256];
    std::snprintf(
        path, sizeof(path), "/sys/bus/dsa/devices/%s/%s", wq_name.c_str(), attr);
    int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    char buf[128];
    ssize_t nread = ::read(fd, buf, sizeof(buf) - 1);
    ::close(fd);
    if (nread <= 0) {
        return false;
    }
    buf[nread] = '\0';
    out.assign(buf);
    return true;
}

static uint64_t read_sysfs_u64(
    const std::string& wq_name, const char* attr, uint64_t fallback) {
    std::string text;
    if (!read_sysfs_string(wq_name, attr, text)) {
        return fallback;
    }
    char* endptr = nullptr;
    unsigned long long val = std::strtoull(text.c_str(), &endptr, 0);
    if (endptr == text.c_str()) {
        return fallback;
    }
    return static_cast<uint64_t>(val);
}

class DsaGroupGeometry {
public:
    DsaGroupGeometry(
        int engine_kv_format,
        int kv_size,
        int num_layers,
        int num_blocks,
        int block_size,
        int num_heads,
        int head_size,
        int element_size,
        int block_stride_elems,
        int slots_per_chunk,
        int blocks_per_window,
        std::vector<uint64_t> layer_bar_addrs,
        std::vector<uint64_t> layer_bar_ends,
        std::vector<uint64_t> layer_offsets_in_object)
        : engine_kv_format_(engine_kv_format),
          kv_size_(kv_size),
          num_layers_(num_layers),
          num_blocks_(num_blocks),
          block_size_(block_size),
          num_heads_(num_heads),
          head_size_(head_size),
          element_size_(element_size),
          block_stride_elems_(block_stride_elems),
          slots_per_chunk_(slots_per_chunk),
          blocks_per_window_(blocks_per_window),
          layer_bar_addrs_(std::move(layer_bar_addrs)),
          layer_bar_ends_(std::move(layer_bar_ends)),
          layer_offsets_in_object_(std::move(layer_offsets_in_object)) {
        DSA_XPROC_CHECK(
            num_layers_ > 0, "num_layers must be > 0, got %d", num_layers_);
        DSA_XPROC_CHECK(
            slots_per_chunk_ > 0 && blocks_per_window_ > 0 &&
                blocks_per_window_ * block_size_ == slots_per_chunk_,
            "slots_per_chunk (%d) must equal blocks_per_window (%d) * "
            "block_size (%d)",
            slots_per_chunk_, blocks_per_window_, block_size_);
        DSA_XPROC_CHECK(
            resolve_dsa_block_addressing(
                engine_kv_format_,
                kv_size_,
                num_blocks_,
                block_size_,
                num_heads_,
                head_size_,
                element_size_,
                block_stride_elems_,
                addressing_),
            "unsupported EngineKVFormat=%d with num_heads=%d",
            engine_kv_format_, num_heads_);
        DSA_XPROC_CHECK(
            (addressing_.block_bytes & kDsaAlignMask) == 0,
            "block_bytes=%" PRIu64 " is not 8-byte aligned",
            addressing_.block_bytes);
        DSA_XPROC_CHECK(
            (addressing_.block_stride & kDsaAlignMask) == 0 &&
                (addressing_.kv_stride & kDsaAlignMask) == 0,
            "strides not 8-byte aligned: block_stride=%" PRIu64
            " kv_stride=%" PRIu64,
            addressing_.block_stride, addressing_.kv_stride);

        const uint64_t token_bytes = static_cast<uint64_t>(num_heads_) *
                                     static_cast<uint64_t>(head_size_) *
                                     static_cast<uint64_t>(element_size_);
        kv_plane_bytes_ = static_cast<uint64_t>(slots_per_chunk_) * token_bytes;
        DSA_XPROC_CHECK(
            kv_plane_bytes_ ==
                static_cast<uint64_t>(blocks_per_window_) * addressing_.block_bytes,
            "kv_plane_bytes mismatch: %" PRIu64 " vs %" PRIu64,
            kv_plane_bytes_,
            static_cast<uint64_t>(blocks_per_window_) * addressing_.block_bytes);

        DSA_XPROC_CHECK(
            layer_offsets_in_object_.size() == static_cast<size_t>(num_layers_),
            "layer_offsets_in_object size %zu != num_layers %d",
            layer_offsets_in_object_.size(), num_layers_);
        for (int local_layer = 0; local_layer < num_layers_; ++local_layer) {
            DSA_XPROC_CHECK(
                (layer_offsets_in_object_[local_layer] & kDsaAlignMask) == 0,
                "layer_offset_in_object[%d]=%" PRIu64 " is not 8-byte aligned",
                local_layer, layer_offsets_in_object_[local_layer]);
        }

        const size_t expected_ptrs =
            addressing_.base_kind == BaseKind::kPerPlaneLayer
                ? static_cast<size_t>(kv_size_) * static_cast<size_t>(num_layers_)
                : static_cast<size_t>(num_layers_);
        DSA_XPROC_CHECK(
            layer_bar_addrs_.size() == expected_ptrs &&
                layer_bar_ends_.size() == expected_ptrs,
            "BAR1 ptr array size mismatch: addrs=%zu ends=%zu expected=%zu",
            layer_bar_addrs_.size(), layer_bar_ends_.size(), expected_ptrs);

        const uint64_t max_kv_offset =
            addressing_.base_kind == BaseKind::kPerPlaneLayer
                ? 0ULL
                : static_cast<uint64_t>(kv_size_ - 1) * addressing_.kv_stride;
        const uint64_t max_span =
            max_kv_offset +
            static_cast<uint64_t>(num_blocks_ - 1) * addressing_.block_stride +
            addressing_.block_bytes;
        for (size_t idx = 0; idx < expected_ptrs; ++idx) {
            const uint64_t start = layer_bar_addrs_[idx];
            const uint64_t end = layer_bar_ends_[idx];
            DSA_XPROC_CHECK(
                start != 0 && (start & kDsaAlignMask) == 0 && end > start,
                "invalid BAR1 range[%zu]: start=0x%" PRIx64 " end=0x%" PRIx64,
                idx, start, end);
            DSA_XPROC_CHECK(
                end - start >= max_span,
                "BAR1 range[%zu] too small: avail=%" PRIu64 " need=%" PRIu64,
                idx, end - start, max_span);
        }
    }

    int engine_kv_format() const { return engine_kv_format_; }
    int kv_size() const { return kv_size_; }
    int num_layers() const { return num_layers_; }
    int num_blocks() const { return num_blocks_; }
    int block_size() const { return block_size_; }
    int blocks_per_window() const { return blocks_per_window_; }
    uint64_t block_bytes() const { return addressing_.block_bytes; }
    uint64_t block_stride() const { return addressing_.block_stride; }
    uint64_t kv_stride() const { return addressing_.kv_stride; }
    uint64_t kv_plane_bytes() const { return kv_plane_bytes_; }
    BaseKind base_kind() const { return addressing_.base_kind; }

    uint64_t layer_offset_in_object(int local_layer) const {
        return layer_offsets_in_object_[static_cast<size_t>(local_layer)];
    }

    std::pair<uint64_t, uint64_t> bar_range(int kv, int local_layer) const {
        const size_t idx =
            addressing_.base_kind == BaseKind::kPerPlaneLayer
                ? static_cast<size_t>(kv) * static_cast<size_t>(num_layers_) +
                      static_cast<size_t>(local_layer)
                : static_cast<size_t>(local_layer);
        const uint64_t dev_base =
            layer_bar_addrs_[idx] +
            static_cast<uint64_t>(kv) * addressing_.kv_stride;
        return {dev_base, layer_bar_ends_[idx]};
    }

private:
    int engine_kv_format_;
    int kv_size_;
    int num_layers_;
    int num_blocks_;
    int block_size_;
    int num_heads_;
    int head_size_;
    int element_size_;
    int block_stride_elems_;
    int slots_per_chunk_;
    int blocks_per_window_;
    BlockAddressing addressing_;
    uint64_t kv_plane_bytes_ = 0;
    std::vector<uint64_t> layer_bar_addrs_;
    std::vector<uint64_t> layer_bar_ends_;
    std::vector<uint64_t> layer_offsets_in_object_;
};

class DsaQueueContext {
public:
    static std::shared_ptr<DsaQueueContext> try_open(const std::string& wq_name) {
        std::string mode_str;
        const bool is_shared =
            read_sysfs_string(wq_name, "mode", mode_str) &&
            mode_str.rfind("shared", 0) == 0;
        const uint64_t bof = read_sysfs_u64(wq_name, "block_on_fault", 0);
        DSA_XPROC_CHECK(
            bof == 1,
            "WQ %s has block_on_fault=%" PRIu64 " (must be 1)",
            wq_name.c_str(), bof);

        size_t max_batch =
            static_cast<size_t>(read_sysfs_u64(wq_name, "max_batch_size", 0));
        DSA_XPROC_CHECK(
            max_batch >= 1,
            "WQ %s has invalid max_batch_size=%zu",
            wq_name.c_str(), max_batch);
        size_t max_xfer = static_cast<size_t>(
            read_sysfs_u64(wq_name, "max_transfer_size", 0));
        DSA_XPROC_CHECK(
            max_xfer >= 4096,
            "WQ %s has invalid max_transfer_size=%zu",
            wq_name.c_str(), max_xfer);

        char path[128];
        std::snprintf(path, sizeof(path), "/dev/dsa/%s", wq_name.c_str());
        int fd = ::open(path, O_RDWR | O_CLOEXEC);
        if (fd < 0) {
            if (errno == EBUSY) {
                return nullptr;
            }
            DSA_XPROC_CHECK(
                false,
                "open(%s) failed: errno=%d (%s)",
                path, errno, std::strerror(errno));
        }

        void* portal = ::mmap(
            nullptr, kDsaPortalSize, PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, 0);
        const int saved_errno = errno;
        ::close(fd);
        DSA_XPROC_CHECK(
            portal != MAP_FAILED,
            "mmap portal %s failed: errno=%d (%s)",
            path, saved_errno, std::strerror(saved_errno));

        struct dsa_hw_desc* subs = nullptr;
        struct dsa_completion_record* comps = nullptr;
        struct dsa_completion_record* bcomps = nullptr;
        const int rc_subs = ::posix_memalign(
            reinterpret_cast<void**>(&subs),
            64,
            kDsaBatchDepth * max_batch * sizeof(struct dsa_hw_desc));
        const int rc_comps = ::posix_memalign(
            reinterpret_cast<void**>(&comps),
            32,
            kDsaBatchDepth * max_batch * sizeof(struct dsa_completion_record));
        const int rc_bcomps = ::posix_memalign(
            reinterpret_cast<void**>(&bcomps),
            32,
            kDsaBatchDepth * sizeof(struct dsa_completion_record));
        DSA_XPROC_CHECK(
            rc_subs == 0 && rc_comps == 0 && rc_bcomps == 0,
            "posix_memalign failed for WQ %s (rc=%d,%d,%d)",
            wq_name.c_str(), rc_subs, rc_comps, rc_bcomps);

        return std::shared_ptr<DsaQueueContext>(new DsaQueueContext(
            wq_name, portal, is_shared, max_batch, max_xfer, subs, comps, bcomps));
    }

    DsaQueueContext(const DsaQueueContext&) = delete;
    DsaQueueContext& operator=(const DsaQueueContext&) = delete;
    DsaQueueContext(DsaQueueContext&&) = delete;
    DsaQueueContext& operator=(DsaQueueContext&&) = delete;

    ~DsaQueueContext() { close(); }

    void close() {
        if (portal_ != nullptr) {
            ::munmap(portal_, kDsaPortalSize);
            portal_ = nullptr;
        }
        std::free(subs_);
        subs_ = nullptr;
        std::free(comps_);
        comps_ = nullptr;
        std::free(bcomps_);
        bcomps_ = nullptr;
    }

    bool is_open() const { return portal_ != nullptr; }
    const std::string& wq_name() const { return wq_name_; }
    bool is_shared() const { return is_shared_; }
    size_t max_batch_size() const { return max_batch_; }
    size_t max_transfer_size() const { return max_xfer_; }

    std::vector<uint64_t>& scratch_dsts() { return dsts_; }
    std::vector<uint64_t>& scratch_srcs() { return srcs_; }
    std::vector<size_t>& scratch_sizes() { return sizes_; }

    void submit_and_wait(
        const uint64_t* dsts,
        const uint64_t* srcs,
        const size_t* sizes,
        size_t count,
        bool bar1_flush) {
        DSA_XPROC_CHECK(
            portal_ != nullptr, "DSA queue %s is closed", wq_name_.c_str());
        if (count == 0) {
            return;
        }

        for (size_t i = 0; i < count; ++i) {
            DSA_XPROC_CHECK(
                sizes[i] > 0 && sizes[i] <= max_xfer_,
                "WQ %s desc[%zu] invalid size=%zu (max_xfer=%zu)",
                wq_name_.c_str(), i, sizes[i], max_xfer_);
            DSA_XPROC_CHECK(
                ((dsts[i] | srcs[i] | static_cast<uint64_t>(sizes[i])) &
                 kDsaAlignMask) == 0,
                "WQ %s desc[%zu] unaligned dst=0x%" PRIx64 " src=0x%" PRIx64
                " size=%zu",
                wq_name_.c_str(), i, dsts[i], srcs[i], sizes[i]);
        }

        const size_t per_batch = max_batch_;
        const size_t total_batches = (count + per_batch - 1) / per_batch;
        size_t free_slots[kDsaBatchDepth];
        size_t busy_slots[kDsaBatchDepth];
        size_t slot_counts[kDsaBatchDepth];
        for (size_t k = 0; k < kDsaBatchDepth; ++k) {
            free_slots[k] = k;
            slot_counts[k] = 0;
        }

        size_t nfree = kDsaBatchDepth;
        size_t inflight = 0;
        size_t next_batch = 0;

        while (next_batch < total_batches || inflight > 0) {
            while (nfree > 0 && next_batch < total_batches) {
                const size_t slot = free_slots[--nfree];
                const size_t first = next_batch * per_batch;
                size_t cnt = count - first;
                if (cnt > per_batch) {
                    cnt = per_batch;
                }
                submit_slot(slot, dsts, srcs, sizes, first, cnt);
                slot_counts[slot] = cnt;
                busy_slots[inflight++] = slot;
                ++next_batch;
            }

            if (inflight == 0) {
                break;
            }

            const size_t done_idx = wait_any(busy_slots, inflight);
            const size_t done_slot = busy_slots[done_idx];
            const volatile struct dsa_completion_record* bcomp =
                &bcomps_[done_slot];
            if (bcomp->status != DSA_COMP_SUCCESS) {
                dump_failure_and_abort(done_slot, slot_counts[done_slot]);
            }
            free_slots[nfree++] = done_slot;
            busy_slots[done_idx] = busy_slots[--inflight];
        }

        if (bar1_flush) {
            const volatile uint32_t* flush_ptr =
                reinterpret_cast<const volatile uint32_t*>(dsts[count - 1]);
            (void)*flush_ptr;
            __builtin_ia32_sfence();
        }
    }

private:
    DsaQueueContext(
        std::string wq_name,
        void* portal,
        bool is_shared,
        size_t max_batch,
        size_t max_xfer,
        struct dsa_hw_desc* subs,
        struct dsa_completion_record* comps,
        struct dsa_completion_record* bcomps)
        : wq_name_(std::move(wq_name)),
          portal_(portal),
          is_shared_(is_shared),
          max_batch_(max_batch),
          max_xfer_(max_xfer),
          subs_(subs),
          comps_(comps),
          bcomps_(bcomps) {}

    void submit_descriptor(struct dsa_hw_desc* desc) {
        if (is_shared_) {
            unsigned int retries = 0;
            while (dsa_enqcmd(desc, portal_)) {
                DSA_XPROC_CHECK(
                    ++retries <= kEnqcmdMaxRetries,
                    "WQ %s enqcmd retries exhausted (%u)",
                    wq_name_.c_str(), kEnqcmdMaxRetries);
                _mm_pause();
            }
        } else {
            dsa_movdir64b(desc, portal_);
        }
    }

    void submit_slot(
        size_t slot,
        const uint64_t* dsts,
        const uint64_t* srcs,
        const size_t* sizes,
        size_t first,
        size_t cnt) {
        struct dsa_hw_desc* sub = subs_ + slot * max_batch_;
        struct dsa_completion_record* comp = comps_ + slot * max_batch_;
        struct dsa_completion_record* bcomp = &bcomps_[slot];

        std::memset(sub, 0, cnt * sizeof(struct dsa_hw_desc));
        const uint32_t sub_flags =
            IDXD_OP_FLAG_CRAV | IDXD_OP_FLAG_RCR | IDXD_OP_FLAG_CC |
            IDXD_OP_FLAG_BOF;
        for (size_t j = 0; j < cnt; ++j) {
            sub[j].opcode = DSA_OPCODE_MEMMOVE;
            sub[j].flags = sub_flags;
            sub[j].completion_addr = reinterpret_cast<uint64_t>(&comp[j]);
            sub[j].src_addr = srcs[first + j];
            sub[j].dst_addr = dsts[first + j];
            sub[j].xfer_size = static_cast<uint32_t>(sizes[first + j]);
            comp[j].status = 0;
        }
        bcomp->status = 0;

        // DSA_OPCODE_BATCH requires desc_count >= 2; submit a single op directly.
        if (cnt == 1) {
            sub[0].completion_addr = reinterpret_cast<uint64_t>(bcomp);
            __builtin_ia32_sfence();
            submit_descriptor(&sub[0]);
            return;
        }

        struct dsa_hw_desc bdesc;
        std::memset(&bdesc, 0, sizeof(bdesc));
        bdesc.opcode = DSA_OPCODE_BATCH;
        bdesc.flags = IDXD_OP_FLAG_CRAV | IDXD_OP_FLAG_RCR;
        bdesc.desc_list_addr = reinterpret_cast<uint64_t>(sub);
        bdesc.desc_count = static_cast<uint32_t>(cnt);
        bdesc.completion_addr = reinterpret_cast<uint64_t>(bcomp);
        __builtin_ia32_sfence();
        submit_descriptor(&bdesc);
    }

    size_t wait_any(const size_t* busy_slots, size_t inflight) {
        struct timespec start {};
        DSA_XPROC_CHECK(
            ::clock_gettime(CLOCK_MONOTONIC, &start) == 0,
            "WQ %s clock_gettime failed", wq_name_.c_str());
        unsigned int iterations = 0;
        for (;;) {
            for (size_t k = 0; k < inflight; ++k) {
                const volatile uint8_t* st = &bcomps_[busy_slots[k]].status;
                if (*st != 0) {
                    return k;
                }
            }
            _mm_pause();
            if (++iterations == kDsaTimeoutPollInterval) {
                struct timespec now {};
                DSA_XPROC_CHECK(
                    ::clock_gettime(CLOCK_MONOTONIC, &now) == 0,
                    "WQ %s clock_gettime failed", wq_name_.c_str());
                const int64_t elapsed_ns =
                    static_cast<int64_t>(now.tv_sec - start.tv_sec) *
                        1000000000LL +
                    static_cast<int64_t>(now.tv_nsec - start.tv_nsec);
                DSA_XPROC_CHECK(
                    elapsed_ns < kDsaCompletionTimeoutNs,
                    "WQ %s completion timed out after 10s (inflight=%zu)",
                    wq_name_.c_str(), inflight);
                iterations = 0;
            }
        }
    }

    [[noreturn]] void dump_failure_and_abort(size_t slot, size_t cnt) {
        const struct dsa_completion_record& bcomp = bcomps_[slot];
        std::fprintf(
            stderr,
            "[lmcache_layerwise._dsa FATAL] WQ %s slot %zu (cnt=%zu) failed: "
            "status=0x%x result=0x%x bytes_completed=%u fault_addr=0x%" PRIx64
            "\n",
            wq_name_.c_str(),
            slot,
            cnt,
            static_cast<unsigned>(bcomp.status),
            static_cast<unsigned>(bcomp.result),
            bcomp.bytes_completed,
            static_cast<uint64_t>(bcomp.fault_addr));
        if (cnt > 1) {
            const struct dsa_completion_record* comp = comps_ + slot * max_batch_;
            for (size_t j = 0; j < cnt; ++j) {
                if (comp[j].status == 0 || comp[j].status == DSA_COMP_SUCCESS) {
                    continue;
                }
                std::fprintf(
                    stderr,
                    "  sub-desc %zu: status=0x%x result=0x%x "
                    "bytes_completed=%u fault_addr=0x%" PRIx64 "\n",
                    j,
                    static_cast<unsigned>(comp[j].status),
                    static_cast<unsigned>(comp[j].result),
                    comp[j].bytes_completed,
                    static_cast<uint64_t>(comp[j].fault_addr));
            }
        }
        std::fflush(stderr);
        std::abort();
    }

    std::string wq_name_;
    void* portal_ = nullptr;
    bool is_shared_ = false;
    size_t max_batch_ = 1;
    size_t max_xfer_ = 0;
    struct dsa_hw_desc* subs_ = nullptr;
    struct dsa_completion_record* comps_ = nullptr;
    struct dsa_completion_record* bcomps_ = nullptr;
    std::vector<uint64_t> dsts_;
    std::vector<uint64_t> srcs_;
    std::vector<size_t> sizes_;
};

int worker_open_device(const std::string& dev_path) {
    int fd = ::open(dev_path.c_str(), O_RDWR | O_CLOEXEC);
    DSA_XPROC_CHECK(
        fd >= 0,
        "open(%s) failed: errno=%d (%s)",
        dev_path.c_str(), errno, std::strerror(errno));
    return fd;
}

void worker_close_device(int gdr_fd) {
    if (gdr_fd >= 0) {
        ::close(gdr_fd);
    }
}

std::tuple<uint32_t, uint32_t> worker_get_version(int gdr_fd) {
    DSA_XPROC_CHECK(gdr_fd >= 0, "invalid gdr_fd=%d", gdr_fd);
    struct GDRDRV_IOC_GET_VERSION_PARAMS params {};
    DSA_XPROC_CHECK(
        ::ioctl(gdr_fd, GDRDRV_IOC_GET_VERSION, &params) == 0,
        "GDRDRV_IOC_GET_VERSION failed: errno=%d (%s)",
        errno, std::strerror(errno));
    return {params.gdrdrv_version, params.minimum_gdr_api_version};
}

std::tuple<uint64_t, int, uint64_t, uint64_t> worker_pin_export(
    int gdr_fd, uint64_t storage_ptr, uint64_t storage_nbytes) {
    DSA_XPROC_CHECK(gdr_fd >= 0, "invalid gdr_fd=%d", gdr_fd);
    DSA_XPROC_CHECK(
        storage_ptr != 0 && storage_nbytes > 0,
        "invalid storage range: ptr=0x%" PRIx64 " nbytes=%" PRIu64,
        storage_ptr, storage_nbytes);

    const uint64_t aligned_start = storage_ptr & kGpuPageMask;
    const uint64_t raw_end = storage_ptr + storage_nbytes;
    DSA_XPROC_CHECK(
        raw_end > storage_ptr,
        "storage range overflow: ptr=0x%" PRIx64 " nbytes=%" PRIu64,
        storage_ptr, storage_nbytes);
    const uint64_t aligned_end =
        (raw_end + kGpuPageSize - 1) & kGpuPageMask;
    DSA_XPROC_CHECK(
        aligned_end > aligned_start,
        "aligned range overflow: start=0x%" PRIx64 " end=0x%" PRIx64,
        aligned_start, aligned_end);
    const uint64_t map_size = aligned_end - aligned_start;

    struct GDRDRV_IOC_PIN_BUFFER_PARAMS pin_params {};
    pin_params.addr = aligned_start;
    pin_params.size = map_size;
    pin_params.p2p_token = 0;
    pin_params.va_space = 0;
    {
        py::gil_scoped_release no_gil;
        DSA_XPROC_CHECK(
            ::ioctl(gdr_fd, GDRDRV_IOC_PIN_BUFFER, &pin_params) == 0,
            "GDRDRV_IOC_PIN_BUFFER failed (addr=0x%" PRIx64
            " size=%" PRIu64 "): errno=%d (%s)",
            aligned_start, map_size, errno, std::strerror(errno));
    }

    struct GDRDRV_IOC_EXPORT_MR_PARAMS exp_params {};
    exp_params.handle = pin_params.handle;
    int export_rc = 0;
    int export_errno = 0;
    {
        py::gil_scoped_release no_gil;
        export_rc = ::ioctl(gdr_fd, GDRDRV_IOC_EXPORT_MR, &exp_params);
        if (export_rc != 0) {
            export_errno = errno;
            struct GDRDRV_IOC_UNPIN_BUFFER_PARAMS unpin_params {};
            unpin_params.handle = pin_params.handle;
            ::ioctl(gdr_fd, GDRDRV_IOC_UNPIN_BUFFER, &unpin_params);
        }
    }
    DSA_XPROC_CHECK(
        export_rc == 0,
        "GDRDRV_IOC_EXPORT_MR failed (handle=0x%" PRIx64 "): errno=%d (%s)",
        static_cast<uint64_t>(pin_params.handle),
        export_errno,
        std::strerror(export_errno));
    DSA_XPROC_CHECK(
        exp_params.export_fd >= 0 && exp_params.va == aligned_start &&
            exp_params.mapped_size == map_size,
        "GDRDRV_IOC_EXPORT_MR mismatch: fd=%d va=0x%" PRIx64
        " expected_va=0x%" PRIx64 " mapped=%" PRIu64 " expected=%" PRIu64,
        static_cast<int>(exp_params.export_fd),
        static_cast<uint64_t>(exp_params.va),
        aligned_start,
        static_cast<uint64_t>(exp_params.mapped_size),
        map_size);

    return {
        static_cast<uint64_t>(pin_params.handle),
        static_cast<int>(exp_params.export_fd),
        static_cast<uint64_t>(exp_params.va),
        static_cast<uint64_t>(exp_params.mapped_size),
    };
}

void worker_unpin(int gdr_fd, uint64_t mr_handle) {
    DSA_XPROC_CHECK(gdr_fd >= 0, "invalid gdr_fd=%d", gdr_fd);
    struct GDRDRV_IOC_UNPIN_BUFFER_PARAMS params {};
    params.handle = static_cast<gdr_hnd_t>(mr_handle);
    py::gil_scoped_release no_gil;
    DSA_XPROC_CHECK(
        ::ioctl(gdr_fd, GDRDRV_IOC_UNPIN_BUFFER, &params) == 0,
        "GDRDRV_IOC_UNPIN_BUFFER failed (handle=0x%" PRIx64 "): errno=%d (%s)",
        mr_handle, errno, std::strerror(errno));
}

uint64_t server_mmap_export(int export_fd, uint64_t mapped_size) {
    DSA_XPROC_CHECK(
        export_fd >= 0 && mapped_size > 0,
        "invalid mmap export args: fd=%d mapped_size=%" PRIu64,
        export_fd, mapped_size);
    void* ptr = nullptr;
    {
        py::gil_scoped_release no_gil;
        ptr = ::mmap(
            nullptr,
            static_cast<size_t>(mapped_size),
            PROT_READ | PROT_WRITE,
            MAP_SHARED,
            export_fd,
            0);
    }
    DSA_XPROC_CHECK(
        ptr != MAP_FAILED,
        "mmap(export_fd=%d, size=%" PRIu64 ") failed: errno=%d (%s)",
        export_fd, mapped_size, errno, std::strerror(errno));
    return reinterpret_cast<uint64_t>(ptr);
}

void server_munmap_export(uint64_t bar_addr, uint64_t mapped_size) {
    if (bar_addr == 0) {
        return;
    }
    py::gil_scoped_release no_gil;
    DSA_XPROC_CHECK(
        ::munmap(
            reinterpret_cast<void*>(bar_addr), static_cast<size_t>(mapped_size)) ==
            0,
        "munmap(bar_addr=0x%" PRIx64 ", size=%" PRIu64 ") failed: errno=%d (%s)",
        bar_addr, mapped_size, errno, std::strerror(errno));
}

void append_descriptors_for_entries(
    const std::vector<std::shared_ptr<DsaGroupGeometry>>& groups,
    const std::vector<int>& entry_group_indices,
    const std::vector<int>& entry_local_layers,
    const std::vector<uint64_t>& chunk_host_ptrs,
    const std::vector<uint64_t>& chunk_nbytes,
    const std::vector<int64_t>& chunk_indices,
    const std::vector<std::vector<int64_t>>& group_block_ids,
    const std::vector<std::vector<int64_t>>& chunk_skip_blocks,
    bool is_h2d,
    std::vector<uint64_t>& dsts,
    std::vector<uint64_t>& srcs,
    std::vector<size_t>& sizes) {
    const size_t num_groups = groups.size();
    const size_t num_entries = entry_group_indices.size();
    const size_t num_chunks = chunk_host_ptrs.size();

    DSA_XPROC_CHECK(
        entry_local_layers.size() == num_entries,
        "entry_local_layers size %zu != entry_group_indices size %zu",
        entry_local_layers.size(), num_entries);
    DSA_XPROC_CHECK(
        chunk_nbytes.size() == num_chunks &&
            chunk_indices.size() == num_chunks &&
            chunk_skip_blocks.size() == num_chunks,
        "chunk array size mismatch: ptrs=%zu nbytes=%zu indices=%zu skips=%zu",
        num_chunks,
        chunk_nbytes.size(),
        chunk_indices.size(),
        chunk_skip_blocks.size());
    DSA_XPROC_CHECK(
        group_block_ids.size() == num_groups,
        "group_block_ids size %zu != num_groups %zu",
        group_block_ids.size(), num_groups);

    dsts.clear();
    srcs.clear();
    sizes.clear();

    if (num_chunks == 0 || num_entries == 0) {
        return;
    }

    size_t estimated_descs = 0;
    for (size_t e = 0; e < num_entries; ++e) {
        const int g = entry_group_indices[e];
        DSA_XPROC_CHECK(
            g >= 0 && static_cast<size_t>(g) < num_groups,
            "entry[%zu] group_idx=%d out of range [0, %zu)",
            e, g, num_groups);
        const DsaGroupGeometry& geo = *groups[static_cast<size_t>(g)];
        const int local_layer = entry_local_layers[e];
        DSA_XPROC_CHECK(
            local_layer >= 0 && local_layer < geo.num_layers(),
            "entry[%zu] local_layer=%d out of range [0, %d)",
            e, local_layer, geo.num_layers());
        estimated_descs += num_chunks * static_cast<size_t>(geo.kv_size()) *
                           static_cast<size_t>(geo.blocks_per_window());
    }
    dsts.reserve(estimated_descs);
    srcs.reserve(estimated_descs);
    sizes.reserve(estimated_descs);

    for (size_t c = 0; c < num_chunks; ++c) {
        const uint64_t host_ptr = chunk_host_ptrs[c];
        const uint64_t obj_nbytes = chunk_nbytes[c];
        const int64_t chunk_idx = chunk_indices[c];
        DSA_XPROC_CHECK(
            host_ptr != 0 && (host_ptr & kDsaAlignMask) == 0,
            "chunk[%zu] invalid host_ptr=0x%" PRIx64, c, host_ptr);
        DSA_XPROC_CHECK(
            chunk_idx >= 0,
            "chunk[%zu] negative chunk_idx=%" PRId64, c, chunk_idx);
        DSA_XPROC_CHECK(
            chunk_skip_blocks[c].size() == num_groups,
            "chunk[%zu] skip_blocks size %zu != num_groups %zu",
            c, chunk_skip_blocks[c].size(), num_groups);

        for (size_t e = 0; e < num_entries; ++e) {
            const size_t g = static_cast<size_t>(entry_group_indices[e]);
            const int local_layer = entry_local_layers[e];
            const DsaGroupGeometry& geo = *groups[g];
            const int bpw = geo.blocks_per_window();
            const int64_t skip = chunk_skip_blocks[c][g];
            DSA_XPROC_CHECK(
                skip >= 0 && skip <= bpw,
                "chunk[%zu] group[%zu] skip=%" PRId64 " out of range [0, %d]",
                c, g, skip, bpw);
            const size_t block_base =
                static_cast<size_t>(chunk_idx) * static_cast<size_t>(bpw);
            const std::vector<int64_t>& block_ids = group_block_ids[g];
            DSA_XPROC_CHECK(
                block_base + static_cast<size_t>(bpw) <= block_ids.size(),
                "chunk[%zu] group[%zu] needs block_ids [%zu, %zu) but len=%zu",
                c,
                g,
                block_base,
                block_base + static_cast<size_t>(bpw),
                block_ids.size());

            const uint64_t layer_off = geo.layer_offset_in_object(local_layer);
            const uint64_t kv_plane_bytes = geo.kv_plane_bytes();
            const uint64_t layer_end =
                layer_off +
                static_cast<uint64_t>(geo.kv_size()) * kv_plane_bytes;
            DSA_XPROC_CHECK(
                layer_end <= obj_nbytes,
                "chunk[%zu] group[%zu] layer[%d] ends at %" PRIu64
                " > obj_nbytes %" PRIu64,
                c, g, local_layer, layer_end, obj_nbytes);

            const uint64_t block_bytes = geo.block_bytes();
            const uint64_t block_stride = geo.block_stride();
            const int64_t num_blocks = static_cast<int64_t>(geo.num_blocks());

            for (int kv = 0; kv < geo.kv_size(); ++kv) {
                const auto [dev_base, bar_end] = geo.bar_range(kv, local_layer);
                const uint64_t host_base =
                    host_ptr + layer_off +
                    static_cast<uint64_t>(kv) * kv_plane_bytes;
                for (int b = static_cast<int>(skip); b < bpw; ++b) {
                    const int64_t block_id =
                        block_ids[block_base + static_cast<size_t>(b)];
                    DSA_XPROC_CHECK(
                        block_id >= 0 && block_id < num_blocks,
                        "chunk[%zu] group[%zu] block_id=%" PRId64
                        " out of range [0, %" PRId64 ")",
                        c, g, block_id, num_blocks);
                    const uint64_t bar_addr =
                        dev_base +
                        static_cast<uint64_t>(block_id) * block_stride;
                    DSA_XPROC_CHECK(
                        bar_addr + block_bytes <= bar_end,
                        "chunk[%zu] group[%zu] layer[%d] kv=%d block=%" PRId64
                        " bar_end overflow: 0x%" PRIx64 "+%" PRIu64
                        " > 0x%" PRIx64,
                        c,
                        g,
                        local_layer,
                        kv,
                        block_id,
                        bar_addr,
                        block_bytes,
                        bar_end);
                    const uint64_t host_addr =
                        host_base + static_cast<uint64_t>(b) * block_bytes;
                    if (is_h2d) {
                        dsts.push_back(bar_addr);
                        srcs.push_back(host_addr);
                    } else {
                        dsts.push_back(host_addr);
                        srcs.push_back(bar_addr);
                    }
                    sizes.push_back(static_cast<size_t>(block_bytes));
                }
            }
        }
    }
}

uint64_t execute_dsa_layer_major_d2h(
    const std::shared_ptr<DsaQueueContext>& queue_ctx,
    const std::vector<std::shared_ptr<DsaGroupGeometry>>& groups,
    const std::vector<uint64_t>& chunk_host_ptrs,
    const std::vector<uint64_t>& chunk_nbytes,
    const std::vector<int64_t>& chunk_indices,
    const std::vector<std::vector<int64_t>>& group_block_ids,
    const std::vector<std::vector<int64_t>>& chunk_skip_blocks) {
    DSA_XPROC_CHECK(queue_ctx != nullptr, "queue_ctx is null");
    std::vector<int> entry_group_indices;
    std::vector<int> entry_local_layers;
    for (size_t g = 0; g < groups.size(); ++g) {
        DSA_XPROC_CHECK(groups[g] != nullptr, "groups[%zu] is null", g);
        const int nl = groups[g]->num_layers();
        for (int local_layer = 0; local_layer < nl; ++local_layer) {
            entry_group_indices.push_back(static_cast<int>(g));
            entry_local_layers.push_back(local_layer);
        }
    }

    auto& dsts = queue_ctx->scratch_dsts();
    auto& srcs = queue_ctx->scratch_srcs();
    auto& sizes = queue_ctx->scratch_sizes();
    append_descriptors_for_entries(
        groups,
        entry_group_indices,
        entry_local_layers,
        chunk_host_ptrs,
        chunk_nbytes,
        chunk_indices,
        group_block_ids,
        chunk_skip_blocks,
        false,
        dsts,
        srcs,
        sizes);
    queue_ctx->submit_and_wait(
        dsts.data(), srcs.data(), sizes.data(), sizes.size(), false);
    return static_cast<uint64_t>(sizes.size());
}

uint64_t execute_dsa_layer_batch_h2d(
    const std::shared_ptr<DsaQueueContext>& queue_ctx,
    const std::vector<std::shared_ptr<DsaGroupGeometry>>& groups,
    const std::vector<int>& batch_group_indices,
    const std::vector<int>& batch_local_layers,
    const std::vector<uint64_t>& chunk_host_ptrs,
    const std::vector<uint64_t>& chunk_nbytes,
    const std::vector<int64_t>& chunk_indices,
    const std::vector<std::vector<int64_t>>& group_block_ids,
    const std::vector<std::vector<int64_t>>& chunk_skip_blocks,
    bool bar1_flush) {
    DSA_XPROC_CHECK(queue_ctx != nullptr, "queue_ctx is null");
    for (size_t g = 0; g < groups.size(); ++g) {
        DSA_XPROC_CHECK(groups[g] != nullptr, "groups[%zu] is null", g);
    }

    auto& dsts = queue_ctx->scratch_dsts();
    auto& srcs = queue_ctx->scratch_srcs();
    auto& sizes = queue_ctx->scratch_sizes();
    append_descriptors_for_entries(
        groups,
        batch_group_indices,
        batch_local_layers,
        chunk_host_ptrs,
        chunk_nbytes,
        chunk_indices,
        group_block_ids,
        chunk_skip_blocks,
        true,
        dsts,
        srcs,
        sizes);
    queue_ctx->submit_and_wait(
        dsts.data(), srcs.data(), sizes.data(), sizes.size(), bar1_flush);
    return static_cast<uint64_t>(sizes.size());
}

uint64_t copy_batch(
    const std::shared_ptr<DsaQueueContext>& queue_ctx,
    const std::vector<uint64_t>& dsts,
    const std::vector<uint64_t>& srcs,
    const std::vector<size_t>& sizes,
    bool bar1_flush) {
    DSA_XPROC_CHECK(queue_ctx != nullptr, "queue_ctx is null");
    DSA_XPROC_CHECK(
        dsts.size() == srcs.size() && dsts.size() == sizes.size(),
        "copy_batch array size mismatch: dsts=%zu srcs=%zu sizes=%zu",
        dsts.size(), srcs.size(), sizes.size());
    queue_ctx->submit_and_wait(
        dsts.data(), srcs.data(), sizes.data(), sizes.size(), bar1_flush);
    return static_cast<uint64_t>(sizes.size());
}

std::tuple<std::vector<uint64_t>, std::vector<uint64_t>, std::vector<size_t>>
build_descriptors_dry_run(
    const std::vector<std::shared_ptr<DsaGroupGeometry>>& groups,
    const std::vector<int>& entry_group_indices,
    const std::vector<int>& entry_local_layers,
    const std::vector<uint64_t>& chunk_host_ptrs,
    const std::vector<uint64_t>& chunk_nbytes,
    const std::vector<int64_t>& chunk_indices,
    const std::vector<std::vector<int64_t>>& group_block_ids,
    const std::vector<std::vector<int64_t>>& chunk_skip_blocks,
    bool is_h2d) {
    for (size_t g = 0; g < groups.size(); ++g) {
        DSA_XPROC_CHECK(groups[g] != nullptr, "groups[%zu] is null", g);
    }
    std::vector<uint64_t> dsts;
    std::vector<uint64_t> srcs;
    std::vector<size_t> sizes;
    append_descriptors_for_entries(
        groups,
        entry_group_indices,
        entry_local_layers,
        chunk_host_ptrs,
        chunk_nbytes,
        chunk_indices,
        group_block_ids,
        chunk_skip_blocks,
        is_h2d,
        dsts,
        srcs,
        sizes);
    return {std::move(dsts), std::move(srcs), std::move(sizes)};
}

uint64_t monotonic_ns() {
    struct timespec ts {};
    DSA_XPROC_CHECK(
        ::clock_gettime(CLOCK_MONOTONIC, &ts) == 0,
        "clock_gettime(CLOCK_MONOTONIC) failed");
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
           static_cast<uint64_t>(ts.tv_nsec);
}

struct DsaBatchPayload {
    std::vector<std::shared_ptr<DsaGroupGeometry>> groups;
    std::vector<uint64_t> chunk_host_ptrs;
    std::vector<uint64_t> chunk_nbytes;
    std::vector<int64_t> chunk_indices;
    std::vector<std::vector<int64_t>> group_block_ids;
    std::vector<std::vector<int64_t>> chunk_skip_blocks;
    bool is_h2d = true;
    bool bar1_flush = true;
};

struct DsaBatchTask {
    uint64_t task_id = 0;
    uint64_t bundle_id = 0;
    int64_t sort_key = -1;
    std::shared_ptr<DsaBatchPayload> payload;
    std::vector<int> entry_group_indices;
    std::vector<int> entry_local_layers;
};

struct DsaCompletedTask {
    uint64_t task_id = 0;
    uint64_t desc_count = 0;
    uint64_t elapsed_ns = 0;
    bool cancelled = false;
};

class DsaPriorityQueue {
public:
    static std::shared_ptr<DsaPriorityQueue> create(
        std::shared_ptr<DsaQueueContext> queue_ctx,
        const std::string& name) {
        if (queue_ctx == nullptr) {
            throw std::invalid_argument("queue_ctx must not be null");
        }
        auto pq = std::shared_ptr<DsaPriorityQueue>(
            new DsaPriorityQueue(std::move(queue_ctx), name, false));
        pq->start();
        return pq;
    }

    static std::shared_ptr<DsaPriorityQueue> create_cpu_test(
        const std::string& name,
        bool simulate_copy) {
        auto pq = std::shared_ptr<DsaPriorityQueue>(
            new DsaPriorityQueue(nullptr, name, simulate_copy));
        pq->start();
        return pq;
    }

    DsaPriorityQueue(const DsaPriorityQueue&) = delete;
    DsaPriorityQueue& operator=(const DsaPriorityQueue&) = delete;
    DsaPriorityQueue(DsaPriorityQueue&&) = delete;
    DsaPriorityQueue& operator=(DsaPriorityQueue&&) = delete;

    ~DsaPriorityQueue() { shutdown(); }

    void submit_batches(
        const std::vector<std::shared_ptr<DsaGroupGeometry>>& groups,
        const std::vector<uint64_t>& chunk_host_ptrs,
        const std::vector<uint64_t>& chunk_nbytes,
        const std::vector<int64_t>& chunk_indices,
        const std::vector<std::vector<int64_t>>& group_block_ids,
        const std::vector<std::vector<int64_t>>& chunk_skip_blocks,
        bool is_h2d,
        bool bar1_flush,
        uint64_t bundle_id,
        const std::vector<uint64_t>& task_ids,
        const std::vector<int>& priorities,
        const std::vector<int64_t>& sort_keys,
        const std::vector<std::vector<int>>& batch_group_indices,
        const std::vector<std::vector<int>>& batch_local_layers,
        bool sort_p0) {
        const size_t n = task_ids.size();
        if (priorities.size() != n || sort_keys.size() != n ||
            batch_group_indices.size() != n || batch_local_layers.size() != n) {
            throw std::invalid_argument(
                "submit_batches task array lengths must match");
        }
        for (size_t g = 0; g < groups.size(); ++g) {
            if (groups[g] == nullptr) {
                throw std::invalid_argument("groups must not contain null");
            }
        }
        for (size_t i = 0; i < n; ++i) {
            check_priority(priorities[i]);
        }
        if (n == 0) {
            return;
        }

        auto payload = std::make_shared<DsaBatchPayload>();
        payload->groups = groups;
        payload->chunk_host_ptrs = chunk_host_ptrs;
        payload->chunk_nbytes = chunk_nbytes;
        payload->chunk_indices = chunk_indices;
        payload->group_block_ids = group_block_ids;
        payload->chunk_skip_blocks = chunk_skip_blocks;
        payload->is_h2d = is_h2d;
        payload->bar1_flush = bar1_flush;

        std::vector<DsaBatchTask> items;
        items.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            DsaBatchTask task;
            task.task_id = task_ids[i];
            task.bundle_id = bundle_id;
            task.sort_key = sort_keys[i];
            task.payload = payload;
            task.entry_group_indices = batch_group_indices[i];
            task.entry_local_layers = batch_local_layers[i];
            items.push_back(std::move(task));
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stopping_ || stopped_) {
                throw std::runtime_error(
                    "DsaPriorityQueue submit rejected: queue is stopped");
            }
            for (size_t i = 0; i < n; ++i) {
                tasks_[static_cast<size_t>(priorities[i])].push_back(
                    std::move(items[i]));
            }
            if (sort_p0 && !tasks_[kDsaPriorityP0].empty()) {
                sort_level_locked(kDsaPriorityP0);
            }
        }
        cv_.notify_one();
    }

    size_t promote_bundles(
        const std::vector<uint64_t>& bundle_ids,
        int target_priority,
        bool sort_target) {
        check_priority(target_priority);
        if (bundle_ids.empty()) {
            return 0;
        }
        std::unordered_set<uint64_t> target_set(
            bundle_ids.begin(), bundle_ids.end());

        size_t moved = 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto& dst_level = tasks_[static_cast<size_t>(target_priority)];
            for (int level = target_priority + 1; level < kDsaNumPriorities;
                 ++level) {
                auto& src_level = tasks_[static_cast<size_t>(level)];
                if (src_level.empty()) {
                    continue;
                }
                std::deque<DsaBatchTask> kept;
                for (DsaBatchTask& task : src_level) {
                    if (task.bundle_id != 0 &&
                        target_set.find(task.bundle_id) != target_set.end()) {
                        dst_level.push_back(std::move(task));
                        ++moved;
                    } else {
                        kept.push_back(std::move(task));
                    }
                }
                src_level.swap(kept);
            }
            if (sort_target && !dst_level.empty()) {
                sort_level_locked(target_priority);
            }
        }
        if (moved > 0) {
            cv_.notify_one();
        }
        return moved;
    }

    void sort_priority_level(int priority) {
        check_priority(priority);
        std::lock_guard<std::mutex> lock(mutex_);
        sort_level_locked(priority);
    }

    std::vector<std::tuple<uint64_t, uint64_t, uint64_t, bool>>
    pop_completed_batch(size_t max_items) {
        if (max_items == 0) {
            max_items = 1;
        }
        std::vector<std::tuple<uint64_t, uint64_t, uint64_t, bool>> out;
        std::unique_lock<std::mutex> lock(completed_mutex_);
        completed_cv_.wait(lock, [this]() {
            return !completed_.empty() || completed_stopped_;
        });
        while (!completed_.empty() && out.size() < max_items) {
            const DsaCompletedTask& done = completed_.front();
            out.emplace_back(
                done.task_id, done.desc_count, done.elapsed_ns, done.cancelled);
            completed_.pop_front();
        }
        return out;
    }

    void set_paused(bool paused) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            paused_ = paused;
        }
        if (!paused) {
            cv_.notify_one();
        }
    }

    std::array<size_t, kDsaNumPriorities> queue_depths() {
        std::lock_guard<std::mutex> lock(mutex_);
        std::array<size_t, kDsaNumPriorities> depths {};
        for (size_t i = 0; i < static_cast<size_t>(kDsaNumPriorities); ++i) {
            depths[i] = tasks_[i].size();
        }
        return depths;
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stopped_) {
                return;
            }
            stopping_ = true;
            paused_ = false;
        }
        cv_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopped_ = true;
        }
    }

private:
    DsaPriorityQueue(
        std::shared_ptr<DsaQueueContext> queue_ctx,
        std::string name,
        bool simulate_cpu_copy)
        : queue_ctx_(std::move(queue_ctx)),
          name_(std::move(name)),
          simulate_cpu_copy_(simulate_cpu_copy) {}

    static void check_priority(int priority) {
        if (priority < 0 || priority >= kDsaNumPriorities) {
            throw std::invalid_argument(
                "DsaPriorityQueue priority must be in [0, 3]");
        }
    }

    bool has_work_locked() const {
        for (size_t i = 0; i < static_cast<size_t>(kDsaNumPriorities); ++i) {
            if (!tasks_[i].empty()) {
                return true;
            }
        }
        return false;
    }

    void sort_level_locked(int priority) {
        auto& q = tasks_[static_cast<size_t>(priority)];
        std::stable_sort(
            q.begin(),
            q.end(),
            [](const DsaBatchTask& a, const DsaBatchTask& b) {
                return a.sort_key < b.sort_key;
            });
    }

    void start() {
        worker_ = std::thread([this]() {
            std::string short_name = name_.substr(0, 15);
            if (!short_name.empty()) {
                ::pthread_setname_np(::pthread_self(), short_name.c_str());
            }
            worker_loop();
        });
    }

    void worker_loop() {
        for (;;) {
            DsaBatchTask task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [this]() {
                    return stopping_ || (!paused_ && has_work_locked());
                });
                if (stopping_) {
                    std::vector<DsaCompletedTask> cancelled;
                    for (size_t lvl = 0;
                         lvl < static_cast<size_t>(kDsaNumPriorities);
                         ++lvl) {
                        while (!tasks_[lvl].empty()) {
                            DsaCompletedTask done;
                            done.task_id = tasks_[lvl].front().task_id;
                            done.cancelled = true;
                            cancelled.push_back(done);
                            tasks_[lvl].pop_front();
                        }
                    }
                    lock.unlock();
                    {
                        std::lock_guard<std::mutex> clock(completed_mutex_);
                        for (const auto& done : cancelled) {
                            completed_.push_back(done);
                        }
                        completed_stopped_ = true;
                    }
                    completed_cv_.notify_all();
                    return;
                }
                for (size_t lvl = 0;
                     lvl < static_cast<size_t>(kDsaNumPriorities);
                     ++lvl) {
                    if (!tasks_[lvl].empty()) {
                        task = std::move(tasks_[lvl].front());
                        tasks_[lvl].pop_front();
                        break;
                    }
                }
            }
            execute_task(task);
        }
    }

    void execute_task(const DsaBatchTask& task) {
        const uint64_t t0 = monotonic_ns();
        const DsaBatchPayload& p = *task.payload;
        append_descriptors_for_entries(
            p.groups,
            task.entry_group_indices,
            task.entry_local_layers,
            p.chunk_host_ptrs,
            p.chunk_nbytes,
            p.chunk_indices,
            p.group_block_ids,
            p.chunk_skip_blocks,
            p.is_h2d,
            worker_dsts_,
            worker_srcs_,
            worker_sizes_);

        const size_t desc_count = worker_sizes_.size();
        if (queue_ctx_ != nullptr) {
            queue_ctx_->submit_and_wait(
                worker_dsts_.data(),
                worker_srcs_.data(),
                worker_sizes_.data(),
                desc_count,
                p.is_h2d && p.bar1_flush);
        } else if (simulate_cpu_copy_) {
            for (size_t i = 0; i < desc_count; ++i) {
                std::memmove(
                    reinterpret_cast<void*>(worker_dsts_[i]),
                    reinterpret_cast<const void*>(worker_srcs_[i]),
                    worker_sizes_[i]);
            }
        }
        const uint64_t elapsed_ns = monotonic_ns() - t0;

        DsaCompletedTask done;
        done.task_id = task.task_id;
        done.desc_count = static_cast<uint64_t>(desc_count);
        done.elapsed_ns = elapsed_ns;
        done.cancelled = false;
        {
            std::lock_guard<std::mutex> clock(completed_mutex_);
            completed_.push_back(done);
        }
        completed_cv_.notify_one();
    }

    std::shared_ptr<DsaQueueContext> queue_ctx_;
    std::string name_;
    bool simulate_cpu_copy_ = false;
    std::thread worker_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::array<std::deque<DsaBatchTask>, kDsaNumPriorities> tasks_;
    bool paused_ = false;
    bool stopping_ = false;
    bool stopped_ = false;
    std::mutex completed_mutex_;
    std::condition_variable completed_cv_;
    std::deque<DsaCompletedTask> completed_;
    bool completed_stopped_ = false;
    std::vector<uint64_t> worker_dsts_;
    std::vector<uint64_t> worker_srcs_;
    std::vector<size_t> worker_sizes_;
};

}  // namespace

PYBIND11_MODULE(_dsa, m) {
    m.def(
        "is_format_supported",
        &is_format_supported,
        py::arg("engine_kv_format"),
        py::arg("num_heads"));

    m.def(
        "worker_open_device",
        &worker_open_device,
        py::arg("dev_path"));
    m.def(
        "worker_close_device",
        &worker_close_device,
        py::arg("gdr_fd"));
    m.def(
        "worker_get_version",
        &worker_get_version,
        py::arg("gdr_fd"));
    m.def(
        "worker_pin_export",
        &worker_pin_export,
        py::arg("gdr_fd"),
        py::arg("storage_ptr"),
        py::arg("storage_nbytes"));
    m.def(
        "worker_unpin",
        &worker_unpin,
        py::arg("gdr_fd"),
        py::arg("mr_handle"));

    m.def(
        "server_mmap_export",
        &server_mmap_export,
        py::arg("export_fd"),
        py::arg("mapped_size"));
    m.def(
        "server_munmap_export",
        &server_munmap_export,
        py::arg("bar_addr"),
        py::arg("mapped_size"));

    py::class_<DsaGroupGeometry, std::shared_ptr<DsaGroupGeometry>>(
        m, "DsaGroupGeometry")
        .def(
            py::init<
                int,
                int,
                int,
                int,
                int,
                int,
                int,
                int,
                int,
                int,
                int,
                std::vector<uint64_t>,
                std::vector<uint64_t>,
                std::vector<uint64_t>>(),
            py::arg("engine_kv_format"),
            py::arg("kv_size"),
            py::arg("num_layers"),
            py::arg("num_blocks"),
            py::arg("block_size"),
            py::arg("num_heads"),
            py::arg("head_size"),
            py::arg("element_size"),
            py::arg("block_stride_elems"),
            py::arg("slots_per_chunk"),
            py::arg("blocks_per_window"),
            py::arg("layer_bar_addrs"),
            py::arg("layer_bar_ends"),
            py::arg("layer_offsets_in_object"))
        .def_property_readonly("engine_kv_format", &DsaGroupGeometry::engine_kv_format)
        .def_property_readonly("kv_size", &DsaGroupGeometry::kv_size)
        .def_property_readonly("num_layers", &DsaGroupGeometry::num_layers)
        .def_property_readonly("num_blocks", &DsaGroupGeometry::num_blocks)
        .def_property_readonly("block_size", &DsaGroupGeometry::block_size)
        .def_property_readonly(
            "blocks_per_window", &DsaGroupGeometry::blocks_per_window)
        .def_property_readonly("block_bytes", &DsaGroupGeometry::block_bytes)
        .def_property_readonly("block_stride", &DsaGroupGeometry::block_stride)
        .def_property_readonly("kv_stride", &DsaGroupGeometry::kv_stride)
        .def_property_readonly(
            "kv_plane_bytes", &DsaGroupGeometry::kv_plane_bytes);

    py::class_<DsaQueueContext, std::shared_ptr<DsaQueueContext>>(
        m, "DsaQueueContext")
        .def_static("try_open", &DsaQueueContext::try_open, py::arg("wq_name"))
        .def("close", &DsaQueueContext::close)
        .def_property_readonly("is_open", &DsaQueueContext::is_open)
        .def_property_readonly("wq_name", &DsaQueueContext::wq_name)
        .def_property_readonly("is_shared", &DsaQueueContext::is_shared)
        .def_property_readonly(
            "max_batch_size", &DsaQueueContext::max_batch_size)
        .def_property_readonly(
            "max_transfer_size", &DsaQueueContext::max_transfer_size);

    m.def(
        "execute_dsa_layer_major_d2h",
        &execute_dsa_layer_major_d2h,
        py::arg("queue_ctx"),
        py::arg("groups"),
        py::arg("chunk_host_ptrs"),
        py::arg("chunk_nbytes"),
        py::arg("chunk_indices"),
        py::arg("group_block_ids"),
        py::arg("chunk_skip_blocks"),
        py::call_guard<py::gil_scoped_release>());

    m.def(
        "execute_dsa_layer_batch_h2d",
        &execute_dsa_layer_batch_h2d,
        py::arg("queue_ctx"),
        py::arg("groups"),
        py::arg("batch_group_indices"),
        py::arg("batch_local_layers"),
        py::arg("chunk_host_ptrs"),
        py::arg("chunk_nbytes"),
        py::arg("chunk_indices"),
        py::arg("group_block_ids"),
        py::arg("chunk_skip_blocks"),
        py::arg("bar1_flush") = true,
        py::call_guard<py::gil_scoped_release>());

    m.def(
        "copy_batch",
        &copy_batch,
        py::arg("queue_ctx"),
        py::arg("dsts"),
        py::arg("srcs"),
        py::arg("sizes"),
        py::arg("bar1_flush") = false,
        py::call_guard<py::gil_scoped_release>());

    m.attr("PRIORITY_P0") = py::int_(kDsaPriorityP0);
    m.attr("PRIORITY_P1") = py::int_(kDsaPriorityP1);
    m.attr("PRIORITY_P2") = py::int_(kDsaPriorityP2);
    m.attr("PRIORITY_P3") = py::int_(kDsaPriorityP3);

    py::class_<DsaPriorityQueue, std::shared_ptr<DsaPriorityQueue>>(
        m, "DsaPriorityQueue")
        .def_static(
            "create",
            &DsaPriorityQueue::create,
            py::arg("queue_ctx"),
            py::arg("name") = "dsa-pq")
        .def_static(
            "create_cpu_test",
            &DsaPriorityQueue::create_cpu_test,
            py::arg("name") = "dsa-pq-test",
            py::arg("simulate_copy") = false)
        .def(
            "submit_batches",
            &DsaPriorityQueue::submit_batches,
            py::arg("groups"),
            py::arg("chunk_host_ptrs"),
            py::arg("chunk_nbytes"),
            py::arg("chunk_indices"),
            py::arg("group_block_ids"),
            py::arg("chunk_skip_blocks"),
            py::arg("is_h2d"),
            py::arg("bar1_flush"),
            py::arg("bundle_id"),
            py::arg("task_ids"),
            py::arg("priorities"),
            py::arg("sort_keys"),
            py::arg("batch_group_indices"),
            py::arg("batch_local_layers"),
            py::arg("sort_p0") = false,
            py::call_guard<py::gil_scoped_release>())
        .def(
            "promote_bundles",
            &DsaPriorityQueue::promote_bundles,
            py::arg("bundle_ids"),
            py::arg("target_priority") = kDsaPriorityP0,
            py::arg("sort_target") = true,
            py::call_guard<py::gil_scoped_release>())
        .def(
            "sort_priority_level",
            &DsaPriorityQueue::sort_priority_level,
            py::arg("priority"),
            py::call_guard<py::gil_scoped_release>())
        .def(
            "pop_completed_batch",
            &DsaPriorityQueue::pop_completed_batch,
            py::arg("max_items") = 64,
            py::call_guard<py::gil_scoped_release>())
        .def("set_paused", &DsaPriorityQueue::set_paused, py::arg("paused"))
        .def("queue_depths", &DsaPriorityQueue::queue_depths)
        .def(
            "shutdown",
            &DsaPriorityQueue::shutdown,
            py::call_guard<py::gil_scoped_release>());

    m.def(
        "build_descriptors_dry_run",
        &build_descriptors_dry_run,
        py::arg("groups"),
        py::arg("entry_group_indices"),
        py::arg("entry_local_layers"),
        py::arg("chunk_host_ptrs"),
        py::arg("chunk_nbytes"),
        py::arg("chunk_indices"),
        py::arg("group_block_ids"),
        py::arg("chunk_skip_blocks"),
        py::arg("is_h2d"));
}
