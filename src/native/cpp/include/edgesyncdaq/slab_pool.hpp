/** @file slab_pool.hpp
 *  @brief Page-aligned pre-faulted RAII frame buffer pool.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

namespace edgesyncdaq {

/** @brief Pre-allocated 4096-byte aligned frame slot pool.
 *
 *  The pool performs one allocation at construction and faults every page.
 *  Acquire and release never allocate; handles return slots on destruction.
 */
class SlabPool {
public:
    class Handle;

    /** @brief Allocate a pre-faulted pool.
     *  @param slot_size Minimum bytes per slot; rounded up to 4096.
     *  @param slot_count Number of slots.
     */
    explicit SlabPool(std::size_t slot_size, std::size_t slot_count);
    ~SlabPool();

    SlabPool(const SlabPool&) = delete;
    SlabPool& operator=(const SlabPool&) = delete;

    /** @brief Acquire one slot; returns invalid handle when exhausted. */
    Handle acquire();

    /** @brief Return a slot index to the free list. */
    void release(std::size_t index);

    /** @brief True when the allocation succeeded. */
    bool valid() const noexcept { return memory_ != nullptr; }
    /** @brief Slot payload capacity in bytes. */
    std::size_t slot_size() const noexcept { return slot_size_; }
    /** @brief Number of slots in the pool. */
    std::size_t slot_count() const noexcept { return slot_count_; }
    /** @brief Number of free slots. */
    std::size_t free_count() const;
    /** @brief Total pre-faulted bytes. */
    std::size_t total_bytes() const noexcept { return slot_size_ * slot_count_; }
    /** @brief Base pointer for a slot. */
    std::uint8_t* slot_data(std::size_t index) const noexcept {
        return memory_ + index * slot_size_;
    }

private:
    std::size_t slot_size_ = 0U;
    std::size_t slot_count_ = 0U;
    std::uint8_t* memory_ = nullptr;
    std::vector<std::size_t> free_list_;
    std::vector<bool> in_use_;
    std::mutex mutex_;
};

/** @brief Move-only RAII ownership of one slab slot. */
class SlabPool::Handle {
public:
    Handle() = default;
    Handle(SlabPool* pool, std::size_t index) : pool_(pool), index_(index) {}
    ~Handle() { reset(); }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;

    Handle(Handle&& other) noexcept : pool_(other.pool_), index_(other.index_) {
        other.pool_ = nullptr;
        other.index_ = 0U;
    }
    Handle& operator=(Handle&& other) noexcept {
        if (this != &other) {
            reset();
            pool_ = other.pool_;
            index_ = other.index_;
            other.pool_ = nullptr;
            other.index_ = 0U;
        }
        return *this;
    }

    /** @brief True when a slot is held. */
    explicit operator bool() const noexcept { return pool_ != nullptr; }
    /** @brief Return the slot payload pointer. */
    std::uint8_t* data() const noexcept {
        return pool_ == nullptr ? nullptr : pool_->slot_data(index_);
    }
    /** @brief Return slot capacity. */
    std::size_t size() const noexcept {
        return pool_ == nullptr ? 0U : pool_->slot_size();
    }
    /** @brief Slot index. */
    std::size_t index() const noexcept { return index_; }
    /** @brief Release ownership without returning the slot to the pool. */
    std::size_t detach() noexcept {
        const std::size_t index = index_;
        pool_ = nullptr;
        index_ = 0U;
        return index;
    }
    /** @brief Return the slot to its pool. */
    void reset() noexcept {
        if (pool_ != nullptr) {
            pool_->release(index_);
            pool_ = nullptr;
            index_ = 0U;
        }
    }

private:
    SlabPool* pool_ = nullptr;
    std::size_t index_ = 0U;
};

}  // namespace edgesyncdaq
