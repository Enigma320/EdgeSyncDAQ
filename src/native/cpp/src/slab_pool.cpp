/** @file slab_pool.cpp
 *  @brief Page-aligned pre-faulted RAII frame buffer pool.
 */
#include "edgesyncdaq/slab_pool.hpp"

#include <cstring>

namespace edgesyncdaq {

SlabPool::SlabPool(std::size_t slot_size, std::size_t slot_count)
    : slot_count_(slot_count) {
    if (slot_size == 0U || slot_count == 0U) {
        return;
    }
    constexpr std::size_t kAlignment = 4096U;
    slot_size_ = ((slot_size + kAlignment - 1U) / kAlignment) * kAlignment;
    if (slot_size_ > static_cast<std::size_t>(-1) / slot_count_) {
        slot_size_ = 0U;
        slot_count_ = 0U;
        return;
    }
    const std::size_t total = slot_size_ * slot_count_;
    void* raw = nullptr;
    if (posix_memalign(&raw, kAlignment, total) != 0 || raw == nullptr) {
        slot_size_ = 0U;
        slot_count_ = 0U;
        return;
    }
    memory_ = static_cast<std::uint8_t*>(raw);
    std::memset(memory_, 0, total);
    // Touch each page explicitly so the first capture write never faults.
    volatile std::uint8_t* pages = memory_;
    for (std::size_t offset = 0U; offset < total; offset += kAlignment) {
        pages[offset] = pages[offset];
    }
    free_list_.reserve(slot_count_);
    in_use_.assign(slot_count_, false);
    for (std::size_t index = slot_count_; index > 0U; --index) {
        free_list_.push_back(index - 1U);
    }
}

SlabPool::~SlabPool() {
    std::free(memory_);
    memory_ = nullptr;
}

SlabPool::Handle SlabPool::acquire() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (free_list_.empty()) {
        return Handle();
    }
    const std::size_t index = free_list_.back();
    free_list_.pop_back();
    in_use_[index] = true;
    return Handle(this, index);
}

void SlabPool::release(std::size_t index) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (index >= slot_count_ || !in_use_[index]) {
        return;
    }
    in_use_[index] = false;
    free_list_.push_back(index);
}

std::size_t SlabPool::free_count() const {
    std::lock_guard<std::mutex> lock(const_cast<std::mutex&>(mutex_));
    return free_list_.size();
}

}  // namespace edgesyncdaq
