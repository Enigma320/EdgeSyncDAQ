/** @file spsc_ring_buffer.hpp
 *  @brief Fixed-capacity wait-free single-producer single-consumer queue.
 */
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace edgesyncdaq {

/** @brief Cache-line-padded bounded SPSC ring with no hot-path allocation.
 *
 *  @tparam T Trivially copyable element type.
 *  @tparam Capacity Power-of-two slot count.
 */
template <typename T, std::size_t Capacity>
class SpscRingBuffer {
public:
    static_assert((Capacity & (Capacity - 1U)) == 0U,
                  "SPSC capacity must be a power of two");
    static_assert(std::is_trivially_copyable_v<T>,
                  "SPSC element must be trivially copyable");

    /** @brief Number of slots in the queue. */
    static constexpr std::size_t capacity() { return Capacity; }

    /** @brief Producer push. Returns false when full. */
    bool try_push(const T& value) noexcept {
        const std::size_t head = head_.load(std::memory_order_relaxed);
        const std::size_t tail = tail_.load(std::memory_order_acquire);
        if (head - tail >= Capacity) {
            return false;
        }
        buffer_[head & kMask] = value;
        head_.store(head + 1U, std::memory_order_release);
        return true;
    }

    /** @brief Consumer pop. Returns false when empty. */
    bool try_pop(T& out) noexcept {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        const std::size_t head = head_.load(std::memory_order_acquire);
        if (tail == head) {
            return false;
        }
        out = buffer_[tail & kMask];
        tail_.store(tail + 1U, std::memory_order_release);
        return true;
    }

    /** @brief Approximate number of queued elements. */
    std::size_t size() const noexcept {
        const std::size_t head = head_.load(std::memory_order_acquire);
        const std::size_t tail = tail_.load(std::memory_order_acquire);
        return head >= tail ? head - tail : 0U;
    }

    /** @brief True when no elements are queued. */
    bool empty() const noexcept { return size() == 0U; }

    /** @brief Reset indices. Valid only while no producer/consumer is active. */
    void clear() noexcept {
        head_.store(0U, std::memory_order_relaxed);
        tail_.store(0U, std::memory_order_relaxed);
    }

private:
    static constexpr std::size_t kMask = Capacity - 1U;
    alignas(64) std::atomic<std::size_t> head_{0U};
    alignas(64) std::atomic<std::size_t> tail_{0U};
    alignas(64) std::array<T, Capacity> buffer_{};
};

}  // namespace edgesyncdaq
