// SPDX-License-Identifier: BSL-1.0
// Fixed-capacity, stack-resident vector for the recursive hot path (no heap allocation).
#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <type_traits>

namespace negamix {

template <class T, std::size_t Capacity>
class static_vector {
    static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>,
                  "static_vector holds trivially copyable value types only");

public:
    using value_type = T;
    using size_type = std::size_t;

    static constexpr size_type capacity() noexcept { return Capacity; }
    constexpr size_type size() const noexcept { return size_; }
    constexpr bool empty() const noexcept { return size_ == 0; }
    constexpr void clear() noexcept { size_ = 0; }

    constexpr void push_back(const T& value) noexcept {
        assert(size_ < Capacity);
        data_[size_++] = value;
    }

    constexpr T& operator[](size_type i) noexcept { return data_[i]; }
    constexpr const T& operator[](size_type i) const noexcept { return data_[i]; }
    constexpr T* begin() noexcept { return data_.data(); }
    constexpr T* end() noexcept { return data_.data() + size_; }
    constexpr const T* begin() const noexcept { return data_.data(); }
    constexpr const T* end() const noexcept { return data_.data() + size_; }

private:
    std::array<T, Capacity> data_;  // intentionally uninitialized storage of trivial values
    size_type size_ = 0;
};

}  // namespace negamix
