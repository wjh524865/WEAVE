#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace wasp_foundation_detail {

inline uint64_t mix_hash64(uint64_t value) {
    value ^= value >> 33;
    value *= 0xff51afd7ed558ccdULL;
    value ^= value >> 33;
    value *= 0xc4ceb9fe1a85ec53ULL;
    value ^= value >> 33;
    return value;
}

}  // namespace wasp_foundation_detail

// Open-addressed table for shared replay hot paths. Keys and values live in
// separate contiguous arrays to avoid per-entry heap allocations and padding;
// tombstones support the simulator's external-invalidation path.
template <typename K, typename V, bool PowerOfTwoCapacity = true>
class FlatHashMap {
public:
    static constexpr K EMPTY = std::numeric_limits<K>::max();
    // The simulator's VBA contract reserves the two largest key values, so
    // the second one can represent a deleted open-addressing slot.
    static constexpr K DELETED = std::numeric_limits<K>::max() - 1;

private:
    std::vector<K> keys_;
    std::vector<V> values_;
    size_t size_;
    size_t used_;
    size_t capacity_;
    size_t capacity_mask_;

    static size_t next_power_of_two(size_t value) {
        size_t result = 1;
        while (result < value) {
            if (result > std::numeric_limits<size_t>::max() / 2) {
                throw std::length_error(
                    "FlatHashMap capacity exceeds size_t power-of-two range");
            }
            result <<= 1;
        }
        return result;
    }

    static size_t normalized_capacity(size_t value) {
        value = std::max<size_t>(8, value);
        if (PowerOfTwoCapacity) {
            return next_power_of_two(value);
        }
        // Adaptive SSD metadata can contain hundreds of millions of entries.
        // Rounding that table to a power of two nearly doubles its resident
        // storage for large device geometries. Eight slots align the key array
        // to cache-line-sized byte spans while preserving the same 70% load
        // contract without the large empty tail.
        const size_t granularity = 8;
        if (value > std::numeric_limits<size_t>::max() - (granularity - 1)) {
            throw std::length_error("FlatHashMap capacity exceeds size_t range");
        }
        return ((value + granularity - 1) / granularity) * granularity;
    }

    size_t index_for(const K& key) const {
        const uint64_t hash =
            wasp_foundation_detail::mix_hash64(static_cast<uint64_t>(key));
        if (PowerOfTwoCapacity) {
            return static_cast<size_t>(hash & capacity_mask_);
        }
#if defined(__SIZEOF_INT128__)
        return static_cast<size_t>(
            (static_cast<__uint128_t>(hash) *
             static_cast<uint64_t>(capacity_)) >> 64);
#else
        return static_cast<size_t>(hash % capacity_);
#endif
    }

    size_t next_index(size_t index) const {
        if (PowerOfTwoCapacity) {
            return (index + 1) & capacity_mask_;
        }
        ++index;
        return index == capacity_ ? 0 : index;
    }

    void insert_without_growth(const K& key, const V& value) {
        size_t index = index_for(key);
        while (keys_[index] != EMPTY) {
            index = next_index(index);
        }
        keys_[index] = key;
        values_[index] = value;
        ++size_;
        ++used_;
    }

    void rehash(size_t new_capacity) {
        std::vector<K> old_keys;
        std::vector<V> old_values;
        old_keys.swap(keys_);
        old_values.swap(values_);
        const size_t old_capacity = capacity_;

        capacity_ = normalized_capacity(new_capacity);
        capacity_mask_ = PowerOfTwoCapacity ? capacity_ - 1 : 0;
        keys_.assign(capacity_, EMPTY);
        values_.resize(capacity_);
        size_ = 0;
        used_ = 0;

        for (size_t index = 0; index < old_capacity; ++index) {
            if (old_keys[index] != EMPTY && old_keys[index] != DELETED) {
                insert_without_growth(old_keys[index], old_values[index]);
            }
        }
    }

public:
    FlatHashMap()
        : size_(0), used_(0), capacity_(0), capacity_mask_(0) {}

    void reserve(size_t entries) {
        if (entries == 0) {
            return;
        }
        const size_t max_size = std::numeric_limits<size_t>::max();
        const size_t needed = entries > ((max_size - 6) / 10)
                                  ? max_size
                                  : (entries * 10 + 6) / 7;
        const size_t target = normalized_capacity(needed);
        if (target > capacity_) {
            rehash(target);
        }
    }

    V* find(const K& key) {
        if (capacity_ == 0) {
            return nullptr;
        }
        size_t index = index_for(key);
        const size_t start = index;
        do {
            if (keys_[index] == EMPTY) {
                return nullptr;
            }
            if (keys_[index] == key) {
                return &values_[index];
            }
            index = next_index(index);
        } while (index != start);
        return nullptr;
    }

    const V* find(const K& key) const {
        if (capacity_ == 0) {
            return nullptr;
        }
        size_t index = index_for(key);
        const size_t start = index;
        do {
            if (keys_[index] == EMPTY) {
                return nullptr;
            }
            if (keys_[index] == key) {
                return &values_[index];
            }
            index = next_index(index);
        } while (index != start);
        return nullptr;
    }

    V& operator[](const K& key) {
        if (key == EMPTY || key == DELETED) {
            throw std::invalid_argument("FlatHashMap key is reserved");
        }
        if (capacity_ == 0) {
            rehash(8);
        } else {
            V* existing = find(key);
            if (existing != nullptr) {
                return *existing;
            }
            const size_t growth_size =
                (capacity_ / 10) * 7 + ((capacity_ % 10) * 7) / 10;
            if (used_ >= growth_size) {
                if (size_ * 10 <= capacity_ * 4) {
                    rehash(capacity_);
                } else {
                    if (capacity_ > std::numeric_limits<size_t>::max() / 2) {
                        throw std::length_error(
                            "FlatHashMap cannot double its capacity");
                    }
                    rehash(capacity_ * 2);
                }
            }
        }
        return insert_or_find_without_growth(key);
    }

private:
    V& insert_or_find_without_growth(const K& key) {
        size_t index = index_for(key);
        size_t first_deleted = capacity_;
        while (keys_[index] != EMPTY) {
            if (keys_[index] == key) {
                return values_[index];
            }
            if (keys_[index] == DELETED && first_deleted == capacity_) {
                first_deleted = index;
            }
            index = next_index(index);
        }
        if (first_deleted != capacity_) {
            index = first_deleted;
        } else {
            ++used_;
        }
        keys_[index] = key;
        values_[index] = V();
        ++size_;
        return values_[index];
    }

public:
    bool erase(const K& key) {
        if (capacity_ == 0 || key == EMPTY || key == DELETED) {
            return false;
        }
        size_t index = index_for(key);
        const size_t start = index;
        do {
            if (keys_[index] == EMPTY) {
                return false;
            }
            if (keys_[index] == key) {
                keys_[index] = DELETED;
                values_[index] = V();
                --size_;
                return true;
            }
            index = next_index(index);
        } while (index != start);
        return false;
    }

    template <typename Visitor>
    void for_each(Visitor visitor) const {
        for (size_t index = 0; index < capacity_; ++index) {
            if (keys_[index] != EMPTY && keys_[index] != DELETED) {
                visitor(keys_[index], values_[index]);
            }
        }
    }

    size_t size() const {
        return size_;
    }

    size_t capacity() const {
        return capacity_;
    }

    uint64_t estimated_bytes() const {
        return static_cast<uint64_t>(capacity_) *
               static_cast<uint64_t>(sizeof(K) + sizeof(V));
    }
};

template <typename K, typename V, bool PowerOfTwoCapacity>
constexpr K FlatHashMap<K, V, PowerOfTwoCapacity>::EMPTY;

template <typename K, typename V, bool PowerOfTwoCapacity>
constexpr K FlatHashMap<K, V, PowerOfTwoCapacity>::DELETED;
