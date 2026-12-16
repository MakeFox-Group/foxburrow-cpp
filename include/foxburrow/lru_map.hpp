#pragma once

// A map bounded by count that forgets its least recently used entry first. Not thread-safe: the owner
// locks around it. Used by the plan system's memo and template entries (plan_cache.cpp) and operator cache
// (plan_operator.cpp).

#include <cstddef>
#include <functional>
#include <list>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace foxburrow {

template <class Key, class Value, class Hash = std::hash<Key>, class Equal = std::equal_to<Key>>
class LruMap {
public:
    explicit LruMap(std::size_t capacity) : capacity_(capacity) {
        if (capacity_ == 0) throw std::invalid_argument("LruMap: capacity must be positive");
    }

    // The value, made the most recent; null when absent.
    Value* find(const Key& key) {
        const auto it = index_.find(key);
        if (it == index_.end()) return nullptr;
        order_.splice(order_.begin(), order_, it->second);
        return &it->second->second;
    }

    // Inserts or replaces, as the most recent; the least recent entry beyond the capacity is forgotten.
    Value& put(const Key& key, Value value) {
        if (const auto it = index_.find(key); it != index_.end()) {
            it->second->second = std::move(value);
            order_.splice(order_.begin(), order_, it->second);
            return it->second->second;
        }
        order_.emplace_front(key, std::move(value));
        index_.emplace(key, order_.begin());
        if (order_.size() > capacity_) {
            index_.erase(order_.back().first);
            order_.pop_back();
        }
        return order_.front().second;
    }

    void erase(const Key& key) {
        if (const auto it = index_.find(key); it != index_.end()) {
            order_.erase(it->second);
            index_.erase(it);
        }
    }

    std::size_t size() const noexcept { return order_.size(); }

    // Visits every entry (most recent first) without touching the order.
    template <class Visit>
    void for_each(Visit&& visit) const {
        for (const auto& [key, value] : order_) visit(key, value);
    }

private:
    std::size_t capacity_;
    std::list<std::pair<Key, Value>> order_;   // most recent first
    std::unordered_map<Key, typename std::list<std::pair<Key, Value>>::iterator, Hash, Equal> index_;
};

}  // namespace foxburrow
