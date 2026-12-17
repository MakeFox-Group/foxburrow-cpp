#pragma once

// A map that keeps its entries in recency order, most recent first. Bounded by count, it forgets its least
// recently used entry first; unbounded (LruMap::Unbounded), it never forgets on its own and its owner evicts
// by its own rule, oldest first (the host model pools: bytes, pins and unload hooks). Not thread-safe: the
// owner locks around it. Used by the plan system's memo and template entries (plan_cache.cpp), the operator
// cache (plan_operator.cpp), the VEDA memo (h3_veda.cpp) and the host model pools (model_cache.cpp).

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
    struct Unbounded {};
    explicit LruMap(std::size_t capacity) : capacity_(capacity) {
        if (capacity_ == 0) throw std::invalid_argument("LruMap: capacity must be positive");
    }
    explicit LruMap(Unbounded) : capacity_(0) {}

    // The value, made the most recent; null when absent.
    Value* find(const Key& key) {
        const auto it = index_.find(key);
        if (it == index_.end()) return nullptr;
        order_.splice(order_.begin(), order_, it->second);
        return &it->second->second;
    }
    // The value, its recency untouched; null when absent.
    Value* peek(const Key& key) {
        const auto it = index_.find(key);
        return it == index_.end() ? nullptr : &it->second->second;
    }
    const Value* peek(const Key& key) const {
        const auto it = index_.find(key);
        return it == index_.end() ? nullptr : &it->second->second;
    }
    bool contains(const Key& key) const { return index_.contains(key); }
    // Makes an entry the most recent; false when absent.
    bool touch(const Key& key) {
        const auto it = index_.find(key);
        if (it == index_.end()) return false;
        order_.splice(order_.begin(), order_, it->second);
        return true;
    }

    // Inserts or replaces, as the most recent; the least recent entry beyond the capacity is forgotten.
    Value& put(const Key& key, Value value) {
        if (const auto it = index_.find(key); it != index_.end()) {
            it->second->second = std::move(value);
            order_.splice(order_.begin(), order_, it->second);
            return it->second->second;
        }
        return insert_front(key, std::move(value));
    }
    // Inserts as the most recent when absent (an entry present is neither replaced nor touched): the entry,
    // and whether it was inserted.
    std::pair<Value*, bool> emplace(const Key& key, Value value) {
        if (const auto it = index_.find(key); it != index_.end()) return {&it->second->second, false};
        return {&insert_front(key, std::move(value)), true};
    }

    void erase(const Key& key) {
        if (const auto it = index_.find(key); it != index_.end()) {
            order_.erase(it->second);
            index_.erase(it);
        }
    }
    // Erases every entry `should_erase(key, value)` says to (most recent first); the count erased.
    template <class Predicate>
    std::size_t erase_if(Predicate&& should_erase) {
        std::size_t erased = 0;
        for (auto it = order_.begin(); it != order_.end();) {
            if (!should_erase(it->first, it->second)) { ++it; continue; }
            index_.erase(it->first);
            it = order_.erase(it);
            ++erased;
        }
        return erased;
    }

    std::size_t size() const noexcept { return order_.size(); }

    // Visits every entry (most recent first) without touching the order.
    template <class Visit>
    void for_each(Visit&& visit) const {
        for (const auto& [key, value] : order_) visit(key, value);
    }
    // The oldest entry's key `match(key, value)` accepts, without touching the order; null when none does.
    template <class Match>
    const Key* find_oldest_if(Match&& match) const {
        for (auto it = order_.rbegin(); it != order_.rend(); ++it)
            if (match(it->first, it->second)) return &it->first;
        return nullptr;
    }

private:
    Value& insert_front(const Key& key, Value value) {
        order_.emplace_front(key, std::move(value));
        try {
            index_.emplace(key, order_.begin());
        } catch (...) {
            order_.pop_front();
            throw;
        }
        if (capacity_ && order_.size() > capacity_) {
            index_.erase(order_.back().first);
            order_.pop_back();
        }
        return order_.front().second;
    }

    std::size_t capacity_;   // (0: unbounded)
    std::list<std::pair<Key, Value>> order_;   // most recent first
    std::unordered_map<Key, typename std::list<std::pair<Key, Value>>::iterator, Hash, Equal> index_;
};

}  // namespace foxburrow
