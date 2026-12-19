// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

#include "QcQuantizeInfoRegistry.h"

#include <mutex>
#include <random>
#include <unordered_map>

namespace
{

struct QuantizeInfoRegistry
{
    std::mutex mutex;
    std::unordered_map<int64_t, std::weak_ptr<QcQuantizeInfo>> entries;
    std::mt19937_64 rng;

    QuantizeInfoRegistry()
    {
        std::random_device rd;
        std::seed_seq seed {rd(), rd(), rd(), rd()};
        rng.seed(seed);
    }

    int64_t nextHandleLocked()
    {
        constexpr uint64_t kPositiveMask = 0x7fffffffffffffffULL;
        int64_t handle                   = 0;
        do
        {
            handle = static_cast<int64_t>(rng() & kPositiveMask);
        } while (handle <= 0 || entries.find(handle) != entries.end());
        return handle;
    }
};

QuantizeInfoRegistry& getRegistry()
{
    // Intentionally leaked so teardown of static objects across Python/C++
    // shutdown cannot race with __dealloc__ calling unregisterQcQuantizeInfo.
    static auto* registry = new QuantizeInfoRegistry();
    return *registry;
}

}   // namespace

int64_t registerQcQuantizeInfo(std::shared_ptr<QcQuantizeInfo> info)
{
    if (!info)
    {
        return 0;
    }
    auto& registry = getRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    const int64_t handle = registry.nextHandleLocked();
    registry.entries.emplace(handle, std::move(info));
    return handle;
}

void unregisterQcQuantizeInfo(int64_t handle)
{
    if (handle <= 0)
    {
        return;
    }
    auto& registry = getRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    registry.entries.erase(handle);
}

std::shared_ptr<QcQuantizeInfo> lookupQcQuantizeInfo(int64_t handle)
{
    if (handle <= 0)
    {
        return nullptr;
    }
    auto& registry = getRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    auto it = registry.entries.find(handle);
    if (it == registry.entries.end())
    {
        return nullptr;
    }
    auto locked = it->second.lock();
    if (!locked)
    {
        registry.entries.erase(it);
        return nullptr;
    }
    return locked;
}
