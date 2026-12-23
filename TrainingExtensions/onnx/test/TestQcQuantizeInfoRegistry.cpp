// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

#include "QcQuantizeInfoRegistry.h"
#include "gtest/gtest.h"

#include <cstdint>
#include <memory>

TEST(TestQcQuantizeInfoRegistry, RegisterLookupUnregisterRoundTrip)
{
    auto info     = std::make_shared<QcQuantizeInfo>();
    info->name    = "conv_out";
    info->enabled = true;

    const int64_t handle = registerQcQuantizeInfo(info);
    EXPECT_GT(handle, 0);
    EXPECT_NE(handle, reinterpret_cast<int64_t>(info.get()));

    auto resolved = lookupQcQuantizeInfo(handle);
    ASSERT_NE(resolved, nullptr);
    EXPECT_EQ(resolved.get(), info.get());
    EXPECT_EQ(resolved->name, "conv_out");

    unregisterQcQuantizeInfo(handle);
    EXPECT_EQ(lookupQcQuantizeInfo(handle), nullptr);
    // Already-resolved shared_ptr stays alive even after unregistration.
    EXPECT_EQ(resolved->name, "conv_out");
}

TEST(TestQcQuantizeInfoRegistry, RejectsForgedNullRawPointerAndExpiredHandles)
{
    EXPECT_EQ(registerQcQuantizeInfo(nullptr), 0);
    EXPECT_EQ(lookupQcQuantizeInfo(0), nullptr);
    EXPECT_EQ(lookupQcQuantizeInfo(-1), nullptr);
    EXPECT_EQ(lookupQcQuantizeInfo(0x4141414141414141LL), nullptr);

    // Passing a raw memory address must not resolve to an object.
    auto live = std::make_shared<QcQuantizeInfo>();
    EXPECT_EQ(lookupQcQuantizeInfo(reinterpret_cast<int64_t>(live.get())), nullptr);

    // Expired weak_ptr entries must return nullptr even without explicit unregistration.
    int64_t expiredHandle = 0;
    {
        auto transient = std::make_shared<QcQuantizeInfo>();
        expiredHandle  = registerQcQuantizeInfo(transient);
        ASSERT_NE(lookupQcQuantizeInfo(expiredHandle), nullptr);
    }
    EXPECT_EQ(lookupQcQuantizeInfo(expiredHandle), nullptr);
}
