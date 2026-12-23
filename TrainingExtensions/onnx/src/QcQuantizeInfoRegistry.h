// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "QcQuantizeInfo.h"
#include <cstdint>
#include <memory>

#if defined(_WIN32)
#ifdef AIMET_ONNX_OPS_EXPORTS
#define AIMET_ONNX_OPS_API __declspec(dllexport)
#else
#define AIMET_ONNX_OPS_API __declspec(dllimport)
#endif
#else
#define AIMET_ONNX_OPS_API __attribute__((visibility("default")))
#endif

/**
 * Register a live QcQuantizeInfo object and return an opaque, process-local
 * handle suitable for storing in a QcQuantizeOp node's `quant_info` attribute.
 * Returns 0 if `info` is null.
 */
AIMET_ONNX_OPS_API int64_t registerQcQuantizeInfo(std::shared_ptr<QcQuantizeInfo> info);

/**
 * Unregister a previously registered handle. Safe to call with 0 or an
 * already-unregistered handle.
 */
AIMET_ONNX_OPS_API void unregisterQcQuantizeInfo(int64_t handle);

/**
 * Resolve an opaque handle back to its live QcQuantizeInfo object.
 * Returns nullptr if `handle` is 0, unknown, or refers to an expired object.
 */
AIMET_ONNX_OPS_API std::shared_ptr<QcQuantizeInfo> lookupQcQuantizeInfo(int64_t handle);
