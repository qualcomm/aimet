# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Wall-clock timing helpers for the runners' progress logs."""

import contextlib
import time


def format_duration(seconds: float) -> str:
    """Format seconds as ``1h02m03s``, or ``2m03s`` under an hour."""
    minutes, secs = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m{secs:02d}s" if hours else f"{minutes}m{secs:02d}s"


@contextlib.contextmanager
def log_wall_clock(step: str, model_id: str):
    """Print how long the body took, in wall clock time, if it completes.

    E.g. ``[timing] Created quantsim for Qwen/Qwen4-35B-A3B in 14m55s wall clock``.
    """
    start = time.perf_counter()
    yield
    print(
        f"  [timing] {step} for {model_id} in "
        f"{format_duration(time.perf_counter() - start)} wall clock"
    )
