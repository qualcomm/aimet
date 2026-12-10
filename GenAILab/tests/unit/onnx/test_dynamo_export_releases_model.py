# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""A dynamo export must not keep the module it exported alive."""

import gc
import weakref

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnxscript")

import torch.nn as nn  # noqa: E402

from GenAILab.qai_hub_lm.backends.onnx.export_utils import (  # noqa: E402
    ONNX_OPSET_VERSION,
    _dynamo_export,
)


class _CondExpert(nn.Module):
    """One expert behind a torch.cond, as predicated MoE experts are exported."""

    def __init__(self, d=8):
        super().__init__()
        self.expert = nn.Linear(d, d, bias=False)

    def forward(self, x):
        def taken(h):
            return self.expert(h)

        def skipped(h):
            return h.clone()

        return torch.cond(x.sum() > 0, taken, skipped, (x,))


def test_export_releases_the_exported_module(tmp_path):
    model = _CondExpert().eval()
    alive = weakref.ref(model)
    weight_alive = weakref.ref(model.expert.weight)

    _dynamo_export(
        model,
        (torch.randn(2, 8),),
        str(tmp_path / "model.onnx"),
        input_names=["x"],
        output_names=["y"],
        opset_version=ONNX_OPSET_VERSION,
    )
    del model
    gc.collect()

    assert alive() is None
    assert weight_alive() is None
