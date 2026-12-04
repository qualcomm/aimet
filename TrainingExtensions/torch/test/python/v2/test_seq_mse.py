# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

# /usr/bin/env python

import types
import itertools
import copy
import json
import pytest
from unittest.mock import MagicMock
import tempfile
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from aimet_torch.common.defs import QuantScheme
from aimet_torch.utils import create_fake_data_loader

import aimet_torch
from aimet_torch.v2.utils import patch_attr
from aimet_torch.v2.quantsim import QuantizationSimModel
from aimet_torch.v2.quantsim.config_utils import (
    set_grouped_blockwise_quantization_for_weights,
    set_blockwise_quantization_for_weights,
)
from aimet_torch.v2.nn import QuantizationMixin, QuantizedLinear
from aimet_torch.v2.quantization.affine import QuantizeDequantize
from aimet_torch.v2.seq_mse import (
    apply_seq_mse,
    get_candidates,
    optimize_module,
    SeqMseParams,
    SequentialMse,
)
from .models_.mnist_torch_model import Net


@pytest.fixture(scope="session")
def dummy_input():
    return torch.randn((1, 1, 28, 28))


@pytest.fixture(scope="session")
def unlabeled_data_loader(dummy_input):
    class MyDataset(Dataset):
        def __init__(self, data):
            self.data = data

        def __getitem__(self, index):
            return self.data[index]

        def __len__(self):
            return len(self.data)

    dataset = MyDataset([dummy_input[0, :] for _ in range(32)])
    return DataLoader(dataset)


def calibrate(model, inputs):
    if isinstance(inputs, torch.Tensor):
        inputs = [inputs]

    model.eval()
    with torch.no_grad():
        model(*inputs)


def save_config_file_for_checkpoints(target_dir: Path) -> Path:
    checkpoints_config = {
        "grouped_modules": {
            "0": ["conv1", "bn1", "relu1", "maxpool"],
            "1": ["conv2", "bn2", "relu2"],
            "2": ["conv3", "relu3", "avgpool"],
            "3": ["conv4", "flatten", "fc1", "fc2"],
        },
        "include_static_inputs": ["False", "False", "False", "False"],
        "cache_on_cpu": "False",
    }

    target_file = Path(target_dir, "test_checkpoints.json")
    with open(target_file, "w") as f:
        json.dump(checkpoints_config, f)
    return target_file


def run_n_time_then_stop(func: callable, n: int):
    def f(*args, **kwargs):
        if f._count >= n:
            raise StopIteration
        func(*args, **kwargs)
        f._count += 1

    f._count = 0
    return f


class SplittableModel(torch.nn.Module):
    """Use this model for unit testing purposes. Expect input shape (1, 3, 32, 32)"""

    def __init__(self):
        super(SplittableModel, self).__init__()
        self.conv1 = torch.nn.Conv2d(
            3, 32, kernel_size=2, stride=2, padding=2, bias=False
        )
        self.bn1 = torch.nn.BatchNorm2d(32)
        self.relu1 = torch.nn.ReLU(inplace=True)
        self.maxpool = torch.nn.MaxPool2d(kernel_size=2, stride=2, padding=1)
        self.conv2 = torch.nn.Conv2d(
            32, 16, kernel_size=2, stride=2, padding=2, bias=False
        )
        self.bn2 = torch.nn.BatchNorm2d(16)
        self.relu2 = torch.nn.ReLU(inplace=True)
        self.conv3 = torch.nn.Conv2d(
            16, 8, kernel_size=2, stride=2, padding=2, bias=False
        )
        self.relu3 = torch.nn.ReLU(inplace=True)
        self.avgpool = torch.nn.AvgPool2d(3, stride=1)
        self.conv4 = torch.nn.Conv2d(
            8, 4, kernel_size=2, stride=2, padding=2, bias=True
        )
        self.flatten = torch.nn.Flatten()
        self.fc1 = torch.nn.Linear(36, 12)
        self.fc2 = torch.nn.Linear(12, 10)

    def forward(self, *inputs):
        x = self.conv1(inputs[0])
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.maxpool(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.conv3(x)
        x = self.relu3(x)
        x = self.avgpool(x)
        x = self.conv4(x)
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.fc2(x)
        return x


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


class TestSeqMse:
    def test_seq_mse(self):
        """test get_candidates()"""
        linear = torch.nn.Linear(2, 4)
        x_max = torch.max(linear.weight.abs(), dim=1)[0]
        x_min = None
        candidates = get_candidates(20, x_max, x_min)
        for cand_max, cand_min in candidates:
            assert list(cand_max.size())[0] == linear.out_features
            assert list(cand_min.size())[0] == linear.out_features

    @pytest.mark.parametrize(
        "quantizer_shape, block_size",
        [[[], None], [[128, 1], None], [[128, 8], [-1, -1]]],
    )
    @pytest.mark.parametrize("param_bw", [4, 16])
    @pytest.mark.parametrize("loss_fn", ["mse", "l1", "sqnr"])
    @pytest.mark.parametrize("qparam_requires_grad", [True, False])
    def test_optimize_module_linear(
        self, quantizer_shape, block_size, param_bw, loss_fn, qparam_requires_grad
    ):
        """test optimize module for linear"""
        linear = torch.nn.Linear(64, 128)
        wrapper = QuantizationMixin.from_module(linear)

        wrapper.param_quantizers["weight"] = QuantizeDequantize(
            shape=quantizer_shape,
            bitwidth=param_bw,
            symmetric=True,
            block_size=block_size,
        )
        wrapper.param_quantizers["weight"].min.requires_grad = qparam_requires_grad
        wrapper.param_quantizers["weight"].max.requires_grad = qparam_requires_grad

        xq = torch.randn(32, 4, 32, 64)
        with wrapper.param_quantizers["weight"].compute_encodings():
            _ = wrapper.param_quantizers["weight"](wrapper.weight.data)
        before = wrapper.param_quantizers["weight"].get_encodings()
        params = SeqMseParams(num_batches=32, loss_fn=loss_fn)
        optimize_module(wrapper, xq, xq, params)
        after = wrapper.param_quantizers["weight"].get_encodings()

        # If we use higher param_bw (for example 16, 31), then it should always choose larger candidates so
        # before and after param encodings should be almost same.
        if param_bw >= 16:
            assert torch.allclose(before.min, after.min, rtol=1e-4)
            assert torch.allclose(before.max, after.max, rtol=1e-4)
        else:
            assert not torch.allclose(before.min, after.min)
            assert not torch.allclose(before.max, after.max)

    @pytest.mark.parametrize("loss_fn", ["mse", "l1", "sqnr"])
    def test_optimize_module_per_tensor_minimizes_total_loss(self, loss_fn):
        """
        Given: A Linear with a 4-bit per-tensor weight quantizer, and one output channel with an
               outlier that wants the full range while every other channel wants a smaller one
        When: optimize_module is run
        Then: It picks the single candidate with the lowest loss summed over all channels, not
              the largest of the candidates each channel would pick on its own
        """
        torch.manual_seed(0)
        linear = torch.nn.Linear(64, 32)
        with torch.no_grad():
            linear.weight.mul_(0.1)
            # Large enough that channel 0 alone picks the full range, small enough that
            # clipping it costs less in total than coarse steps on every other channel
            linear.weight[0, 0] = 0.4
        wrapper = QuantizationMixin.from_module(linear)
        quantizer = QuantizeDequantize(shape=(), bitwidth=4, symmetric=True)
        wrapper.param_quantizers["weight"] = quantizer
        with quantizer.compute_encodings():
            _ = quantizer(wrapper.weight.data)

        x = torch.randn(4, 16, 64)
        params = SeqMseParams(num_batches=4, num_candidates=20, loss_fn=loss_fn)
        min_tensor, max_tensor = quantizer.get_min(), quantizer.get_max()

        # Brute force: total loss of every candidate, summed over channels and batches
        total_losses = []
        for i in range(params.num_candidates):
            cand_min, cand_max = SequentialMse._get_candidate(
                i, params.num_candidates, min_tensor, max_tensor
            )
            SequentialMse.compute_param_encodings(quantizer, cand_min, cand_max)
            wq = SequentialMse._get_quantized_weight(wrapper)
            with torch.no_grad():
                total_losses.append(
                    sum(
                        SequentialMse._compute_loss(
                            wrapper, batch, batch, wrapper.weight, wq, params
                        ).sum()
                        for batch in x
                    )
                )
        best = int(torch.stack(total_losses).argmin())
        assert best != params.num_candidates - 1, (
            "test setup: the largest candidate should not be the best"
        )
        expected_min, expected_max = SequentialMse._get_candidate(
            best, params.num_candidates, min_tensor, max_tensor
        )
        SequentialMse.compute_param_encodings(quantizer, min_tensor, max_tensor)

        optimize_module(wrapper, x, x, params)

        after = quantizer.get_encodings()
        assert torch.allclose(after.max, expected_max, rtol=1e-4)
        assert torch.allclose(after.min, expected_min, rtol=1e-4)

    @pytest.mark.parametrize(
        "quantizer_shape, block_size",
        [[[], None], [[128, 1], None], [[128, 8], [-1, -1]]],
    )
    @pytest.mark.parametrize("zero_point_shift", [0.0, 0.5])
    def test_optimize_module_preserves_zero_point_shift(
        self, quantizer_shape, block_size, zero_point_shift
    ):
        """
        When: optimize_module is run with a single candidate (i.e. the original range)
        Then: Scale and quantized weight should be unchanged, including for zero_point_shift=0.5
        """
        linear = torch.nn.Linear(64, 128)
        wrapper = QuantizationMixin.from_module(linear)
        qtzr = QuantizeDequantize(
            shape=quantizer_shape,
            bitwidth=4,
            symmetric=True,
            block_size=block_size,
            zero_point_shift=zero_point_shift,
        )
        wrapper.param_quantizers["weight"] = qtzr

        with qtzr.compute_encodings():
            _ = qtzr(wrapper.weight.data)
        scale_before = qtzr.get_scale().clone()
        wq_before = qtzr(wrapper.weight).detach().clone()

        xq = torch.randn(4, 64)
        optimize_module(wrapper, xq, xq, SeqMseParams(num_batches=1, num_candidates=1))

        assert qtzr.zero_point_shift == zero_point_shift
        assert torch.allclose(qtzr.get_scale(), scale_before)
        assert torch.allclose(qtzr(wrapper.weight), wq_before)

    @pytest.mark.parametrize(
        "quantizer_shape, block_size",
        [([], None), ((128, 1), None), ((128, 8), (1, 16))],
    )
    @pytest.mark.parametrize("loss_fn", ["mse", "l1", "sqnr"])
    def test_compute_loss_vectorized_impl(self, quantizer_shape, block_size, loss_fn):
        """
        Given: QuantizedLinear with blockwise weight encoding
        """
        in_channels = 128
        out_channels = 128
        num_blocks = in_channels // block_size[1] if block_size else 1

        linear = QuantizedLinear(in_channels, out_channels)
        linear.param_quantizers["weight"] = QuantizeDequantize(
            shape=quantizer_shape, bitwidth=4, symmetric=True, block_size=block_size
        )
        linear.input_quantizers[0] = QuantizeDequantize(
            shape=(), bitwidth=16, symmetric=False
        )

        x = torch.randn(10, 128, in_channels)
        w = linear.weight

        with linear.compute_encodings():
            _ = linear(x)

        xq = linear.input_quantizers[0](x)
        wq = linear.param_quantizers["weight"](w)
        params = SeqMseParams(num_batches=1, loss_fn=loss_fn)

        """
        When: Call _compute_loss
        Then: Output should be equal to computing reconstruction loss of each block separately
        """
        loss = SequentialMse._compute_loss(linear, x, xq, w, wq, params=params)
        blk_size = in_channels // num_blocks
        xw = torch.stack(
            [
                F.linear(
                    x[:, :, i * blk_size : (i + 1) * blk_size],
                    w[:, i * blk_size : (i + 1) * blk_size],
                )
                for i in range(num_blocks)
            ],
            dim=-1,
        ).reshape(-1, out_channels, num_blocks)
        xqwq = torch.stack(
            [
                F.linear(
                    xq[:, :, i * blk_size : (i + 1) * blk_size],
                    wq[:, i * blk_size : (i + 1) * blk_size],
                )
                for i in range(num_blocks)
            ],
            dim=-1,
        ).reshape(-1, out_channels, num_blocks)
        expected_loss = params.get_loss_fn()(xqwq, xw, reduction="none").sum(0)

        assert torch.allclose(expected_loss, loss)

    @pytest.mark.parametrize(
        "quantizer_shape, block_size",
        [
            [
                [
                    1,
                ],
                None,
            ],
            [[32, 1, 1, 1], None],
            [[32, 3, 1, 1], [1, 2, -1, -1]],
        ],
    )
    @pytest.mark.parametrize("param_bw", [4, 16])
    @pytest.mark.parametrize("loss_fn", ["mse", "l1", "sqnr"])
    def test_optimize_module_conv(self, quantizer_shape, block_size, param_bw, loss_fn):
        """test optimize module for linear"""
        conv = torch.nn.Conv2d(6, 32, 3)
        wrapper = QuantizationMixin.from_module(conv)
        wrapper.param_quantizers["weight"] = QuantizeDequantize(
            shape=quantizer_shape,
            bitwidth=param_bw,
            symmetric=True,
            block_size=block_size,
        )

        xq = torch.randn(32, 1, 6, 10, 10)
        with wrapper.param_quantizers["weight"].compute_encodings():
            _ = wrapper.param_quantizers["weight"](wrapper.weight.data)
        before = wrapper.param_quantizers["weight"].get_encodings()
        params = SeqMseParams(num_batches=32, loss_fn=loss_fn)
        optimize_module(wrapper, xq, xq, params)
        after = wrapper.param_quantizers["weight"].get_encodings()

        # If we use higher param_bw (for example 16, 31), then it should always choose larger candidates so
        # before and after param encodings should be almost same.
        if param_bw >= 16:
            assert torch.allclose(before.min, after.min, rtol=1e-4)
            assert torch.allclose(before.max, after.max, rtol=1e-4)
        else:
            assert not torch.allclose(before.min, after.min)
            assert not torch.allclose(before.max, after.max)

    @pytest.mark.cuda()
    @pytest.mark.parametrize("inp_symmetry", ["asym", "symfp", "symqt"])
    @pytest.mark.parametrize("loss_fn", ["mse", "l1", "sqnr"])
    @pytest.mark.parametrize(
        "qscheme",
        [
            QuantScheme.post_training_tf,
            QuantScheme.training_range_learning_with_tf_init,
        ],
    )
    def test_apply_seq_mse(self, unlabeled_data_loader, inp_symmetry, loss_fn, qscheme):
        """test apply_seq_mse end-to-end"""
        model = Net().eval().cuda()
        dummy_input = torch.randn(1, 1, 28, 28).cuda()
        sim = QuantizationSimModel(
            model, dummy_input, default_param_bw=4, quant_scheme=qscheme
        )
        sim.model.requires_grad_(True)

        sliced_dataloader = itertools.islice(unlabeled_data_loader, 2)
        with (
            patch_attr(SequentialMse, "loss_fn", loss_fn),
            patch_attr(SequentialMse, "inp_symmetry", inp_symmetry),
        ):
            apply_seq_mse(sim, sliced_dataloader)
        assert not sim.model.fc1.param_quantizers["weight"].min.requires_grad
        assert not sim.model.fc1.param_quantizers["weight"].max.requires_grad
        assert not sim.model.fc1.param_quantizers["weight"]._allow_overwrite
        assert not sim.model.fc2.param_quantizers["weight"].min.requires_grad
        assert not sim.model.fc2.param_quantizers["weight"].max.requires_grad
        assert not sim.model.fc2.param_quantizers["weight"]._allow_overwrite

        # Compute encodings for all the activations and remaining non-supported modules
        enc_before = sim.model.fc1.param_quantizers["weight"].get_encodings()
        sim.compute_encodings(calibrate, dummy_input)
        enc_after = sim.model.fc1.param_quantizers["weight"].get_encodings()
        assert torch.all(enc_before.scale == enc_after.scale)

    @pytest.mark.parametrize("inp_symmetry", ["asym", "symfp", "symqt"])
    @pytest.mark.parametrize("loss_fn", ["mse", "l1", "sqnr"])
    @pytest.mark.parametrize(
        "qscheme",
        [
            QuantScheme.post_training_tf,
            QuantScheme.training_range_learning_with_tf_init,
        ],
    )
    def test_seq_mse_with_and_without_checkpoints_config(
        self, inp_symmetry, loss_fn, qscheme
    ):
        """test apply_seq_mse end-to-end with and without checkpoints configs"""
        data_loader = create_fake_data_loader(
            dataset_size=2, batch_size=1, image_size=(3, 32, 32)
        )
        model = SplittableModel().eval()
        dummy_input = torch.randn(1, 3, 32, 32)
        sim_without = QuantizationSimModel(
            model, dummy_input, default_param_bw=4, quant_scheme=qscheme
        )
        sim_without.model.requires_grad_(True)
        sim_with = QuantizationSimModel(
            model, dummy_input, default_param_bw=4, quant_scheme=qscheme
        )
        sim_with.model.requires_grad_(True)

        # Apply Sequential MSE without checkpoints config
        sliced_dataloader = itertools.islice(data_loader, 2)
        with (
            patch_attr(SequentialMse, "loss_fn", loss_fn),
            patch_attr(SequentialMse, "inp_symmetry", inp_symmetry),
        ):
            apply_seq_mse(
                sim_without,
                sliced_dataloader,
                modules_to_exclude=[sim_without.model.fc1],
            )
        assert sim_without.model.fc1.param_quantizers["weight"].min.requires_grad
        assert sim_without.model.fc1.param_quantizers["weight"].max.requires_grad
        assert sim_without.model.fc1.param_quantizers["weight"]._allow_overwrite
        assert not sim_without.model.fc2.param_quantizers["weight"].min.requires_grad
        assert not sim_without.model.fc2.param_quantizers["weight"].max.requires_grad
        assert not sim_without.model.fc2.param_quantizers["weight"]._allow_overwrite
        without_checkpoints_enc = sim_without.model.fc2.param_quantizers[
            "weight"
        ].get_encodings()

        # Apply Sequential MSE with checkpoints config
        with tempfile.TemporaryDirectory() as tmp_dir:
            checkpoints_config = save_config_file_for_checkpoints(Path(tmp_dir))

            with (
                patch_attr(SequentialMse, "loss_fn", loss_fn),
                patch_attr(SequentialMse, "inp_symmetry", inp_symmetry),
            ):
                apply_seq_mse(
                    sim_with,
                    data_loader,
                    checkpoints_config=checkpoints_config,
                    modules_to_exclude=[sim_with.model.fc1],
                )
            assert sim_with.model.fc1.param_quantizers["weight"].min.requires_grad
            assert sim_with.model.fc1.param_quantizers["weight"].max.requires_grad
            assert sim_with.model.fc1.param_quantizers["weight"]._allow_overwrite
            assert not sim_with.model.fc2.param_quantizers["weight"].min.requires_grad
            assert not sim_with.model.fc2.param_quantizers["weight"].max.requires_grad
            assert not sim_with.model.fc2.param_quantizers["weight"]._allow_overwrite
            with_checkpoints_enc = sim_with.model.fc2.param_quantizers[
                "weight"
            ].get_encodings()

        # encodings should be bit-exact
        assert torch.all(without_checkpoints_enc.min == with_checkpoints_enc.min)
        assert torch.all(without_checkpoints_enc.max == with_checkpoints_enc.max)
        assert torch.all(without_checkpoints_enc.scale == with_checkpoints_enc.scale)
        assert torch.all(without_checkpoints_enc.offset == with_checkpoints_enc.offset)

    @pytest.mark.parametrize(
        "qscheme",
        [
            QuantScheme.post_training_tf,
            QuantScheme.training_range_learning_with_tf_init,
        ],
    )
    def test_apply_seq_mse_with_modules_to_exclude(
        self, unlabeled_data_loader, qscheme
    ):
        """test apply_seq_mse end-to-end with exclusion list"""
        model = Net().eval()
        dummy_input = torch.randn(1, 1, 28, 28)
        sim = QuantizationSimModel(
            model, dummy_input, default_param_bw=4, quant_scheme=qscheme
        )
        sim.model.requires_grad_(True)

        sliced_dataloader = itertools.islice(unlabeled_data_loader, 2)
        apply_seq_mse(sim, sliced_dataloader, modules_to_exclude=[sim.model.fc1])
        assert sim.model.fc1.param_quantizers["weight"].min.requires_grad
        assert sim.model.fc1.param_quantizers["weight"].max.requires_grad
        assert sim.model.fc1.param_quantizers["weight"]._allow_overwrite
        assert not sim.model.fc2.param_quantizers["weight"].min.requires_grad
        assert not sim.model.fc2.param_quantizers["weight"].max.requires_grad
        assert not sim.model.fc2.param_quantizers["weight"]._allow_overwrite

    def test_handle_grouped_block_quantizers(self):
        model = torch.nn.Linear(64, 64)
        model_2 = copy.deepcopy(model)
        dummy_input = torch.randn(64, 64)
        sim = QuantizationSimModel(model, dummy_input, default_param_bw=4)
        sim_2 = QuantizationSimModel(model_2, dummy_input, default_param_bw=4)
        aimet_torch.utils.remove_activation_quantizers(sim.model)
        aimet_torch.utils.remove_activation_quantizers(sim_2.model)
        set_grouped_blockwise_quantization_for_weights(
            sim,
            [torch.nn.Linear],
            bitwidth=4,
            symmetric=True,
            decompressed_bw=8,
            block_size=4,
        )
        set_blockwise_quantization_for_weights(
            sim_2,
            [torch.nn.Linear],
            bitwidth=4,
            symmetric=True,
            block_size=4,
        )
        sim.compute_encodings(lambda m, _: m(dummy_input), None)
        sim_2.compute_encodings(lambda m, _: m(dummy_input), None)
        gbbq_out = sim.model(dummy_input)
        with SequentialMse._handle_grouped_block_quantizers(sim):
            updated_out = sim.model(dummy_input)
        gbbq_out_2 = sim.model(dummy_input)
        bq_out = sim_2.model(dummy_input)

        assert torch.equal(gbbq_out, gbbq_out_2)
        assert not torch.equal(gbbq_out, updated_out)

        with SequentialMse._handle_grouped_block_quantizers(sim):
            sim.compute_encodings(lambda m, _: m(dummy_input), None)
            bq_out_2 = sim.model(dummy_input)

        assert torch.equal(bq_out, bq_out_2)

    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(in_channels=16, out_channels=16, kernel_size=(3, 3), stride=2),
            dict(in_channels=16, out_channels=16, kernel_size=(3, 3), padding=1),
            dict(in_channels=16, out_channels=16, kernel_size=(3, 3), dilation=2),
            dict(in_channels=16, out_channels=16, kernel_size=(3, 3), groups=16),
            dict(in_channels=16, out_channels=16, kernel_size=(3, 3), groups=4),
        ],
    )
    def test_non_default_conv(self, kwargs):
        """
        When: Run sequential MSE with conv2d with non-default arguments
              (stride, padding, dilation, groups, ...)
        Then: Shouldn't raise runtime error
        """
        model = torch.nn.Sequential(
            torch.nn.Conv2d(**kwargs),
        )
        dummy_input = torch.randn(1, 16, 100, 100)
        data_loader = (dummy_input,) * 2
        sim = QuantizationSimModel(
            model,
            dummy_input,
            default_param_bw=4,
            quant_scheme=QuantScheme.post_training_tf,
        )
        qconv = sim.model[0]
        with torch.no_grad():
            qconv.param_quantizers["weight"].min.copy_(-1)
            qconv.param_quantizers["weight"].max.copy_(1)
        sim.compute_encodings(lambda m: m(dummy_input))

        SequentialMse.loss_fn = "mse"
        SequentialMse.inp_symmetry = "asym"
        sliced_dataloader = itertools.islice(data_loader, 2)

        with (
            patch_attr(SequentialMse, "loss_fn", "mse"),
            patch_attr(SequentialMse, "inp_symmetry", "asym"),
        ):
            apply_seq_mse(sim, sliced_dataloader)

        # sanity check
        assert torch.all(qconv.param_quantizers["weight"].min != -1)
        assert torch.all(qconv.param_quantizers["weight"].max != 1)

    def test_apply_seq_mse_old_signature(self, unlabeled_data_loader):
        model = Net().eval()
        dummy_input = torch.randn(1, 1, 28, 28)
        sim = QuantizationSimModel(model, dummy_input, default_param_bw=4)
        params = SeqMseParams(num_batches=2)
        with pytest.warns(DeprecationWarning):
            apply_seq_mse(
                model,
                sim,
                unlabeled_data_loader,
                params,
                modules_to_exclude=[model.fc1],
            )

    @pytest.mark.cuda
    def test_linear_loss_fast_vs_fallback(self):
        """test vectorized and sequential path for linear loss"""
        batch_size = 2
        in_channels = 16
        out_channels = 12
        block_size = 4

        x = torch.randn(batch_size, in_channels).cuda()
        xq = torch.randn_like(x).cuda()
        w = torch.randn(out_channels, in_channels).cuda()
        wq = torch.randn_like(w).cuda()

        params = SeqMseParams(num_batches=1)

        fast_loss = SequentialMse._compute_linear_loss(x, xq, w, wq, block_size, params)

        # Force fallback by mocking torch.bmm to raise RuntimeError
        with patch("torch.bmm", side_effect=RuntimeError("CUDA out of memory")):
            fallback_loss = SequentialMse._compute_linear_loss(
                x, xq, w, wq, block_size, params
            )

        # Assert both losses are close
        assert torch.allclose(fast_loss, fallback_loss)

    @pytest.mark.parametrize("inp_symmetry", ["asym", "symfp", "symqt"])
    @pytest.mark.parametrize("loss_fn", ["mse", "l1", "sqnr"])
    @pytest.mark.parametrize(
        "qscheme",
        [
            QuantScheme.post_training_tf,
            QuantScheme.training_range_learning_with_tf_init,
        ],
    )
    def test_apply_seq_mse_interupt_then_resume_from_cache(
        self,
        inp_symmetry,
        loss_fn,
        qscheme,
    ):
        """test apply_seq_mse end-to-end with interupting and without interupting"""
        data_loader = create_fake_data_loader(
            dataset_size=2, batch_size=1, image_size=(3, 32, 32)
        )
        model = SplittableModel().eval()
        dummy_input = torch.randn(1, 3, 32, 32)
        non_interupted_sim = QuantizationSimModel(
            model, dummy_input, default_param_bw=4, quant_scheme=qscheme
        )
        non_interupted_sim.model.requires_grad_(True)
        interupted_sim = QuantizationSimModel(
            model, dummy_input, default_param_bw=4, quant_scheme=qscheme
        )
        interupted_sim.model.requires_grad_(True)

        # Apply Sequential MSE without interuption
        with (
            patch_attr(SequentialMse, "loss_fn", loss_fn),
            patch_attr(SequentialMse, "inp_symmetry", inp_symmetry),
        ):
            apply_seq_mse(non_interupted_sim, itertools.islice(data_loader, 2))
        assert not non_interupted_sim.model.fc1.param_quantizers[
            "weight"
        ].min.requires_grad
        assert not non_interupted_sim.model.fc1.param_quantizers[
            "weight"
        ].max.requires_grad
        assert not non_interupted_sim.model.fc1.param_quantizers[
            "weight"
        ]._allow_overwrite
        assert not non_interupted_sim.model.fc2.param_quantizers[
            "weight"
        ].min.requires_grad
        assert not non_interupted_sim.model.fc2.param_quantizers[
            "weight"
        ].max.requires_grad
        assert not non_interupted_sim.model.fc2.param_quantizers[
            "weight"
        ]._allow_overwrite
        non_interupted_checkpoints_enc = non_interupted_sim.model.fc2.param_quantizers[
            "weight"
        ].get_encodings()

        # Remove cache dir to refresh run for interupted pipeline
        # import shutil

        # shutil.rmtree(SequentialMse.cache_dir)

        # Apply interupted Sequential MSE: [conv1, conv2, conv3, conv4, fc1, fc2]
        num_layers = 4
        interupted_func = MagicMock(
            side_effect=run_n_time_then_stop(SequentialMse.save_to_cache, num_layers)
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            with (
                patch_attr(SequentialMse, "loss_fn", loss_fn),
                patch_attr(SequentialMse, "inp_symmetry", inp_symmetry),
                patch_attr(SequentialMse, "save_to_cache", interupted_func),
            ):
                with pytest.raises(StopIteration):
                    apply_seq_mse(
                        interupted_sim,
                        itertools.islice(data_loader, 2),
                        cache_dir=tmp_dir,
                    )

            assert interupted_func.call_count == num_layers + 1
            assert not interupted_sim.model.fc1.param_quantizers[
                "weight"
            ].min.requires_grad
            assert not interupted_sim.model.fc1.param_quantizers[
                "weight"
            ].max.requires_grad
            assert not interupted_sim.model.fc1.param_quantizers[
                "weight"
            ]._allow_overwrite
            assert interupted_sim.model.fc2.param_quantizers["weight"].min.requires_grad
            assert interupted_sim.model.fc2.param_quantizers["weight"].max.requires_grad
            assert interupted_sim.model.fc2.param_quantizers["weight"]._allow_overwrite

            interupted_sim = QuantizationSimModel(
                model, dummy_input, default_param_bw=4, quant_scheme=qscheme
            )
            interupted_sim.model.requires_grad_(True)
            mock_save_func = MagicMock(side_effect=SequentialMse.save_to_cache)
            with (
                patch_attr(SequentialMse, "loss_fn", loss_fn),
                patch_attr(SequentialMse, "inp_symmetry", inp_symmetry),
                patch_attr(SequentialMse, "save_to_cache", mock_save_func),
            ):
                apply_seq_mse(
                    interupted_sim,
                    itertools.islice(data_loader, 2),
                    cache_dir=tmp_dir,
                )

            # Number optimzie steps should be equal number of layers that are not optimized yet.
            # We have 6 layers [conv1, conv2, conv3, conv4, fc1, fc2]
            assert mock_save_func.call_count == 6 - num_layers
            assert not interupted_sim.model.fc1.param_quantizers[
                "weight"
            ].min.requires_grad
            assert not interupted_sim.model.fc1.param_quantizers[
                "weight"
            ].max.requires_grad
            assert not interupted_sim.model.fc1.param_quantizers[
                "weight"
            ]._allow_overwrite
            assert not interupted_sim.model.fc2.param_quantizers[
                "weight"
            ].min.requires_grad
            assert not interupted_sim.model.fc2.param_quantizers[
                "weight"
            ].max.requires_grad
            assert not interupted_sim.model.fc2.param_quantizers[
                "weight"
            ]._allow_overwrite
            interupted_checkpoints_enc = interupted_sim.model.fc2.param_quantizers[
                "weight"
            ].get_encodings()

            # # encodings should be bit-exact
            assert torch.all(
                non_interupted_checkpoints_enc.min == interupted_checkpoints_enc.min
            )
            assert torch.all(
                non_interupted_checkpoints_enc.max == interupted_checkpoints_enc.max
            )
            assert torch.all(
                non_interupted_checkpoints_enc.scale == interupted_checkpoints_enc.scale
            )
            assert torch.all(
                non_interupted_checkpoints_enc.offset
                == interupted_checkpoints_enc.offset
            )


def test_fp_modules():
    """
    When: Run seq mse with some modules in FP or without param quantizers
    Then: Shouldn't raise runtime error and should optimize the quantized modules
    """
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 3, 3),
        torch.nn.Conv2d(3, 3, 3),
        torch.nn.Conv2d(3, 3, 3),
    )
    x = torch.randn(1, 3, 224, 224)
    sim = aimet_torch.QuantizationSimModel(model, dummy_input=x)
    sim.compute_encodings(lambda model: model(x))
    sim.exclude_layers_from_quantization([sim.model[0]])
    aimet_torch.utils.remove_all_quantizers(sim.model[1])
    apply_seq_mse(sim, [x], num_candidates=2)


def test_monkey_patched_forward_runs_fp_children():
    """
    When: A model's forward is monkey-patched with an instance-bound method
    Then: The FP shared-weight copy rebinds that forward to itself, so it runs FP
          children rather than the sim's quantized children.
    """

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(8, 8)
            self.fc2 = torch.nn.Linear(8, 8)

        def forward(self, x):
            return self.fc2(self.fc1(x))

    def patched_forward(self, x):
        return self.fc2(self.fc1(x))

    model = Model()
    model.forward = types.MethodType(patched_forward, model)
    x = torch.randn(4, 8)
    sim = aimet_torch.QuantizationSimModel(model, dummy_input=x)
    sim.compute_encodings(lambda m: m(x))
    apply_seq_mse(sim, [x], num_candidates=2)
