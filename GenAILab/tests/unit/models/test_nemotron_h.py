# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""NemotronH through the Generator must match HuggingFace on unpadded inputs, and
its ONNX export and quantsim keep the Mamba2 recurrent state exportable and fp16."""

import collections
import copy
from unittest.mock import MagicMock, patch

import pytest
import torch

modeling_nemotron_h = pytest.importorskip(
    "transformers.models.nemotron_h.modeling_nemotron_h"
)

from GenAILab.qai_hub_lm.models.base import LLM  # noqa: E402
from GenAILab.qai_hub_lm.models.generator import Generator  # noqa: E402
from GenAILab.qai_hub_lm.models.nemotron_h import _patch_mamba2_mixers  # noqa: E402
from GenAILab.qai_hub_lm.models.utils.exportable import (  # noqa: E402
    ONNXExportableModuleWithCache,
)
from GenAILab.qai_hub_lm.models.utils.layer_cache import (  # noqa: E402
    build_layer_cache_descriptors,
)
from GenAILab.qai_hub_lm.transforms.exportable_mamba2 import (  # noqa: E402
    _patch_exportable_mamba2_mixers,
    _patch_grouped_attention,
    _stock_eager_attention_forward,
    grouped_attention_forward,
)

VOCAB, SEQ, CTX = 128, 8, 48
TOL = 1e-5


@pytest.fixture
def models(request):
    """A tiny random NemotronH with every block type, and its patched copy,
    scanning with HF's SSD scan unless parametrized with "exportable_scan", or
    "grouped_attention", which also attends without repeat_kv."""
    torch.manual_seed(0)
    config = modeling_nemotron_h.NemotronHConfig(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=96,
        layers_block_type=[
            "linear_attention",
            "mlp",
            "full_attention",
            "linear_attention",
        ],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        mamba_num_heads=8,
        mamba_head_dim=8,
        ssm_state_size=16,
        n_groups=2,
        conv_kernel=4,
        chunk_size=8,
        attn_implementation="eager",
    )
    reference = modeling_nemotron_h.NemotronHForCausalLM(config).eval()
    patched = modeling_nemotron_h.NemotronHForCausalLM(config).eval()
    patched.load_state_dict(reference.state_dict())
    _patch_mamba2_mixers(patched)
    variant = getattr(request, "param", "reference_scan")
    if variant in ("exportable_scan", "grouped_attention"):
        _patch_exportable_mamba2_mixers(patched)
    if variant == "grouped_attention":
        _patch_grouped_attention(patched)
    for module in reference.modules():
        if isinstance(module, modeling_nemotron_h.NemotronHMamba2Mixer):
            # Same dt clamp as the patch sets, so only the padding handling differs
            module.time_step_limit = tuple(config.time_step_limit)
    return reference, patched


@pytest.fixture
def generator(models):
    _, patched = models
    descriptors = build_layer_cache_descriptors(patched.config)
    wrapped = ONNXExportableModuleWithCache(
        patched, input_names=LLM.get_backbone_input_names(descriptors)
    ).eval()
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 0
    return Generator(wrapped, tokenizer, sequence_length=SEQ, context_length=CTX)


# Only calls carrying state reach the scan seam; grouped_attention is the
# exportable scan with the attention grouped
both_scans = pytest.mark.parametrize(
    "models", ["reference_scan", "exportable_scan", "grouped_attention"], indirect=True
)


@both_scans
@torch.no_grad()
def test_padded_multi_slice_prefill_matches_hf(models, generator):
    """21 tokens -> three slices of 8, the first left-padded by 3."""
    reference, _ = models
    ids = torch.randint(1, VOCAB, (1, 21))
    out = generator(input_ids=ids)
    assert (out.logits - reference(ids).logits).abs().max() < TOL


@both_scans
@torch.no_grad()
def test_decode_and_continuation_from_cache_match_hf(models, generator):
    """Single-token decode and a padded multi-token continuation both carry
    the Mamba2 conv / SSM state across calls."""
    reference, _ = models
    ids = torch.randint(1, VOCAB, (1, 13))
    cache = generator(input_ids=ids).past_key_values
    for new_len in (1, 1, 5):
        new = torch.randint(1, VOCAB, (1, new_len))
        ids = torch.cat([ids, new], dim=1)
        out = generator(input_ids=new, past_key_values=cache)
        cache = out.past_key_values
        expected = reference(ids).logits[:, -new_len:]
        assert (out.logits - expected).abs().max() < TOL


@torch.no_grad()
def test_patched_model_matches_hf_without_cache(models):
    """Direct calls that carry no cache keep the stock behavior."""
    reference, patched = models
    ids = torch.randint(1, VOCAB, (1, 11))
    for kwargs in ({}, {"use_cache": False}):
        expected = reference(ids, **kwargs).logits
        assert (patched(ids, **kwargs).logits - expected).abs().max() < TOL


@torch.no_grad()
def test_patch_leaves_unpatched_models_padded_generate_intact(models):
    """The mask factory is replaced module-wide; HF's own 2D-masked generate on
    an unpatched model must still run, and match a fresh unpadded generate."""
    reference, _ = models
    ids = torch.randint(1, VOCAB, (2, 6))
    attention_mask = torch.ones_like(ids)
    attention_mask[1, :2] = 0
    out = reference.generate(
        input_ids=ids,
        attention_mask=attention_mask,
        max_new_tokens=3,
        do_sample=False,
        pad_token_id=0,
    )
    unpadded = reference.generate(
        input_ids=ids[1:, 2:], max_new_tokens=3, do_sample=False, pad_token_id=0
    )
    assert torch.equal(out[1:, -3:], unpadded[:, -3:])


def test_dt_limit_follows_config(models):
    """dt is clamped to the config's limit, as in the checkpoint's own code,
    not to transformers' (time_step_min, inf) floor."""
    _, patched = models
    for module in patched.modules():
        if isinstance(module, modeling_nemotron_h.NemotronHMamba2Mixer):
            assert module.time_step_limit == tuple(patched.config.time_step_limit)


def _export_backbone(models, tmp_path, sequence_length):
    """Export the exportable-scan backbone as the ONNX backend does: strict
    dynamo at its opset, with the dynamic axes only for several lengths."""
    pytest.importorskip("onnxscript")
    from GenAILab.qai_hub_lm.backends.onnx.export_utils import (
        ONNX_OPSET_VERSION,
        _dynamo_export,
        dynamic_axes_to_dynamic_shapes,
        export_sample_sequence_length,
    )

    _, patched = models
    descriptors = build_layer_cache_descriptors(patched.config)
    input_names = LLM.get_backbone_input_names(descriptors)
    wrapped = ONNXExportableModuleWithCache(patched, input_names=input_names).eval()
    sample = LLM.get_sample_backbone_inputs(
        wrapped,
        CTX,
        export_sample_sequence_length(sequence_length, CTX),
        layer_cache_descriptors=descriptors,
    )
    dynamic_shapes = None
    if isinstance(sequence_length, list):
        dynamic_shapes = dynamic_axes_to_dynamic_shapes(
            input_names, LLM.get_backbone_dynamic_axes(descriptors)
        )
    path = str(tmp_path / "backbone.onnx")
    with torch.no_grad():
        _dynamo_export(
            wrapped,
            sample,
            path,
            input_names=list(input_names),
            output_names=list(LLM.get_backbone_output_names(descriptors)),
            opset_version=ONNX_OPSET_VERSION,
            dynamic_shapes=dynamic_shapes,
        )
    return path, wrapped, input_names, descriptors


@pytest.mark.parametrize("models", ["grouped_attention"], indirect=True)
@pytest.mark.parametrize("sequence_length", [SEQ, [SEQ, 1]], ids=["static", "dynamic"])
def test_backbone_exports_a_scan_per_mamba_layer(models, tmp_path, sequence_length):
    """Static and dynamic exports alike, each Mamba2 layer's inter-chunk
    recurrence is one Scan, which AI Hub unrolls; no Loop, which it rejects."""
    onnx = pytest.importorskip("onnx")
    path, *_ = _export_backbone(models, tmp_path, sequence_length)
    op_types = collections.Counter(n.op_type for n in onnx.load(path).graph.node)
    reference, _ = models
    mixers = [
        m
        for m in reference.modules()
        if isinstance(m, modeling_nemotron_h.NemotronHMamba2Mixer)
    ]
    assert op_types["Scan"] == len(mixers), op_types
    assert not set(op_types) & {"Loop", "If"}, op_types


@pytest.mark.parametrize(
    "models", ["exportable_scan", "grouped_attention"], indirect=True
)
@torch.no_grad()
def test_dynamic_backbone_matches_torch_at_ragged_lengths(models, tmp_path):
    """One graph at lengths that are not whole chunks, from carried states."""
    ort = pytest.importorskip("onnxruntime")
    path, wrapped, input_names, descriptors = _export_backbone(
        models, tmp_path, [SEQ, 1]
    )
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    for seq in (SEQ, 5, 3, 1):
        inputs = LLM.get_sample_backbone_inputs(
            wrapped, CTX, seq, layer_cache_descriptors=descriptors
        )
        # Nonzero Mamba2 states, so the graph must read them
        inputs = [
            t.normal_() if "state" in name else t
            for name, t in zip(input_names, inputs)
        ]
        expected = wrapped(*inputs)
        actual = session.run(
            None, {name: t.numpy() for name, t in zip(input_names, inputs)}
        )
        for a, e in zip(actual, expected):
            torch.testing.assert_close(torch.from_numpy(a), e, atol=TOL, rtol=TOL)


@pytest.mark.parametrize("models", ["grouped_attention"], indirect=True)
@torch.no_grad()
def test_grouped_attention_exports_no_expand(models, tmp_path):
    """HTP runs repeat_kv's Expand in float, so the attention layer reads the
    cache without one."""
    onnx = pytest.importorskip("onnx")
    from aimet_onnx.prepare_passes.fix_node_names_in_dynamo_exported_onnx import (
        fix_node_names_pass,
    )

    path, *_ = _export_backbone(models, tmp_path, [SEQ, 1])
    graph = fix_node_names_pass(onnx.load(path)).graph
    attention = [n for n in graph.node if "/layers.2/" in n.name]
    assert {"MatMul", "Softmax"} <= {n.op_type for n in attention}
    assert "Expand" not in {n.op_type for n in attention}


@pytest.mark.parametrize("seq, past", [(1, 6), (4, 0), (3, 5)])
def test_grouped_attention_matches_eager(models, seq, past):
    """Outputs and weights alike, with a batch whose mask differs per row."""
    reference, _ = models
    (module,) = (
        m
        for m in reference.modules()
        if isinstance(m, modeling_nemotron_h.NemotronHAttention)
    )
    config = reference.config
    heads, kv_heads = config.num_attention_heads, config.num_key_value_heads
    head_dim = config.head_dim
    query = torch.randn(2, heads, seq, head_dim)
    key, value = torch.randn(2, 2, kv_heads, past + seq, head_dim).unbind(1)
    mask = torch.randn(2, 1, seq, past + seq)
    expected = _stock_eager_attention_forward(module, query, key, value, mask, 0.25)
    actual = grouped_attention_forward(module, query, key, value, mask, 0.25)
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e, atol=TOL, rtol=TOL)


def test_grouped_attention_leaves_unpatched_models_intact(models):
    """The eager function is replaced module-wide; a model without the patch
    must still repeat the KV heads."""
    reference, patched = models
    _patch_grouped_attention(patched)
    ids = torch.randint(1, VOCAB, (1, 5))
    with (
        patch.object(
            modeling_nemotron_h, "repeat_kv", wraps=modeling_nemotron_h.repeat_kv
        ) as repeat_kv,
        torch.no_grad(),
    ):
        patched(ids)
        assert not repeat_kv.called
        reference(ids)
        assert repeat_kv.called


def test_grouped_attention_requires_eager(models):
    """Other attention implementations never read the patched function."""
    _, patched = models
    patched.config._attn_implementation = "sdpa"
    with pytest.raises(RuntimeError, match="eager"):
        _patch_grouped_attention(patched)


@pytest.mark.parametrize("models", ["grouped_attention"], indirect=True)
def test_bfloat16_backbone_has_no_bfloat16_greater(models, tmp_path):
    """ORT has no bfloat16 Greater, on any provider; softplus exports one."""
    onnx = pytest.importorskip("onnx")
    models[1].to(torch.bfloat16)
    path, *_ = _export_backbone(models, tmp_path, [SEQ, 1])
    inferred = onnx.shape_inference.infer_shapes(onnx.load(path))
    bf16 = {
        v.name
        for v in (*inferred.graph.value_info, *inferred.graph.input)
        if v.type.tensor_type.elem_type == onnx.TensorProto.BFLOAT16
    }
    bf16 |= {
        i.name
        for i in inferred.graph.initializer
        if i.data_type == onnx.TensorProto.BFLOAT16
    }
    greater = [n for n in inferred.graph.node if n.op_type == "Greater"]
    assert greater, "softplus no longer exports a Greater; this test checks nothing"
    assert not [n.name for n in greater if set(n.input) & bf16]


@pytest.mark.parametrize("models", ["grouped_attention"], indirect=True)
def test_backbone_export_has_a_by_name_topology(models, tmp_path):
    """aimet-onnx finds each hybrid layer's kind, and the KV cache, in the dynamic
    backbone, named by ``fix_node_names_pass`` as the ONNX ``NemotronH`` does."""
    onnx = pytest.importorskip("onnx")
    from aimet_onnx.llm_topology import analyze_llm_topology
    from aimet_onnx.llm_topology.topology_types import BlockKind
    from aimet_onnx.prepare_passes.fix_node_names_in_dynamo_exported_onnx import (
        fix_node_names_pass,
    )

    path, *_ = _export_backbone(models, tmp_path, [SEQ, 1])
    topology = analyze_llm_topology(fix_node_names_pass(onnx.load(path)), "nemotron_h")
    assert [b.kind for b in topology.blocks] == [
        BlockKind.MAMBA,
        BlockKind.MLP_ONLY,
        BlockKind.ATTENTION_ONLY,
        BlockKind.MAMBA,
    ]
    assert topology.past_key_input_names == ["past_key_2_in"]
    assert topology.past_value_output_names == ["past_value_2_out"]
    # The Mamba2 layers' conv and SSM states; the ONNX NemotronH sets the SSM
    # states to fp16
    assert topology.recurrent_state_input_names == [
        "conv_state_0_in",
        "recurrent_state_0_in",
        "conv_state_3_in",
        "recurrent_state_3_in",
    ]
    assert topology.recurrent_state_output_names == [
        "conv_state_0_out",
        "recurrent_state_0_out",
        "conv_state_3_out",
        "recurrent_state_3_out",
    ]


def test_adapted_model_class_swaps_the_scan_and_attention(models):
    from GenAILab.bench.yaml_config_parser import YAMLConfigParser
    from GenAILab.qai_hub_lm.backends.onnx.nemotron_h import NemotronH
    from GenAILab.qai_hub_lm.transforms.exportable_mamba2 import (
        NemotronHExportableMamba2Adaptation,
        exportable_mamba2_chunk_scan,
        register_adaptations,
    )

    # tests/unit/conftest.py wipes the registry before each test
    register_adaptations()
    YAMLConfigParser.model_lookup["nemotron_h"] = NemotronH
    model_cls = YAMLConfigParser.get_model_class("nemotron_h", ["ExportableMamba2"])
    assert issubclass(model_cls, NemotronHExportableMamba2Adaptation)
    assert model_cls.use_dynamo_export() is True
    # The adaptation's patch must run after the mixin's, which resets the seam
    reference, _ = models
    with patch.object(LLM, "instantiate_model", return_value=reference):
        model = model_cls.instantiate_model()
    mixers = [
        m
        for m in model.modules()
        if isinstance(m, modeling_nemotron_h.NemotronHMamba2Mixer)
    ]
    assert mixers
    assert all(m.mamba2_chunk_scan is exportable_mamba2_chunk_scan for m in mixers)
    attentions = [
        m
        for m in model.modules()
        if isinstance(m, modeling_nemotron_h.NemotronHAttention)
    ]
    assert attentions
    assert all(
        m.eager_attention_forward is grouped_attention_forward for m in attentions
    )


def test_onnx_model_drops_the_remote_auto_map(models):
    """The ONNX model cache reloads the config with trust_remote_code=True."""
    from GenAILab.qai_hub_lm.backends.onnx.nemotron_h import NemotronH

    reference = copy.deepcopy(models[0])
    reference.config.auto_map = {
        "AutoConfig": "configuration_nemotron_h.NemotronHConfig"
    }
    with patch.object(LLM, "instantiate_model", return_value=reference):
        model = NemotronH.instantiate_model()
    assert not hasattr(model.config, "auto_map")


def test_exportable_patch_requires_the_padded_forward(models):
    from GenAILab.qai_hub_lm.transforms.exportable_mamba2 import (
        _patch_exportable_mamba2_mixers,
    )

    reference, _ = models
    with pytest.raises(RuntimeError, match="_patch_mamba2_mixers"):
        _patch_exportable_mamba2_mixers(reference)


@pytest.mark.parametrize(
    "activations, expect_fp16", [("int16", True), ("float16", False)]
)
def test_onnx_quantsim_sets_recurrent_state_fp16(activations, expect_fp16):
    """An integer-activation sim gets an fp16 recurrent state, its conv state
    staying integer; a float one is left alone."""
    from GenAILab.bench.precision import PrecisionConfig, float16
    from GenAILab.qai_hub_lm.backends.onnx import nemotron_h
    from GenAILab.qai_hub_lm.backends.onnx.llm import LLM_ONNX
    from GenAILab.qai_hub_lm.backends.onnx.nemotron_h import NemotronH

    topology = MagicMock(
        recurrent_state_input_names=["conv_state_0_in", "recurrent_state_0_in"],
        recurrent_state_output_names=["conv_state_0_out", "recurrent_state_0_out"],
    )
    sims = MagicMock()
    entry = MagicMock()
    precision = PrecisionConfig.from_dict({"activations": activations})
    with (
        patch.object(LLM_ONNX, "instantiate_quantsim", return_value=sims) as base,
        patch.object(
            nemotron_h, "_scan_state_update_names", return_value=["decayed", "chunk"]
        ) as updates,
        patch.object(
            nemotron_h, "_mixer_fp16_names", return_value=["decayed_cb", "y", "gated"]
        ) as mixer,
        patch.object(
            nemotron_h, "_chunk_start_log_decay_names", return_value=["summed"]
        ) as decay,
    ):
        assert (
            NemotronH.instantiate_quantsim(entry, precision, topology=topology) is sims
        )
    base.assert_called_once_with(entry, precision, topology=topology)
    set_precision = sims.backbone.set_tensor_precision
    quantizers = sims.backbone.qc_quantize_op_dict
    if expect_fp16:
        updates.assert_called_once_with(entry.backbone)
        mixer.assert_called_once_with(entry.backbone)
        decay.assert_called_once_with(entry.backbone)
        quantizers.get.assert_called_once_with("summed")
        quantizers.get("summed").set_fixed_encoding_range.assert_called_once_with(
            (-nemotron_h.MAX_DECAY, 0.0)
        )
        set_precision.assert_called_once_with(
            [
                "recurrent_state_0_in",
                "recurrent_state_0_out",
                "decayed",
                "chunk",
                "decayed_cb",
                "y",
                "gated",
            ],
            float16,
        )
    else:
        set_precision.assert_not_called()
        quantizers.get.assert_not_called()


@pytest.mark.parametrize(
    "inputs, outputs",
    [
        ([], []),
        (["conv_state_0_in"], ["conv_state_0_out"]),
        (["recurrent_state_0_in"], []),
    ],
    ids=["none", "conv_only", "unpaired"],
)
def test_onnx_quantsim_requires_recurrent_state_pairs(inputs, outputs):
    """A missing or unpaired state name fails before the sim is built."""
    from GenAILab.qai_hub_lm.backends.onnx.llm import LLM_ONNX
    from GenAILab.qai_hub_lm.backends.onnx.nemotron_h import NemotronH

    topology = MagicMock(
        recurrent_state_input_names=inputs, recurrent_state_output_names=outputs
    )
    with patch.object(LLM_ONNX, "instantiate_quantsim") as base:
        with pytest.raises(RuntimeError, match="recurrent state"):
            NemotronH.instantiate_quantsim("entry", topology=topology)
    base.assert_not_called()


@pytest.mark.parametrize("models", ["grouped_attention"], indirect=True)
def test_onnx_quantsim_state_path_is_fp16(models, tmp_path):
    """Setting the state's in and out reaches the Scan's carry quantizer, and
    the two terms each Scan body adds into the next state are set too, as are
    each mixer's intra-chunk product and gated norm input; only those are
    fp16, others stay integer."""
    onnx = pytest.importorskip("onnx")
    from aimet_onnx.llm_topology import analyze_llm_topology
    from aimet_onnx.prepare_passes.fix_node_names_in_dynamo_exported_onnx import (
        fix_node_names_pass,
    )

    from GenAILab.bench.model_cache import ModelCacheEntry
    from GenAILab.bench.precision import PrecisionConfig, float16, int8, int16
    from GenAILab.qai_hub_lm.backends.onnx.nemotron_h import NemotronH, _ssm_state_names

    path, *_ = _export_backbone(models, tmp_path, [SEQ, 1])
    model = fix_node_names_pass(onnx.load(path))
    nodes = list(copy.deepcopy(model).graph.node)  # the sim inserts its own ops
    topology = analyze_llm_topology(model, "nemotron_h")
    sim = NemotronH.instantiate_quantsim(
        ModelCacheEntry(backbone=model, config=models[1].config),
        PrecisionConfig(),
        topology=topology,
    ).backbone

    def quantizer(tensor):
        name = sim._get_enabled_quantizer_name(tensor)
        return None if name is None else sim.qc_quantize_op_dict[name]

    # Per Mamba2 layer: the in and out, one quantizer with the Scan's carry;
    # in its body, the carry times the decay (a Mul reading the carry), and
    # the chunk state (x^T @ B, a MatMul of two scanned inputs)
    ins = [quantizer(n) for n in _ssm_state_names(topology.recurrent_state_input_names)]
    outs = [
        quantizer(n) for n in _ssm_state_names(topology.recurrent_state_output_names)
    ]
    assert len(ins) == 2 and all(i is o for i, o in zip(ins, outs))
    updates = []
    for scan in (n for n in nodes if n.op_type == "Scan"):
        body = next(a.g for a in scan.attribute if a.name == "body")
        carry, *scanned = (i.name for i in body.input)
        transposed = {
            n.output[0]: n.input[0] for n in body.node if n.op_type == "Transpose"
        }
        (decayed,) = [n for n in body.node if n.op_type == "Mul" and carry in n.input]
        (chunk,) = [
            n
            for n in body.node
            if n.op_type == "MatMul"
            and all(transposed.get(i, i) in scanned for i in n.input)
        ]
        updates += [quantizer(decayed.output[0]), quantizer(chunk.output[0])]
    # Per mixer, outside the Scan: the intra-chunk (C @ B^T) * L, L the
    # segment decay (an Exp times the causal mask), and its @ x_dt, Reshapes
    # apart (C @ B^T is per group); the gated norm's input, the Mul in the
    # norm whose output it squares
    producer = {o: n for n in nodes for o in n.output}
    consumers = {}
    for n in nodes:
        for i in n.input:
            consumers.setdefault(i, []).append(n)

    def made_by(name, op_type):
        return name in producer and producer[name].op_type == op_type

    def unreshaped(name):  # back past Reshapes
        while made_by(name, "Reshape"):
            name = producer[name].input[0]
        return name

    for decayed in nodes:
        sources = [unreshaped(i) for i in decayed.input]
        if decayed.op_type == "Mul" and sorted(
            "L"
            if made_by(i, "Mul") and any(made_by(j, "Exp") for j in producer[i].input)
            else "CB" * made_by(i, "MatMul")
            for i in sources
        ) == ["CB", "L"]:
            (product,) = consumers[decayed.output[0]]
            while product.op_type == "Reshape":
                (product,) = consumers[product.output[0]]
            assert product.op_type == "MatMul"
            updates += [quantizer(decayed.output[0]), quantizer(product.output[0])]
    for n in nodes:
        squared = [
            c
            for r in consumers.get(n.output[0], [])
            if r.op_type == "Reshape"
            for c in consumers.get(r.output[0], [])
            if c.op_type == "Pow"
        ]
        if n.op_type == "Mul" and "/norm/" in n.name and squared:
            updates.append(quantizer(n.output[0]))
    state = {id(q): q for q in ins + updates}
    assert len(state) == 12
    assert all(q.enabled and q.precision() == float16 for q in state.values())
    others = [
        q
        for name, q in sim.qc_quantize_op_dict.items()
        if name not in sim.param_names and q.enabled and id(q) not in state
    ]
    # The rest keep their integer precisions: int16, and int8 on the KV cache
    assert others and all(q.precision() in (int8, int16) for q in others)


@pytest.mark.parametrize("models", ["grouped_attention"], indirect=True)
def test_onnx_quantsim_bounds_the_chunk_start_log_decay(models, tmp_path):
    """Calibration puts the log-decay summed from each chunk's start, which
    feeds the chunk decay, on [-MAX_DECAY, 0] whatever the samples' range."""
    onnx = pytest.importorskip("onnx")
    from aimet_onnx.llm_topology import analyze_llm_topology
    from aimet_onnx.prepare_passes.fix_node_names_in_dynamo_exported_onnx import (
        fix_node_names_pass,
    )

    from GenAILab.bench.model_cache import ModelCacheEntry
    from GenAILab.bench.precision import PrecisionConfig
    from GenAILab.qai_hub_lm.backends.onnx.nemotron_h import NemotronH
    from GenAILab.qai_hub_lm.transforms.exportable_mamba2 import MAX_DECAY

    path, wrapped, input_names, descriptors = _export_backbone(
        models, tmp_path, [SEQ, 1]
    )
    model = fix_node_names_pass(onnx.load(path))
    nodes = list(copy.deepcopy(model).graph.node)  # the sim inserts its own ops
    sim = NemotronH.instantiate_quantsim(
        ModelCacheEntry(backbone=model, config=models[1].config),
        PrecisionConfig(),
        topology=analyze_llm_topology(model, "nemotron_h"),
    ).backbone
    inputs = LLM.get_sample_backbone_inputs(
        wrapped, CTX, SEQ, layer_cache_descriptors=descriptors
    )
    sim.compute_encodings([{n: t.numpy() for n, t in zip(input_names, inputs)}])

    # Per mixer, the chunk decay clips the sum's last step: Clip(Slice(Squeeze(MatMul)))
    producer = {o: n for n in nodes for o in n.output}
    summed = []
    for clip in (n for n in nodes if n.op_type == "Clip"):
        chain = [clip]
        while chain[-1].input[0] in producer and len(chain) < 4:
            chain.append(producer[chain[-1].input[0]])
        if [n.op_type for n in chain] == ["Clip", "Slice", "Squeeze", "MatMul"]:
            summed.append(chain[-1].output[0])
    assert len(summed) == 2
    for name in summed:
        (encoding,) = sim.qc_quantize_op_dict[name].get_encodings()
        assert encoding.min == pytest.approx(-MAX_DECAY, rel=1e-3)
        assert encoding.max == pytest.approx(0.0, abs=1e-6)


def test_mixer_fp16_names_skip_a_swiglu():
    """A SwiGLU's act(gate) * up @ down_proj matches neither the intra-chunk
    product (its weight is no activation) nor the gated norm (nothing squares it)."""
    pytest.importorskip("onnx")
    import numpy
    from onnx import TensorProto, helper, numpy_helper

    from GenAILab.qai_hub_lm.backends.onnx.nemotron_h import _mixer_fp16_names

    weight = numpy_helper.from_array(numpy.ones((4, 4), numpy.float32), "w")
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "w"], ["gate"]),
            helper.make_node("MatMul", ["x", "w"], ["up"]),
            helper.make_node("Sigmoid", ["gate"], ["sig"]),
            helper.make_node("Mul", ["gate", "sig"], ["act"]),
            helper.make_node("Mul", ["act", "up"], ["gu"]),
            helper.make_node("MatMul", ["gu", "w"], ["out"]),
        ],
        "swiglu",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])],
        [weight],
    )
    assert _mixer_fp16_names(helper.make_model(graph)) == []
