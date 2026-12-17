# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""NemotronH model class"""

import onnx
from aimet_onnx.llm_topology import LlmTopology
from aimet_onnx.prepare_passes.fix_node_names_in_dynamo_exported_onnx import (
    fix_node_names_pass,
)

from GenAILab.bench.model_cache import ModelCacheEntry
from GenAILab.bench.precision import PrecisionConfig, float16, float32
from GenAILab.bench.yaml_config_parser import YAMLConfigParser
from GenAILab.qai_hub_lm.backends.onnx.llm import LLM_ONNX
from GenAILab.qai_hub_lm.models.base import SimCollection
from GenAILab.qai_hub_lm.models.nemotron_h import NemotronHMixin
from GenAILab.qai_hub_lm.transforms.exportable_mamba2 import MAX_DECAY


def _ssm_state_names(names: list[str]) -> list[str]:
    """The Mamba2 SSM states, ``recurrent_state_<layer>_{in,out}``, among a
    topology's linear-attention state names."""
    return [name for name in names if name.startswith("recurrent_state_")]


def _scan_state_update_names(model: onnx.ModelProto) -> list[str]:
    """Per Mamba2 Scan, the two terms its body adds into the next state: the
    carried state decayed over the chunk, and the chunk's own state."""
    names = []
    for node in model.graph.node:
        if node.op_type != "Scan":
            continue
        body = next(a.g for a in node.attribute if a.name == "body")
        # The body's first output is its one carry, the next state
        producer = next((n for n in body.node if body.output[0].name in n.output), None)
        if producer is None or producer.op_type != "Add":
            raise RuntimeError(
                f"Expected {node.name}'s next state from an Add, got "
                f"{producer and producer.op_type}."
            )
        names += producer.input
    return names


def _mixer_fp16_names(model: onnx.ModelProto) -> list[str]:
    """Per Mamba2 mixer, the intra-chunk ((C @ B^T) * L) @ x_dt and its decayed
    C @ B^T, and the gated norm's input times SiLU(gate). Matches adjacent ops,
    or ops apart by Reshapes only: a Cast between them would miss them."""
    producer = {o: n for n in model.graph.node for o in n.output}
    consumers = {}
    for node in model.graph.node:
        for i in node.input:
            consumers.setdefault(i, []).append(node)

    def made_by(name, op_type):
        return name in producer and producer[name].op_type == op_type

    def is_op(node, op_type):
        return node is not None and node.op_type == op_type

    def source(name):  # the producer of ``name``, before any Reshape
        node = producer.get(name)
        while is_op(node, "Reshape"):
            node = producer.get(node.input[0])
        return node

    def is_decay(node):  # the segment decay L, an Exp times the causal mask
        return is_op(node, "Mul") and any(made_by(i, "Exp") for i in node.input)

    def is_silu(name):  # exported as a Mul of its input and that input's Sigmoid
        return made_by(name, "Mul") and any(
            made_by(i, "Sigmoid") and producer[i].input[0] in producer[name].input
            for i in producer[name].input
        )

    def squared(name):  # the group RMS of the gated norm, after its Reshape
        return any(
            c.op_type == "Pow"
            for r in consumers.get(name, [])
            if r.op_type == "Reshape"
            for c in consumers.get(r.output[0], [])
        )

    names = []
    for node in model.graph.node:
        # x_dt is an activation, unlike a projection's weight (as in a SwiGLU)
        if node.op_type == "MatMul" and node.input[1] in producer:
            # C @ B^T is per group, L per head: Reshapes apart from their Mul
            decayed = source(node.input[0])
            factors = [source(i) for i in decayed.input] if decayed else []
            if (
                is_op(decayed, "Mul")
                and sum(map(is_decay, factors)) == 1
                and sum(is_op(f, "MatMul") for f in factors) == 1
            ):
                names += [decayed.output[0], node.output[0]]
        elif (
            node.op_type == "Mul"
            and any(is_silu(i) for i in node.input)
            and squared(node.output[0])
        ):
            names.append(node.output[0])
    return names


def _chunk_start_log_decay_names(model: onnx.ModelProto) -> list[str]:
    """Per Mamba2 mixer, the log-decay summed from each chunk's start: the
    MatMul whose last step, sliced off, is clipped into the chunk decay."""
    producer = {o: n for n in model.graph.node for o in n.output}
    names = []
    for node in model.graph.node:
        last_step = producer.get(node.input[0]) if node.op_type == "Clip" else None
        if last_step is None or last_step.op_type != "Slice":
            continue
        summed = producer.get(last_step.input[0])
        while summed is not None and summed.op_type == "Squeeze":
            summed = producer.get(summed.input[0])
        if summed is not None and summed.op_type == "MatMul":
            names.append(summed.output[0])
    return names


@YAMLConfigParser.register_model("nemotron_h")
class NemotronH(NemotronHMixin, LLM_ONNX):
    @classmethod
    def instantiate_model(cls, *args, **kwargs):
        model = super().instantiate_model(*args, **kwargs)
        # The checkpoint's auto_map names NVIDIA's remote classes, which the ONNX
        # model cache would load (trust_remote_code=True) from its own copy of
        # config.json, where they are absent
        if hasattr(model.config, "auto_map"):
            del model.config.auto_map
        return model

    @classmethod
    def instantiate_float_model(cls, *args, **kwargs) -> ModelCacheEntry:
        entry = super().instantiate_float_model(*args, **kwargs)
        # analyze_llm_topology finds NemotronH's hybrid layers by module path,
        # which the dynamo export keeps only in node metadata. Applied after the
        # cache, so cached exports are named the same way
        fix_node_names_pass(entry.backbone)
        return entry

    @classmethod
    def instantiate_quantsim(
        cls,
        entry: ModelCacheEntry,
        precision: PrecisionConfig | None = None,
        *args,
        topology: LlmTopology,
        **kwargs,
    ) -> SimCollection:
        if precision is None:
            precision = PrecisionConfig()
        # An integer Mamba2 recurrent state rounds away its few outlier heads
        # and loops W4A16 decode; fp16 keeps them. Float activations already
        # leave it float, with its quantizers disabled
        integer_activations = precision.activations not in (float16, float32)
        # The topology's linear-attention states also hold each mixer's conv
        # state, which integer loses nothing; only the SSM state goes fp16
        state_inputs = _ssm_state_names(topology.recurrent_state_input_names)
        state_outputs = _ssm_state_names(topology.recurrent_state_output_names)
        state_names = state_inputs + state_outputs
        # A renamed export would otherwise leave the state integer unnoticed
        if integer_activations and (
            not state_inputs or len(state_inputs) != len(state_outputs)
        ):
            raise RuntimeError(
                f"Expected a Mamba2 recurrent state in and out per layer, got {state_names}."
            )
        if integer_activations:
            # Before the sim, which edits the model it is given
            update_names = _scan_state_update_names(entry.backbone)
            # Distinct too: a name two bodies share sets only one of them
            if len(set(update_names)) != 2 * len(state_inputs):
                raise RuntimeError(
                    "Expected a Mamba2 Scan per recurrent state, got the state "
                    f"updates {update_names}."
                )
            # With integer activations, HTP's u16 x u16 intra-chunk MatMul and
            # the gated norm input's u16 grid (its range stretched by massive
            # activations) round away the same few small, high-norm-weight heads.
            # x_dt stays int16: its quantizer is x * dt's, which the chunk
            # states read too
            mixer_names = _mixer_fp16_names(entry.backbone)
            if len(set(mixer_names)) != 3 * len(state_inputs):
                raise RuntimeError(
                    "Expected an intra-chunk product and a gated norm per Mamba2 "
                    f"mixer, got {mixer_names}."
                )
            decay_names = _chunk_start_log_decay_names(entry.backbone)
            if len(set(decay_names)) != len(state_inputs):
                raise RuntimeError(
                    "Expected a chunk-start log-decay sum per Mamba2 mixer, got "
                    f"{decay_names}."
                )
        sims = super().instantiate_quantsim(
            entry, precision, *args, topology=topology, **kwargs
        )
        if integer_activations:
            # The state's in and out share the Scan's carry quantizers; the
            # terms of the next state are quantized apart, and integer they
            # round it too
            sims.backbone.set_tensor_precision(
                state_names + update_names + mixer_names, float16
            )
            # Calibrated on prefill, these sums reach chunk_size * -MAX_DECAY,
            # a grid too coarse for decode's one step: the slowest heads'
            # decay rounds to 1, and their fp16 state never forgets. On one
            # step's grid, [-MAX_DECAY, 0], the decays they feed lose nothing
            # more than that step does: an int16 decay on [0, 1] already
            # rounds exp(-MAX_DECAY) to 0
            for name in decay_names:
                quantizer = sims.backbone.qc_quantize_op_dict.get(name)
                # A disabled quantizer would take the range and quantize nothing
                if quantizer is None or not quantizer.enabled:
                    raise RuntimeError(f"Expected an enabled quantizer on {name}.")
                quantizer.set_fixed_encoding_range((-MAX_DECAY, 0.0))
        return sims
