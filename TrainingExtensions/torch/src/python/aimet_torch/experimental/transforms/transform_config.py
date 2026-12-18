# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

# pylint: disable=missing-docstring


class _AttentionInterface:
    def __init__(self, attn):
        self.attn = attn

    @property
    def o_proj(self):
        return self.attn.o_proj

    @o_proj.setter
    def o_proj(self, value):
        self.attn.o_proj = value

    def qkv_layers(self):
        raise NotImplementedError()

    def attention_layer_names(self):
        raise NotImplementedError()


class _SeparatedProjAttentionInterface(_AttentionInterface):
    @property
    def q_proj(self):
        return self.attn.q_proj

    @q_proj.setter
    def q_proj(self, value):
        self.attn.q_proj = value

    @property
    def k_proj(self):
        return self.attn.k_proj

    @k_proj.setter
    def k_proj(self, value):
        self.attn.k_proj = value

    @property
    def v_proj(self):
        return self.attn.v_proj

    @v_proj.setter
    def v_proj(self, value):
        self.attn.v_proj = value

    def qkv_layers(self):
        yield self.q_proj
        yield self.k_proj
        yield self.v_proj

    def attention_layer_names(self):
        return ["q_proj", "k_proj", "v_proj", "o_proj"]


class _JointProjAttentionInterface(_AttentionInterface):
    @property
    def qkv_proj(self):
        return self.attn.qkv_proj

    @qkv_proj.setter
    def qkv_proj(self, value):
        self.attn.qkv_proj = value

    def qkv_layers(self):
        yield self.qkv_proj

    def attention_layer_names(self):
        return ["qkv_proj", "o_proj"]


class _MLPInterface:
    def __init__(self, mlp):
        self.mlp = mlp

    @property
    def down_proj(self):
        return self.mlp.down_proj

    @down_proj.setter
    def down_proj(self, value):
        self.mlp.down_proj = value

    def gate_up_layers(self):
        raise NotImplementedError()

    def mlp_layer_names(self):
        raise NotImplementedError()


class _SeparatedProjMLPInterface(_MLPInterface):
    @property
    def up_proj(self):
        return self.mlp.up_proj

    @up_proj.setter
    def up_proj(self, value):
        self.mlp.up_proj = value

    @property
    def gate_proj(self):
        return self.mlp.gate_proj

    @gate_proj.setter
    def gate_proj(self, value):
        self.mlp.gate_proj = value

    def gate_up_layers(self):
        yield self.gate_proj
        yield self.up_proj

    def mlp_layer_names(self):
        return ["gate_proj", "up_proj", "down_proj"]


class _JointProjMLPInterface(_MLPInterface):
    @property
    def gate_up_proj(self):
        return self.mlp.gate_up_proj

    @gate_up_proj.setter
    def gate_up_proj(self, value):
        self.mlp.gate_up_proj = value

    def gate_up_layers(self):
        yield self.gate_up_proj

    def mlp_layer_names(self):
        return ["gate_up_proj", "down_proj"]


class _NormInterface:
    def __init__(self, block):
        self.block = block

    @property
    def input_norm(self):
        return self.block.input_layernorm

    @input_norm.setter
    def input_norm(self, value):
        self.block.input_layernorm = value

    @property
    def post_attention_norm(self):
        return self.block.post_attention_layernorm

    @post_attention_norm.setter
    def post_attention_norm(self, value):
        self.block.post_attention_layernorm = value


# This class is just used for type checking. When constructing a new BlockInterface class, inherit from the correct
# Attention/MLP/Norm interfaces directly.
# pylint: disable=abstract-method
class BlockInterface(_AttentionInterface, _MLPInterface, _NormInterface):
    pass


def get_block_dtype(block: BlockInterface):
    return block.o_proj.weight.data.dtype


# Same as default, so don't need to do anything
class LlamaBlockInterface(
    _SeparatedProjAttentionInterface, _SeparatedProjMLPInterface, _NormInterface
):
    def __init__(self, block):
        _SeparatedProjAttentionInterface.__init__(self, block.self_attn)
        _SeparatedProjMLPInterface.__init__(self, block.mlp)
        _NormInterface.__init__(self, block)


# Same as default, so don't need to do anything
class Qwen2BlockInterface(
    _SeparatedProjAttentionInterface, _SeparatedProjMLPInterface, _NormInterface
):
    def __init__(self, block):
        _SeparatedProjAttentionInterface.__init__(self, block.self_attn)
        _SeparatedProjMLPInterface.__init__(self, block.mlp)
        _NormInterface.__init__(self, block)


class Qwen3BlockInterface(
    _SeparatedProjAttentionInterface, _SeparatedProjMLPInterface, _NormInterface
):
    def __init__(self, block):
        _SeparatedProjAttentionInterface.__init__(self, block.self_attn)
        _SeparatedProjMLPInterface.__init__(self, block.mlp)
        _NormInterface.__init__(self, block)

    @property
    def q_norm(self):
        return self.attn.q_norm

    @q_norm.setter
    def q_norm(self, value):
        self.attn.q_norm = value

    @property
    def k_norm(self):
        return self.attn.k_norm

    @k_norm.setter
    def k_norm(self, value):
        self.attn.k_norm = value


class Phi3BlockInterface(
    _JointProjAttentionInterface, _JointProjMLPInterface, _NormInterface
):
    def __init__(self, block):
        _JointProjAttentionInterface.__init__(self, block.self_attn)
        _JointProjMLPInterface.__init__(self, block.mlp)
        _NormInterface.__init__(self, block)


class Qwen2dot5VLViTBlockInterface(
    _JointProjAttentionInterface, _SeparatedProjMLPInterface, _NormInterface
):
    def __init__(self, block):
        _JointProjAttentionInterface.__init__(self, block.attn)
        _SeparatedProjMLPInterface.__init__(self, block.mlp)
        _NormInterface.__init__(self, block)

    @property
    def qkv_proj(self):
        return self.attn.qkv

    @qkv_proj.setter
    def qkv_proj(self, value):
        self.attn.qkv = value

    @property
    def o_proj(self):
        return self.attn.proj

    @o_proj.setter
    def o_proj(self, value):
        self.attn.proj = value

    @property
    def input_norm(self):
        return self.block.norm1

    @input_norm.setter
    def input_norm(self, value):
        self.block.norm1 = value

    @property
    def post_attention_norm(self):
        return self.block.norm2

    @post_attention_norm.setter
    def post_attention_norm(self, value):
        self.block.norm2 = value


class Qwen2dot5VLBackboneBlockInterface(
    _SeparatedProjAttentionInterface, _SeparatedProjMLPInterface, _NormInterface
):
    def __init__(self, block):
        _SeparatedProjAttentionInterface.__init__(self, block.self_attn)
        _SeparatedProjMLPInterface.__init__(self, block.mlp)
        _NormInterface.__init__(self, block)


class Qwen3VLBackboneBlockInterface(
    _SeparatedProjAttentionInterface, _SeparatedProjMLPInterface, _NormInterface
):
    def __init__(self, block):
        _SeparatedProjAttentionInterface.__init__(self, block.self_attn)
        _SeparatedProjMLPInterface.__init__(self, block.mlp)
        _NormInterface.__init__(self, block)


class Qwen3_5BlockInterface(_SeparatedProjMLPInterface, _NormInterface):
    def __init__(self, block):
        self.attn = (
            block.linear_attn
            if getattr(block, "layer_type", None) == "linear_attention"
            else block.self_attn
        )
        _SeparatedProjMLPInterface.__init__(self, block.mlp)
        _NormInterface.__init__(self, block)

    @property
    def is_linear_attn(self):
        return hasattr(self.attn, "in_proj_qkv")

    @property
    def q_proj(self):
        return self.attn.q_proj

    @q_proj.setter
    def q_proj(self, value):
        self.attn.q_proj = value

    @property
    def k_proj(self):
        return self.attn.k_proj

    @k_proj.setter
    def k_proj(self, value):
        self.attn.k_proj = value

    @property
    def v_proj(self):
        return self.attn.v_proj

    @v_proj.setter
    def v_proj(self, value):
        self.attn.v_proj = value

    @property
    def in_proj_qkv(self):
        return self.attn.in_proj_qkv

    @in_proj_qkv.setter
    def in_proj_qkv(self, value):
        self.attn.in_proj_qkv = value

    @property
    def in_proj_z(self):
        return self.attn.in_proj_z

    @in_proj_z.setter
    def in_proj_z(self, value):
        self.attn.in_proj_z = value

    @property
    def in_proj_b(self):
        return self.attn.in_proj_b

    @in_proj_b.setter
    def in_proj_b(self, value):
        self.attn.in_proj_b = value

    @property
    def in_proj_a(self):
        return self.attn.in_proj_a

    @in_proj_a.setter
    def in_proj_a(self, value):
        self.attn.in_proj_a = value

    @property
    def o_proj(self):
        return self.attn.out_proj if self.is_linear_attn else self.attn.o_proj

    @o_proj.setter
    def o_proj(self, value):
        if self.is_linear_attn:
            self.attn.out_proj = value
        else:
            self.attn.o_proj = value

    def qkv_layers(self):
        if self.is_linear_attn:
            yield self.attn.in_proj_qkv
            yield self.attn.in_proj_z
            yield self.attn.in_proj_b
            yield self.attn.in_proj_a
        else:
            yield self.attn.q_proj
            yield self.attn.k_proj
            yield self.attn.v_proj

    def attention_layer_names(self):
        if self.is_linear_attn:
            return ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "o_proj"]
        return ["q_proj", "k_proj", "v_proj", "o_proj"]


def _mixer_layer(name):
    """A property reading and writing the mixer's layer ``name``."""
    return property(
        lambda self: getattr(self.attn, name),
        lambda self, value: setattr(self.attn, name, value),
    )


class NemotronHBlockInterface:
    """A NemotronH block: one norm before one mixer, a Mamba2 mixer, attention or
    an MLP. The mixer's input projections read the residual stream through the
    norm, as ``qkv_layers``, and its output projection writes it back, as
    ``o_proj``; there is no second norm or MLP after it."""

    # Each mixer's (reading layers, writing layer), told apart by the writer
    _MIXER_LAYERS = (
        (["in_proj"], "out_proj"),  # Mamba2
        (["q_proj", "k_proj", "v_proj"], "o_proj"),  # attention
        (["up_proj"], "down_proj"),  # MLP
    )
    post_attention_norm = None
    down_proj = None

    in_proj = _mixer_layer("in_proj")
    q_proj = _mixer_layer("q_proj")
    k_proj = _mixer_layer("k_proj")
    v_proj = _mixer_layer("v_proj")
    up_proj = _mixer_layer("up_proj")

    def __init__(self, block):
        self.block = block
        self.attn = block.mixer
        layers = [l for l in self._MIXER_LAYERS if hasattr(self.attn, l[1])]
        if not layers:
            raise NotImplementedError(
                f"NemotronH mixer {type(self.attn).__name__} is not supported."
            )
        self._readers, self._writer = layers[0]

    @property
    def input_norm(self):
        return self.block.norm

    @input_norm.setter
    def input_norm(self, value):
        self.block.norm = value

    @property
    def o_proj(self):
        return getattr(self.attn, self._writer)

    @o_proj.setter
    def o_proj(self, value):
        setattr(self.attn, self._writer, value)

    def qkv_layers(self):
        for name in self._readers:
            yield getattr(self.attn, name)

    def gate_up_layers(self):
        yield from ()

    def attention_layer_names(self):
        return self._readers + ["o_proj"]

    def mlp_layer_names(self):
        return []


class MergerInterface:
    """Base interface for VLM patch merger modules."""

    def __init__(self, merger):
        self._merger = merger

    @property
    def norm(self):
        raise NotImplementedError()

    @norm.setter
    def norm(self, value):
        raise NotImplementedError()

    @property
    def linear1(self):
        raise NotImplementedError()

    @linear1.setter
    def linear1(self, value):
        raise NotImplementedError()

    @property
    def linear2(self):
        raise NotImplementedError()

    @linear2.setter
    def linear2(self, value):
        raise NotImplementedError()


class Qwen25VLMergerInterface(MergerInterface):
    """Merger interface for Qwen2.5-VL: ln_q, mlp[0], mlp[2]"""

    @property
    def norm(self):
        return self._merger.ln_q

    @norm.setter
    def norm(self, value):
        self._merger.ln_q = value

    @property
    def linear1(self):
        return self._merger.mlp[0]

    @linear1.setter
    def linear1(self, value):
        self._merger.mlp[0] = value

    @property
    def linear2(self):
        return self._merger.mlp[2]

    @linear2.setter
    def linear2(self, value):
        self._merger.mlp[2] = value


class Qwen3VLMergerInterface(MergerInterface):
    """Merger interface for Qwen3-VL: norm, linear_fc1, linear_fc2"""

    @property
    def norm(self):
        return self._merger.norm

    @norm.setter
    def norm(self, value):
        self._merger.norm = value

    @property
    def linear1(self):
        return self._merger.linear_fc1

    @linear1.setter
    def linear1(self, value):
        self._merger.linear_fc1 = value

    @property
    def linear2(self):
        return self._merger.linear_fc2

    @linear2.setter
    def linear2(self, value):
        self._merger.linear_fc2 = value
