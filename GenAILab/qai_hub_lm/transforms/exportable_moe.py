# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""ExportableMoE adaptation: predicated experts.

Replaces the transformers 5.x ``<Model>Experts`` module (fused 3D parameters
consumed by a data-dependent loop over ``nonzero()``) with per-expert
``nn.Linear`` leaves, executed under one of three output-equivalent policies:

``sparse``
    The stock gather path. Not exportable, fastest; the default, for eval.
``dense``
    Every expert on every token, weighted by a routing weight of exactly 0 where
    unrouted. Exportable, no dynamism.
``predicated``
    One ``torch.cond`` per expert, lowering to an ONNX ``If`` that ORT skips.

Unfusing is what makes per-expert encodings exportable: aimet-torch quantizes
the fused 3D parameters too, but ONNX lowers an indexed slice of them to
``Gather`` -> ``MatMul``, making the weight arrive as an activation.

``force_all`` is a buffer rather than a Python flag so it survives export as an
initializer and can be flipped post-export (:func:`set_onnx_force_all`): one
graph and one set of encodings serve both calibration and eval.

The graph passes that deploy these experts efficiently on target are specified
at the end of ``expert_subselection.py``.
"""

from __future__ import annotations

import contextlib
import copy
import inspect
import warnings
from typing import Iterator

import torch
import torch.nn as nn
from transformers import PreTrainedModel

from GenAILab.bench.yaml_config_parser import YAMLConfigParser
from GenAILab.qai_hub_lm.transforms.base import rgetattr, rsetattr

#: ``sparse`` is eval-only (not exportable); the others are the exportable realizers.
EXECUTION_MODES = ("sparse", "dense", "predicated")

#: What each expert observes at its input; equivalently, ``force_all`` 0 or 1.
SELECTION_MODES = ("routed", "all")


class ExpertMLP(nn.Module):
    """One expert as ordinary ``nn.Linear`` leaves.

    Named to match ``Qwen3MoeMLP`` so name-based role classification
    (LlmTopology's ``gate_up`` group, AdaScale boundaries) still works.
    """

    def __init__(self, hidden_dim: int, intermediate_dim: int, act_fn, dtype, device):
        super().__init__()
        kw = {"bias": False, "dtype": dtype, "device": device}
        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, **kw)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, **kw)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, **kw)
        self.act_fn = act_fn

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(
            self.act_fn(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
        )


def is_fused_experts(module: nn.Module) -> bool:
    """A module holding 3D ``gate_up_proj``/``down_proj``, whatever its family."""
    gate_up = getattr(module, "gate_up_proj", None)
    down = getattr(module, "down_proj", None)
    return (
        isinstance(gate_up, torch.Tensor)
        and isinstance(down, torch.Tensor)
        and gate_up.dim() == 3
        and down.dim() == 3
    )


def _unfuse(fused: nn.Module) -> tuple[nn.ModuleList, int, int]:
    """Split fused 3D expert parameters into per-expert :class:`ExpertMLP` leaves.

    Qwen layout only: ``gate_up_proj`` is ``[E, 2I, H]`` (rows ``:I`` gate,
    ``I:`` up), ``down_proj`` is ``[E, H, I]``. gpt_oss's transposed, interleaved,
    biased layout is rejected rather than silently mis-split.
    """
    gate_up, down = fused.gate_up_proj, fused.down_proj
    num_experts, two_i, hidden_dim = gate_up.shape
    inter = down.shape[-1]

    if two_i != 2 * inter or down.shape[1] != hidden_dim:
        raise NotImplementedError(
            f"Unsupported fused-expert layout on {type(fused).__name__}: "
            f"gate_up_proj={tuple(gate_up.shape)}, down_proj={tuple(down.shape)}. "
            f"Expected the Qwen layout gate_up_proj=[E, 2I, H], down_proj=[E, H, I]. "
            f"A transposed layout (e.g. gpt_oss's [E, H, 2I] with interleaved "
            f"gate/up and biases) needs its own ExpertMLP body."
        )
    for extra in ("gate_up_proj_bias", "down_proj_bias"):
        if getattr(fused, extra, None) is not None:
            raise NotImplementedError(
                f"{type(fused).__name__} has {extra}; biased experts are not "
                f"supported yet (ExpertMLP is built bias-free)."
            )

    act_fn = getattr(fused, "act_fn", None)
    if act_fn is None:
        raise NotImplementedError(
            f"{type(fused).__name__} has no act_fn; cannot build per-expert MLPs."
        )

    experts = nn.ModuleList()
    for e in range(num_experts):
        # A copy per expert: one activation module reachable from every expert makes
        # non-strict export proxy each access through a freshly created subclass, and
        # on torch 2.10 trips "already tracked for mutation" inside torch.cond.
        expert = ExpertMLP(
            hidden_dim,
            inter,
            copy.deepcopy(act_fn),
            dtype=gate_up.dtype,
            device=gate_up.device,
        )
        with torch.no_grad():
            # Clone, not view: SpinQuant/AdaScale rewrite weights in place.
            expert.gate_proj.weight.copy_(gate_up[e, :inter])
            expert.up_proj.weight.copy_(gate_up[e, inter:])
            expert.down_proj.weight.copy_(down[e])
        experts.append(expert)
    return experts, hidden_dim, inter


class PredicatedExperts(nn.Module):
    """Drop-in replacement for a fused ``<Model>Experts`` module.

    Keeps the stock ``(hidden_states, top_k_index, top_k_weights)`` signature, so
    the router, shared expert and enclosing block are untouched.
    """

    def __init__(
        self,
        fused: nn.Module,
        *,
        execution: str = "sparse",
        selection: str = "routed",
        calibration_execution: str = "dense",
        export_execution: str = "predicated",
    ):
        super().__init__()
        if execution not in EXECUTION_MODES:
            raise ValueError(f"execution must be one of {EXECUTION_MODES}")
        if selection not in SELECTION_MODES:
            raise ValueError(f"selection must be one of {SELECTION_MODES}")
        if calibration_execution not in ("dense", "predicated"):
            raise ValueError("calibration_execution must be 'dense' or 'predicated'")
        if export_execution not in ("dense", "predicated"):
            raise ValueError("export_execution must be 'dense' or 'predicated'")

        self.experts, self.hidden_dim, self.intermediate_dim = _unfuse(fused)
        self.num_experts = len(self.experts)
        self.execution = execution
        #: Policies used by :func:`forced_expert_activation`; recorded here so the
        #: recipe/export hooks need no knowledge of MoE internals.
        self.calibration_execution = calibration_execution
        #: Realizer baked into the exported graph. ``predicated`` is the
        #: faithful representation; ``dense`` is a stopgap for getting numbers
        #: while aimet-onnx cannot quantize inside If bodies.
        self.export_execution = export_execution
        self.selection = selection
        # Shape [1], not 0-d: ONNX initializer deduplication merges a 0-d
        # float32 0.0 with any comparison's 0.0 constant, silently rewiring the
        # predicate.
        # On the experts' device and in their dtype: this replaces a module
        # inside an already-placed model, so nothing calls .to() on it
        # afterwards, and a cast in the gate would be constant-folded into an
        # anonymous initializer, leaving no ``force_all`` to patch.
        gate_weight = self.experts[0].gate_proj.weight
        self.register_buffer(
            "force_all",
            torch.tensor(
                [1.0 if selection == "all" else 0.0],
                dtype=gate_weight.dtype,
                device=gate_weight.device,
            ),
            persistent=False,
        )

    # -- selection -----------------------------------------------------------

    def _selection_weights(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Scatter top-k weights into a dense ``[T, E]``, 0 off-selection."""
        num_tokens = hidden_states.shape[0]
        index = top_k_index
        weights = top_k_weights.to(hidden_states.dtype)

        # qwen4_exp uses index E as a dropped-token sentinel: send it to column
        # 0 with weight 0 so scatter stays in bounds and it stays inert.
        if index.dtype != torch.int64:
            index = index.to(torch.int64)
        in_range = index < self.num_experts
        index = torch.where(in_range, index, torch.zeros_like(index))
        weights = weights * in_range.to(weights.dtype)

        dense = hidden_states.new_zeros((num_tokens, self.num_experts))
        return dense.scatter(-1, index, weights)

    def _input_mask(self, weight_e: torch.Tensor) -> torch.Tensor:
        """``[T, 1]`` multiplier on an expert's input: routed rows, or all rows.

        ``sign(abs(w))`` rather than ``w > 0`` because the latter needs a literal
        0 constant, which ONNX deduplication merges with ``force_all``, turning a
        later ``force_all = 1`` patch into ``w > 1``: every expert skipped,
        silently.
        """
        routed = weight_e.abs().sign()
        return torch.maximum(routed, self.force_all.to(weight_e.dtype))

    def _is_active(self, in_mask: torch.Tensor) -> torch.Tensor:
        """Scalar bool: does this expert run?

        Derived from the mask so the two cannot disagree. ``amax`` needs an
        explicit ``dim`` in the ONNX lowering; flatten keeps the result 0-d, as
        ``torch.cond`` requires of a predicate.
        """
        return in_mask.flatten().amax(dim=0).to(torch.bool)

    # -- realizers -----------------------------------------------------------

    def _forward_sparse(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Stock gather path. Not exportable; fastest; eval default."""
        out = torch.zeros_like(hidden_states)
        expert_mask = nn.functional.one_hot(
            top_k_index, num_classes=self.num_experts
        ).permute(2, 1, 0)
        hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in hit:
            e = expert_idx[0]
            top_k_pos, token_idx = torch.where(expert_mask[e])
            current = hidden_states[token_idx]
            weighted = self.experts[e](current) * top_k_weights[
                token_idx, top_k_pos, None
            ].to(hidden_states.dtype)
            out.index_add_(0, token_idx, weighted.to(out.dtype))
        return out

    def _forward_dense(
        self, hidden_states: torch.Tensor, selected: torch.Tensor
    ) -> torch.Tensor:
        """Realizer (C): every expert on every token, weighted by ``selected``."""
        out = torch.zeros_like(hidden_states)
        for e, expert in enumerate(self.experts):
            weight_e = selected[:, e : e + 1]
            out = out + expert(hidden_states * self._input_mask(weight_e)) * weight_e
        return out

    def _is_quantized(self) -> bool:
        """True when the expert leaves have been replaced by quantized modules."""
        return hasattr(self.experts[0].gate_proj, "param_quantizers")

    def _forward_predicated(
        self, hidden_states: torch.Tensor, selected: torch.Tensor
    ) -> torch.Tensor:
        """Realizer (A): one ``torch.cond`` per expert, accumulator threaded."""
        if self._is_quantized():
            # torch.cond needs dynamo capture; a quantized forward enters a
            # contextlib.ExitStack that dynamo cannot trace.
            raise RuntimeError(
                "The predicated realizer cannot run inside an aimet-torch "
                "QuantizationSimModel: torch.cond needs to capture its branches "
                "with dynamo, and a quantized module's forward uses "
                "contextlib.ExitStack, which dynamo cannot trace.\n"
                "Use execution='dense' for torch quantsim work (the default for "
                "calibration) -- it is output-equivalent and gives the same "
                "per-expert encodings. The predicated realizer is for ONNX "
                "export, which happens from the float model."
            )

        out = torch.zeros_like(hidden_states)
        for e, expert in enumerate(self.experts):
            weight_e = selected[:, e : e + 1]
            in_mask = self._input_mask(weight_e)
            active = self._is_active(in_mask)

            def taken(acc, hs, mask, w, _expert=expert):
                return acc + _expert(hs * mask) * w

            def skipped(acc, hs, mask, w):
                # Not `return acc`: torch.cond rejects input-to-output aliasing.
                # Lowers to ONNX Identity.
                return acc.clone()

            out = torch.cond(
                active, taken, skipped, (out, hidden_states, in_mask, weight_e)
            )
        return out

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if self.execution == "sparse":
            if float(self.force_all) > 0:
                raise RuntimeError(
                    "execution='sparse' cannot honour force_all: the gather path "
                    "visits only routed experts by construction. Use 'dense' or "
                    "'predicated' when forcing all experts active."
                )
            return self._forward_sparse(hidden_states, top_k_index, top_k_weights)

        selected = self._selection_weights(hidden_states, top_k_index, top_k_weights)
        if self.execution == "dense":
            return self._forward_dense(hidden_states, selected)
        return self._forward_predicated(hidden_states, selected)


# ---------------------------------------------------------------------------
# Model surgery
# ---------------------------------------------------------------------------


def replace_fused_experts(
    model: nn.Module,
    *,
    execution: str = "sparse",
    selection: str = "routed",
    calibration_execution: str = "dense",
    export_execution: str = "predicated",
) -> list[str]:
    """Swap every fused-experts module for :class:`PredicatedExperts`.

    :return: qualified names of the modules replaced.
    :raises RuntimeError: if the model has no fused-experts module -- silently
        doing nothing here would produce an unexportable model with no warning.
    """
    targets = [
        name for name, module in model.named_modules() if is_fused_experts(module)
    ]
    if not targets:
        raise RuntimeError(
            "ExportableMoE adaptation found no fused-experts module (a module with 3D "
            "gate_up_proj/down_proj parameters). Either this is not a "
            "transformers>=5 MoE model, or the expert layout has changed."
        )
    for name in targets:
        fused = rgetattr(model, name)
        rsetattr(
            model,
            name,
            PredicatedExperts(
                fused,
                execution=execution,
                selection=selection,
                calibration_execution=calibration_execution,
                export_execution=export_execution,
            ),
        )
    return targets


def predicated_expert_modules(obj) -> list[PredicatedExperts]:
    """Every :class:`PredicatedExperts` reachable from ``obj``.

    Non-torch objects (e.g. an ONNX quantsim) yield an empty list, so callers can
    bracket code unconditionally.
    """
    candidates = [obj, getattr(obj, "model", None)]
    for candidate in candidates:
        if isinstance(candidate, nn.Module):
            return [m for m in candidate.modules() if isinstance(m, PredicatedExperts)]
    return []


@contextlib.contextmanager
def forced_expert_activation(
    obj,
    *,
    execution: str | None = None,
    force_all: bool | None = None,
    phase: str = "calibration",
) -> Iterator[list]:
    """Put MoE experts into their calibration/export policy for the duration.

    A no-op for non-MoE models, so framework-agnostic callers need no knowledge
    of the model. Defaults come from each module's own configuration, selected by
    ``phase`` (``"calibration"`` or ``"export"``).

    Calibration always forces every expert active: an expert routing never
    reaches would otherwise get no data and a fabricated encoding, and on ONNX
    AdaScale refuses to optimize its never-taken If branch. Export (and so eval)
    follows ``selection``. An aimet-onnx sim is forced by patching the
    ``force_all`` initializer in its graph (see :func:`_forced_onnx_sim`).
    """
    if phase not in ("calibration", "export"):
        raise ValueError("phase must be 'calibration' or 'export'")
    if _is_onnx_sim(obj):
        if phase == "export":
            raise ValueError("An aimet-onnx sim is already exported")
        want_force = True if force_all is None else bool(force_all)
        with _forced_onnx_sim(obj, want_force) as patched:
            yield patched
        return

    modules = predicated_expert_modules(obj)
    saved = [(m, m.execution, m.force_all.clone()) for m in modules]
    try:
        for module in modules:
            default = (
                module.export_execution
                if phase == "export"
                else module.calibration_execution
            )
            module.execution = execution or default
            if force_all is not None:
                want_force = bool(force_all)
            else:
                want_force = phase == "calibration" or module.selection == "all"
            module.force_all.fill_(1.0 if want_force else 0.0)
        yield modules
    finally:
        for module, execution_was, force_was in saved:
            module.execution = execution_was
            module.force_all.copy_(force_was)


def _is_onnx_sim(obj) -> bool:
    """True for an aimet-onnx ``QuantizationSimModel`` (duck-typed, no import).

    ``session`` is looked up statically: the sim builds its ORT session lazily in
    that property, so ``hasattr`` would build a whole session just to check a type.
    """
    return (
        hasattr(obj, "_rebuild_session")
        and inspect.getattr_static(obj, "session", None) is not None
        and hasattr(getattr(obj, "model", None), "model")
    )


@contextlib.contextmanager
def _forced_onnx_sim(sim, value: bool) -> Iterator[list]:
    """Set the ``force_all`` initializer(s) in an aimet-onnx sim's graph to ``value``.

    The sim builds its ORT session (and AdaScale/SeqMSE their sub-sessions) from
    the in-memory graph, so patching ``sim.model.model`` and rebuilding the
    session is enough; the model on disk is untouched. Restored, and the session
    rebuilt again, on exit. A graph without ``force_all`` (non-MoE, or exported
    before ``force_all`` existed) is left alone.

    :yield: names of the patched initializers (empty when nothing changed).
    """
    model = sim.model.model
    if not _force_all_initializers(model.graph):
        yield []
        return
    _disable_force_all_quantizers(sim)
    previous = _patch_force_all(model, value, where="the sim's graph")
    if all(was == value for was in previous.values()):
        yield list(previous)
        return
    try:
        # Inside the try: if ORT rejects the patched graph, it is still restored
        sim._rebuild_session()
        yield list(previous)
    finally:
        _restore_force_all(model, previous)
        sim._rebuild_session()


def _disable_force_all_quantizers(sim) -> None:
    """Turn off the sim's quantizers on ``force_all``, for good.

    aimet-onnx quantizes it like any activation, and calibrating it while it is 0
    gives a range of about ``[0, 0]``: forcing then clamps 1.0 to almost 0, every
    expert still runs, but unrouted experts see their input scaled to almost 0 --
    wrong statistics that the output (weighted by 0) never shows. A 0/1 switch has
    nothing to quantize, and on target the whole predicate chain is deleted
    (``exportable_moe_graph_passes.md``, P1).
    """
    for init in _force_all_initializers(sim.model.model.graph):
        quantizer = sim.qc_quantize_op_dict.get(init.name)
        if quantizer is not None:
            quantizer.enabled = False


def _force_all_initializers(graph) -> list:
    """Every ``force_all`` initializer in ``graph``, subgraphs included."""
    found = [init for init in graph.initializer if "force_all" in init.name]
    for node in graph.node:
        for attr in node.attribute:
            if attr.g.ByteSize():
                found += _force_all_initializers(attr.g)
            for sub in attr.graphs:
                found += _force_all_initializers(sub)
    return found


def _patch_force_all(model, value: bool, *, where: str) -> dict[str, bool]:
    """Set every ``force_all`` initializer in ``model`` to ``value``, in place.

    :return: each patched initializer's name and its previous value.
    """
    import onnx
    from onnx import numpy_helper

    # If ONNX merged force_all with another constant of the same value, patching
    # it would rewrite that operator instead, skipping every expert silently.
    illegal = sorted(_force_all_consumers(model.graph) - {"Max"})
    if illegal:
        raise RuntimeError(
            f"'force_all' in {where} is consumed by {illegal}, not only by "
            f"Max. ONNX initializer deduplication has merged it with another "
            f"constant of the same value, so patching it would corrupt that "
            f"operator (typically turning an expert predicate into 'w > 1', "
            f"silently skipping every expert). Do not use this graph."
        )

    # Every initializer is checked before any is written, so a bad one leaves the
    # graph untouched rather than partly patched.
    inits = _force_all_initializers(model.graph)
    for init in inits:
        if list(init.dims) != [1]:
            raise RuntimeError(
                f"Initializer '{init.name}' has dims {list(init.dims)}, "
                f"expected [1]. Refusing to patch an unexpected tensor."
            )
    previous = {}
    for init in inits:
        # The file patcher loads without external data; a [1] tensor is always
        # inline in a real export, so a missing value only means "unknown".
        has_data = init.data_location != onnx.TensorProto.EXTERNAL
        previous[init.name] = (
            bool(numpy_helper.to_array(init).reshape(-1)[0]) if has_data else None
        )
    for init in inits:
        _set_force_all_value(init, value)
    return previous


def _set_force_all_value(init, value: bool) -> None:
    """Write ``value`` into the ``[1]`` initializer ``init``, keeping its dtype.

    The dtype is the model's: a bf16 export casts the ``force_all`` buffer along
    with the weights, and its ``Max`` takes the other input in that dtype too, so
    writing float32 makes ORT reject the graph ("Type parameter (T) of Optype
    (Max) bound to different types").
    """
    import numpy as np
    import onnx

    np_dtype = onnx.helper.tensor_dtype_to_np_dtype(init.data_type)
    # Inline raw data, dropping any external reference.
    init.ClearField("external_data")
    init.data_location = onnx.TensorProto.DEFAULT
    for field in ("float_data", "int32_data", "int64_data", "double_data"):
        init.ClearField(field)
    init.raw_data = np.array([1.0 if value else 0.0], dtype=np_dtype).tobytes()


def _restore_force_all(model, previous: dict[str, bool]) -> None:
    """Undo :func:`_patch_force_all`, initializer by initializer."""
    for init in _force_all_initializers(model.graph):
        was = previous.get(init.name)
        # None ("unknown") only comes from a file loaded without external data,
        # and the file patcher never restores.
        if was is not None:
            _set_force_all_value(init, was)


def set_onnx_force_all(model_path: str, value: bool) -> int:
    """Flip the exported graph's ``force_all`` initializer(s) in place.

    External data is deliberately not loaded: a real export keeps weights in a
    sidecar, and re-saving them inline to change 4 bytes would rewrite gigabytes
    and breach protobuf's 2GB ceiling.

    :return: number of initializers updated.
    """
    import onnx

    model = onnx.load(model_path, load_external_data=False)
    updated = len(_patch_force_all(model, value, where=model_path))
    if not updated:
        raise RuntimeError(
            f"No 'force_all' initializer found in {model_path}. It was likely "
            f"constant-folded during export; re-export with folding disabled or "
            f"plumb force_all as a graph input instead."
        )

    onnx.save(model, model_path)
    return updated


def _force_all_consumers(graph) -> set[str]:
    """Op types that read a ``force_all`` initializer, subgraphs included.

    An aimet ``QcQuantizeOp`` on ``force_all`` (an aimet-onnx sim inserts one) is
    looked through: what matters is what reads the value, and the quantizer
    passes a 0/1 constant through unchanged.
    """
    names = {init.name for init in _force_all_initializers(graph)}
    consumers: set[str] = set()
    while names:
        found, names = _readers(graph, names), set()
        for node in found:
            if node.op_type == "QcQuantizeOp":
                names.update(node.output)
            else:
                consumers.add(node.op_type)
    return consumers


def _readers(graph, names: set[str]) -> list:
    """Nodes in ``graph`` (subgraphs included) that read any tensor in ``names``."""
    found = []
    for node in graph.node:
        if any(name in names for name in node.input):
            found.append(node)
        for attr in node.attribute:
            if attr.g.ByteSize():
                found += _readers(attr.g, names)
            for sub in attr.graphs:
                found += _readers(sub, names)
    return found


def unquantized_subgraph_ops(graph, op_types=("MatMul", "Gemm", "Conv")) -> int:
    """Count compute ops in control-flow subgraphs that hold no ``QcQuantizeOp``.

    Such ops run in float whatever the sim reports for the enclosing graph.
    """
    count = 0

    def walk(g):
        nonlocal count
        for node in g.node:
            for attr in node.attribute:
                subgraphs = list(attr.graphs)
                if attr.g.ByteSize():
                    subgraphs.append(attr.g)
                for sub in subgraphs:
                    has_quantizer = any(n.op_type == "QcQuantizeOp" for n in sub.node)
                    if not has_quantizer:
                        count += sum(1 for n in sub.node if n.op_type in op_types)
                    walk(sub)

    walk(graph)
    return count


def assert_experts_quantized(quantsim) -> None:
    """Refuse a sim whose expert bodies are unquantized.

    aimet-onnx does not descend into control-flow subgraphs, so a predicated MoE
    sim runs its experts in float while reporting a quantized model. Fail rather
    than fall back to ``dense``: the graph is right, the quantizer needs to catch
    up. No-op for graphs without control flow.
    """
    model = getattr(quantsim, "model", quantsim)
    graph = getattr(getattr(model, "model", model), "graph", None)
    if graph is None:
        return
    unquantized = unquantized_subgraph_ops(graph)
    if unquantized:
        raise RuntimeError(
            f"{unquantized} compute ops inside ONNX control-flow subgraphs have no "
            f"quantizer. For a predicated MoE export this means every expert GEMM "
            f"is running in FLOAT while the sim reports a quantized model, so any "
            f"accuracy number would be optimistic and wrong.\n"
            f"aimet-onnx does not yet insert quantizers inside If/Loop bodies; "
            f"that is the feature this graph needs (quantizer insertion, "
            f"calibration and encoding export for subgraph bodies).\n"
            f"To get numbers before that lands, set the ExportableMoE adaptation's "
            f"`export_execution: dense` -- a flat, fully quantizable graph with "
            f"the same outputs and the same per-expert encodings, losing only the "
            f"runtime expert skip."
        )


# ---------------------------------------------------------------------------
# Evaluation: expert predicates on the CPU
# ---------------------------------------------------------------------------

#: What ORT's layer assignment matches: node metadata ``layer_ann = <tag>``,
#: assigned by the session config entry ``session.layer_assignment_settings``.
_LAYER_ANNOTATION = "layer_ann"
_LAYER_ASSIGNMENT = "session.layer_assignment_settings"
_PREDICATE_TAG = "genailab_moe_predicate"

#: Op types in the chain that computes an expert's ``If`` condition from the
#: routing weights (:meth:`PredicatedExperts._input_mask` and ``_is_active``), as
#: exported and as an aimet-onnx sim quantizes it.
_PREDICATE_OPS = frozenset(
    {"Slice", "Cast", "Abs", "Sign", "Max", "Reshape", "ReduceMax", "QcQuantizeOp"}
)

#: Of those, the ones ORT's CPU EP has no bfloat16 kernel for (ORT 1.32). A bf16
#: export already computes Abs and ReduceMax in float32; ``Max(mask, force_all)``
#: is the one left in bf16.
_NO_CPU_BF16_KERNEL = frozenset({"Abs", "Max", "ReduceMax"})


@contextlib.contextmanager
def expert_predicates_on_cpu(sim) -> Iterator[list[str]]:
    """Run each predicated expert's ``If`` condition on ORT's CPU EP for the duration.

    Each expert's condition is computed by a chain of about eleven tiny ops from
    the layer's routing weights. ORT places them on the CUDA EP, where every one
    is a kernel launch and every condition a GPU-to-CPU copy followed by a sync,
    about 80 us of host time per expert per layer, whatever the token count. On
    the CPU EP the chain costs a few us and the ``If`` reads its condition where
    it already is.

    Placement: the chain's nodes get the metadata entry ``layer_ann`` and the
    sim's session options assign that annotation to the CPU (ORT 1.32).
    Quantizers and encodings are unchanged; aimet registers CPU kernels for
    ``QcQuantizeOp`` alongside the CUDA ones, so the chain's quantizers run on the
    CPU as they are. In a float32 graph nodes, edges and attributes are unchanged
    too. In a bfloat16 graph, a chain node the CPU EP has no bf16 kernel for
    (:data:`_NO_CPU_BF16_KERNEL`; in practice the ``Max`` on ``force_all``) is
    computed in float32 between two Casts, as ORT itself does for float16 on the
    CPU EP. That is exact: a bf16 value is exact in float32, and ``Max`` returns
    one of its inputs. The graph is restored on exit.

    Which nodes: everything feeding a top-level ``If``'s condition through
    :data:`_PREDICATE_OPS`, stopping at a tensor more than one top-level node
    reads (a ``Slice``, which only copies the expert's column, excepted). That
    keeps the routing tensor every expert slices, and its quantizer, on the GPU:
    it also feeds the experts' math, where aimet's CUDA quantize-dequantize
    (built with fast math) can differ from the CPU one by a step on rare values.
    A chain is only tagged when it reads ``force_all``, i.e. only for
    :class:`PredicatedExperts`.

    What leaves the chain for the taken branch is the expert's routing weight (a
    ``Slice``, exact anywhere) and its 0/1 input mask. The chain's own quantizers
    (on ``Abs``, ``Sign`` and ``Max``) only produce that mask. CPU and CUDA agree
    on 0 and 1 for all three, and on every probed value for ``Sign`` and ``Max``;
    an fp32 ``Abs`` quantizer can differ by a step on rare values, which can
    only change the mask for a routing weight within an ulp of half that
    quantizer's step. Bit-identical outputs were measured end to end, not
    guaranteed by construction.

    If ORT cannot build the session with the assignment (a chain node with no
    CPU kernel for its type, say), the graph is restored, the session rebuilt,
    and a warning issued; evaluation then runs as without this context.

    ORT cannot remove a session config entry, so the assignment stays in the
    sim's session options on exit; with no node carrying the tag it matches
    nothing. An existing assignment is extended, not replaced.

    A no-op for torch modules, non-MoE sims and graphs without predicated
    experts, so callers can bracket evaluation unconditionally.

    :yield: names of the graph's nodes moved to the CPU, the float32 Casts not
        included (empty when nothing changed).
    """
    if not _is_onnx_sim(sim):
        yield []
        return
    graph = sim.model.model.graph
    tagged = _tag_expert_predicates(graph)
    if not tagged:
        yield []
        return
    try:
        _compute_in_float_where_cpu_lacks_bf16(graph, set(tagged))
        _assign_tag_to_cpu(sim._ort_session_options)
        sim._rebuild_session()
    except Exception as error:  # pylint: disable=broad-exception-caught
        # Only a speedup: evaluate as before rather than fail the run
        _restore_expert_predicates(graph)
        sim._rebuild_session()
        warnings.warn(
            f"Could not build the ORT session with the MoE expert conditions on "
            f"the CPU execution provider ({type(error).__name__}: {error}). "
            f"Evaluating with ORT's own placement instead: same results, slower."
        )
        yield []
        return
    try:
        yield tagged
    finally:
        _restore_expert_predicates(graph)
        # Rebuilt on its next use, if any
        sim._invalidate_session()


def _tag_expert_predicates(graph) -> list[str]:
    """Annotate the predicate chain of every predicated expert's ``If`` in ``graph``.

    Top level only: the experts' ``If`` nodes are, and a node inside a branch
    runs wherever the branch does. A node already carrying a ``layer_ann`` is left
    as it is (and so is what feeds it).

    :return: names of the annotated nodes.
    """
    import collections

    producer = {name: i for i, node in enumerate(graph.node) for name in node.output}
    readers = collections.Counter(name for node in graph.node for name in node.input)
    # force_all, looking through what passes it on unchanged: aimet quantizes it
    # like any activation (disabled, see _disable_force_all_quantizers)
    force_all = {init.name for init in graph.initializer if "force_all" in init.name}
    pass_through = [n for n in graph.node if n.op_type in ("QcQuantizeOp", "Cast")]
    while True:
        found = {n.output[0] for n in pass_through if n.input[0] in force_all}
        if found <= force_all:
            break
        force_all |= found

    chosen: set[int] = set()
    for node in graph.node:
        if node.op_type != "If":
            continue
        chain, pending = set(), [node.input[0]]
        while pending:
            i = producer.get(pending.pop())
            if i is None or i in chain or i in chosen:
                continue
            candidate = graph.node[i]
            if candidate.op_type not in _PREDICATE_OPS:
                continue
            if readers[candidate.output[0]] > 1 and candidate.op_type != "Slice":
                continue
            if any(m.key == _LAYER_ANNOTATION for m in candidate.metadata_props):
                continue
            chain.add(i)
            pending.extend(name for name in candidate.input if name)
        # Only a PredicatedExperts condition: its mask is max(|sign(w)|, force_all)
        if any(
            graph.node[i].op_type == "Max"
            and any(name in force_all for name in graph.node[i].input)
            for i in chain
        ):
            chosen |= chain

    for i in sorted(chosen):
        entry = graph.node[i].metadata_props.add()
        entry.key, entry.value = _LAYER_ANNOTATION, _PREDICATE_TAG
    return [graph.node[i].name for i in sorted(chosen)]


def _elem_types(graph) -> dict[str, int]:
    """Element type of every tensor in ``graph`` that its value infos, Casts and
    aimet quantizers (which keep their input's type) determine."""
    types = {
        info.name: info.type.tensor_type.elem_type
        for info in (*graph.input, *graph.output, *graph.value_info)
    }
    types.update((init.name, init.data_type) for init in graph.initializer)
    for node in graph.node:  # topologically sorted
        if node.op_type == "Cast":
            to = next(a.i for a in node.attribute if a.name == "to")
            types[node.output[0]] = to
        elif node.op_type == "QcQuantizeOp" and node.input[0] in types:
            types.setdefault(node.output[0], types[node.input[0]])
    return types


def _compute_in_float_where_cpu_lacks_bf16(graph, tagged: set[str]) -> None:
    """Wrap each tagged bf16 node the CPU EP cannot run in Casts to and from float32.

    The Casts are tagged too, and named under :data:`_PREDICATE_TAG` so that
    :func:`_restore_expert_predicates` can find and remove them. The graph's own
    nodes stay the same objects (the sim caches references to them): the Casts
    are appended, then sorted into place, as the sim sorts its quantizers.
    """
    import onnx
    from onnx import helper

    bf16, fp32 = onnx.TensorProto.BFLOAT16, onnx.TensorProto.FLOAT
    types = _elem_types(graph)
    order = []  # (node, Casts before it, Casts after it)
    for node in graph.node:
        if (
            node.name not in tagged
            or node.op_type not in _NO_CPU_BF16_KERNEL
            or not any(types.get(name) == bf16 for name in node.input)
        ):
            order.append((node, [], []))
            continue
        prefix = f"{_PREDICATE_TAG}/{node.name}"
        before = []
        for i, name in enumerate(node.input):
            if types.get(name) == bf16:
                before.append(
                    helper.make_node(
                        "Cast", [name], [f"{prefix}/in{i}"], f"{prefix}/in{i}", to=fp32
                    )
                )
                node.input[i] = f"{prefix}/in{i}"
        after = helper.make_node(
            "Cast", [f"{prefix}/out"], [node.output[0]], f"{prefix}/out", to=bf16
        )
        node.output[0] = f"{prefix}/out"
        order.append((node, before, [after]))

    added = [cast for _, before, after in order for cast in (*before, *after)]
    if not added:
        return
    for cast in added:
        entry = cast.metadata_props.add()
        entry.key, entry.value = _LAYER_ANNOTATION, _PREDICATE_TAG
    graph.node.extend(added)
    # The graph holds copies of the appended Casts. Keyed by identity, as the
    # sim's own sort is.
    copy_of = {id(cast): copy_ for cast, copy_ in zip(added, graph.node[-len(added) :])}
    position = {}
    for node, before, after in order:
        for item in (*before, node, *after):
            position[id(copy_of.get(id(item), item))] = len(position)
    graph.node.sort(key=lambda node: position[id(node)])


def _restore_expert_predicates(graph) -> None:
    """Undo :func:`_tag_expert_predicates` and the float32 Casts, wherever the
    nodes are now.

    By name and value rather than by position: a session rebuild re-sorts the
    sim's nodes in place.
    """
    prefix = f"{_PREDICATE_TAG}/"
    added = [n for n in graph.node if n.name.startswith(prefix)]
    if added:
        # An input Cast's output: read what it read. The output Cast's input:
        # write what it wrote.
        reads = {n.output[0]: n.input[0] for n in added if not n.name.endswith("/out")}
        writes = {n.input[0]: n.output[0] for n in added if n.name.endswith("/out")}
        for node in graph.node:
            for i, name in enumerate(node.input):
                node.input[i] = reads.get(name, name)
            for i, name in enumerate(node.output):
                node.output[i] = writes.get(name, name)
        # The Casts to the end, everything else in its order; then drop them
        nodes = list(graph.node)
        position = {id(node): i for i, node in enumerate(nodes)}
        graph.node.sort(
            key=lambda node: (node.name.startswith(prefix), position[id(node)])
        )
        del graph.node[len(graph.node) - len(added) :]
    for node in graph.node:
        kept = [
            (m.key, m.value)
            for m in node.metadata_props
            if (m.key, m.value) != (_LAYER_ANNOTATION, _PREDICATE_TAG)
        ]
        if len(kept) == len(node.metadata_props):
            continue
        del node.metadata_props[:]
        for key, value in kept:
            entry = node.metadata_props.add()
            entry.key, entry.value = key, value


def _assign_tag_to_cpu(session_options) -> None:
    """Assign nodes annotated with :data:`_PREDICATE_TAG` to the CPU EP."""
    rule = f"CPU(={_PREDICATE_TAG})"
    try:
        current = session_options.get_session_config_entry(_LAYER_ASSIGNMENT)
    except RuntimeError:  # not set
        current = ""
    if rule in current:
        return
    session_options.add_session_config_entry(
        _LAYER_ASSIGNMENT, f"{current}; {rule}" if current else rule
    )


# ---------------------------------------------------------------------------
# Adaptation registration
# ---------------------------------------------------------------------------

_MOE_MODEL_TYPES = (
    "qwen3_moe",
    "qwen3_5_moe",
    "qwen3_5_moe_text",
    "qwen4_exp",
    "qwen4_exp_text",
    "qwen4_moe",
    "qwen4_moe_text",
)


class ExportableMoEMixin:
    """Mixin that unfuses experts at instantiation.

    Configurable via YAML adaptation kwargs (``selection``,
    ``calibration_execution``, ``export_execution``). ``execution`` is not a
    knob: eval always runs ``sparse``, and calibration and export switch policy
    through :func:`forced_expert_activation`.
    """

    selection: str = "routed"
    calibration_execution: str = "dense"
    export_execution: str = "predicated"

    @staticmethod
    def use_dynamo_export() -> bool:
        """torch.jit.trace would bake in whichever branch the sample input took."""
        return True

    @classmethod
    def instantiate_model(cls, *args, **kwargs) -> PreTrainedModel:
        model = super().instantiate_model(*args, **kwargs)
        replace_fused_experts(
            model,
            execution="sparse",
            selection=cls.selection,
            calibration_execution=cls.calibration_execution,
            export_execution=cls.export_execution,
        )
        return model


class ExportableMoEAdaptation(ExportableMoEMixin):
    """Predicated-experts ExportableMoE adaptation."""


def register_adaptations() -> None:
    """Register the ExportableMoE adaptation for every MoE model type.

    Per model_type rather than ``"*"``: ``required_for_export`` matches model_type
    exactly, so ``"*"`` would demand this adaptation for every non-MoE export.
    Also called by tests, which run under a fixture that wipes the registry.
    """
    for model_type in _MOE_MODEL_TYPES:
        YAMLConfigParser.register_adaptation(
            "ExportableMoE", model_type=model_type, required_for_export=True
        )(ExportableMoEAdaptation)


register_adaptations()
