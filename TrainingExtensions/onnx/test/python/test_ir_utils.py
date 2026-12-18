# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

import os

import pytest
import onnx
import onnx_ir
import onnxruntime as ort
import copy
import numpy as np
import aimet_onnx

from aimet_onnx import ir_utils
from aimet_onnx.common.onnx._utils import _get_all_constants_ir
from .models import models_for_tests


@pytest.mark.parametrize(
    "model",
    (
        models_for_tests.build_dummy_model(),
        models_for_tests.single_residual_model().model,
        models_for_tests.multi_input_model().model,
        models_for_tests.transposed_conv_model().model,
        models_for_tests.concat_model().model,
        models_for_tests.hierarchical_model().model,
        models_for_tests.elementwise_op_model().model,
        models_for_tests.instance_norm_model().model,
        models_for_tests.layernorm_model(),
        models_for_tests.matmul_with_constant_first_input(),
        models_for_tests.model_with_split_matmul(),
    ),
)
def test_remove_aimet_quantizers(model: onnx.ModelProto):
    sim = aimet_onnx.QuantizationSimModel(copy.deepcopy(model))
    ir_sim_model = onnx_ir.from_proto(sim.model.model)
    ir_utils.remove_aimet_quantizers(ir_sim_model)
    for node in ir_sim_model.graph.all_nodes():
        assert node.op_type != "QcQuantizeOp"

    proto: onnx.ModelProto = onnx_ir.to_proto(ir_sim_model)
    onnx.checker.check_model(proto)
    assert len(proto.graph.node) == len(model.graph.node)
    for orig_inp, new_inp in zip(model.graph.input, proto.graph.input):
        assert orig_inp.name == new_inp.name
    for orig_out, new_out in zip(model.graph.output, proto.graph.output):
        assert orig_out.name == new_out.name

    node_name_to_inputs_orig = {node.name: node.input for node in model.graph.node}
    node_name_to_inputs_new = {node.name: node.input for node in proto.graph.node}
    for node_name in node_name_to_inputs_orig:
        assert node_name in node_name_to_inputs_new
        assert node_name_to_inputs_orig[node_name] == node_name_to_inputs_new[node_name]

    dummy_input = aimet_onnx.utils.make_dummy_input(sim.model.model)
    sess_orig = ort.InferenceSession(model.SerializeToString())
    sess_new = ort.InferenceSession(proto.SerializeToString())
    orig_outs = sess_orig.run(None, dummy_input)
    new_outs = sess_new.run(None, dummy_input)
    for orig_out, new_out in zip(orig_outs, new_outs):
        assert np.allclose(orig_out, new_out, atol=1e-6)


def test_set_static_tensor_constant_after_constants_scan():
    """
    Given: A Constant node output whose const_value was cached by _get_all_constants_ir
    When: set_static_tensor overwrites it
    Then: The serialized Constant node holds the new data
    """
    weight = onnx.numpy_helper.from_array(np.ones(2, dtype=np.float32), "w")
    graph = onnx.helper.make_graph(
        [
            onnx.helper.make_node("Constant", [], ["w"], value=weight),
            onnx.helper.make_node("Add", ["x", "w"], ["y"]),
        ],
        "g",
        [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [2])],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [2])],
    )
    model = onnx_ir.from_proto(onnx.helper.make_model(graph))
    constants = _get_all_constants_ir(model.graph)

    ir_utils.set_static_tensor(constants["w"], np.full(2, 7, dtype=np.float32))

    proto = onnx_ir.to_proto(model)
    (const_node,) = [n for n in proto.graph.node if n.op_type == "Constant"]
    assert np.array_equal(onnx.numpy_helper.to_array(const_node.attribute[0].t), [7, 7])


def test_set_static_tensor_typed_field_initializer():
    """
    Given: An initializer whose data is in a typed field (float_data), not raw_data
    When: set_static_tensor overwrites it
    Then: Reads through the Value see the new data
    """
    weight = onnx.helper.make_tensor("w", onnx.TensorProto.FLOAT, [2], [1.0, 2.0])
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Identity", ["w"], ["y"])],
        "g",
        [],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [2])],
        [weight],
    )
    model = onnx_ir.from_proto(onnx.helper.make_model(graph))
    value = model.graph.initializers["w"]

    ir_utils.set_static_tensor(value, np.array([7.0, 7.0], dtype=np.float32))

    assert np.array_equal(value.const_value.numpy(), [7.0, 7.0])


def test_set_static_tensor_int4_initializer():
    """
    Given: An INT4 initializer (a packed tensor, whose numpy() is a fresh unpacked copy)
    When: set_static_tensor overwrites it with an INT4 tensor
    Then: Reads through the Value see the new data
    """
    weight = onnx.helper.make_tensor("w", onnx.TensorProto.INT4, [4], [1, 2, 3, 4])
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Identity", ["w"], ["y"])],
        "g",
        [],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.INT4, [4])],
        [weight],
    )
    model = onnx_ir.from_proto(onnx.helper.make_model(graph))
    value = model.graph.initializers["w"]
    int4 = onnx_ir.DataType.INT4
    replacement = onnx_ir.tensor(np.full(4, 5, dtype=int4.numpy()), dtype=int4)

    ir_utils.set_static_tensor(value, replacement)

    assert np.array_equal(value.const_value.numpy().astype(np.int8), [5, 5, 5, 5])


def test_set_static_tensor_on_clone_leaves_source_unchanged():
    """
    Given: A model whose initializer is backed by a writable numpy array, and a clone of it
           (Model.clone() shares tensor objects with its source)
    When: set_static_tensor overwrites the initializer of the clone
    Then: The source model and the array it was built from keep their data
    """
    array = np.array([1.0, 2.0], dtype=np.float32)
    weight = onnx.numpy_helper.from_array(array, "w")
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Identity", ["w"], ["y"])],
        "g",
        [],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [2])],
        [weight],
    )
    model = onnx_ir.from_proto(onnx.helper.make_model(graph))
    model.graph.initializers["w"].const_value = onnx_ir.tensor(array, name="w")
    clone = model.clone()

    ir_utils.set_static_tensor(
        clone.graph.initializers["w"], np.array([9.0, 9.0], dtype=np.float32)
    )

    assert np.array_equal(clone.graph.initializers["w"].const_value.numpy(), [9.0, 9.0])
    assert np.array_equal(model.graph.initializers["w"].const_value.numpy(), [1.0, 2.0])
    assert np.array_equal(array, [1.0, 2.0])


def test_set_static_tensor_stores_lazy_tensor_unread():
    """
    Given: An initializer backed by a writable numpy array
    When: set_static_tensor is given an onnx_ir.LazyTensor
    Then: The Value holds that LazyTensor, and its function has not been called
    """
    weight = onnx.numpy_helper.from_array(np.ones(2, dtype=np.float32), "w")
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Identity", ["w"], ["y"])],
        "g",
        [],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [2])],
        [weight],
    )
    model = onnx_ir.from_proto(onnx.helper.make_model(graph))
    value = model.graph.initializers["w"]
    value.const_value = onnx_ir.tensor(np.ones(2, dtype=np.float32), name="w")
    calls = []

    def evaluate():
        calls.append(1)
        return onnx_ir.tensor(np.full(2, 3, dtype=np.float32))

    lazy = onnx_ir.LazyTensor(
        evaluate, dtype=onnx_ir.DataType.FLOAT, shape=onnx_ir.Shape([2]), name="w"
    )

    ir_utils.set_static_tensor(value, lazy)

    assert value.const_value is lazy
    assert not calls


def test_static_shape_of_initializer():
    """
    Given: An initializer with a declared shape
    When: static_shape is called on its value
    Then: The concrete shape is returned as a tuple
    """
    weight = onnx.numpy_helper.from_array(np.ones((2, 3), dtype=np.float32), "w")
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Identity", ["w"], ["y"])],
        "g",
        [],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [2, 3])],
        initializer=[weight],
    )
    model = onnx_ir.from_proto(onnx.helper.make_model(graph))
    constants = _get_all_constants_ir(model.graph)

    assert ir_utils.static_shape(constants["w"]) == (2, 3)


def test_static_shape_of_constant_output():
    """
    Given: A Constant node output whose shape is unset but whose const_value is cached
    When: static_shape is called on it
    Then: The shape is taken from the constant value
    """
    weight = onnx.numpy_helper.from_array(np.ones((4,), dtype=np.float32), "w")
    graph = onnx.helper.make_graph(
        [
            onnx.helper.make_node("Constant", [], ["w"], value=weight),
            onnx.helper.make_node("Identity", ["w"], ["y"]),
        ],
        "g",
        [],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [4])],
    )
    model = onnx_ir.from_proto(onnx.helper.make_model(graph))
    constants = _get_all_constants_ir(model.graph)
    constants["w"].shape = None

    assert ir_utils.static_shape(constants["w"]) == (4,)


def test_static_shape_without_shape_returns_none():
    """
    Given: A value with no shape and no constant value
    When: static_shape is called on it
    Then: None is returned
    """
    value = onnx_ir.Value(name="v")

    assert ir_utils.static_shape(value) is None


def test_float_dtype_of_none_is_float32():
    """
    Given: No value
    When: float_dtype is called on None
    Then: float32 is returned
    """
    assert ir_utils.float_dtype(None) == np.float32


def test_float_dtype_of_untyped_value_is_float32():
    """
    Given: A value whose dtype is unset
    When: float_dtype is called on it
    Then: float32 is returned
    """
    assert ir_utils.float_dtype(onnx_ir.Value(name="v")) == np.float32


def test_float_dtype_of_float16_value():
    """
    Given: A value of type FLOAT16
    When: float_dtype is called on it
    Then: float16 is returned
    """
    value = onnx_ir.Value(name="v", type=onnx_ir.TensorType(onnx_ir.DataType.FLOAT16))

    assert ir_utils.float_dtype(value) == np.float16


def test_make_dummy_input_matches_declared_inputs():
    """
    Given: A model with a symbolic-batch float input, a fixed-shape bfloat16 input, a
           scalar int64 input, an input with an unnamed dimension and an input without shape
    When: make_dummy_input is called with dynamic_size=3
    Then: Every input gets an array of its dtype, and symbolic dimensions take dynamic_size
    """
    inputs = [
        onnx_ir.Value(
            name="x",
            type=onnx_ir.TensorType(onnx_ir.DataType.FLOAT),
            shape=onnx_ir.Shape(["batch", 4]),
        ),
        onnx_ir.Value(
            name="y",
            type=onnx_ir.TensorType(onnx_ir.DataType.BFLOAT16),
            shape=onnx_ir.Shape([2, 5]),
        ),
        onnx_ir.Value(
            name="z",
            type=onnx_ir.TensorType(onnx_ir.DataType.INT64),
            shape=onnx_ir.Shape([]),
        ),
        onnx_ir.Value(
            name="unnamed_dim",
            type=onnx_ir.TensorType(onnx_ir.DataType.FLOAT),
            shape=onnx_ir.Shape([None, 2]),
        ),
        onnx_ir.Value(name="no_shape", type=onnx_ir.TensorType(onnx_ir.DataType.FLOAT)),
    ]
    graph = onnx_ir.Graph(inputs, [], nodes=[], opset_imports={"": 17})
    model = onnx_ir.Model(graph, ir_version=9)

    dummy = ir_utils.make_dummy_input(model, dynamic_size=3)

    assert list(dummy) == ["x", "y", "z", "unnamed_dim", "no_shape"]
    assert dummy["x"].shape == (3, 4) and dummy["x"].dtype == np.float32
    assert dummy["y"].shape == (2, 5)
    assert dummy["y"].dtype == onnx_ir.DataType.BFLOAT16.numpy()
    assert dummy["z"].shape == () and dummy["z"].dtype == np.int64
    # A dimension with neither a size nor a symbol gets size 0
    assert dummy["unnamed_dim"].shape == (0, 2)
    assert dummy["no_shape"].shape == ()


def test_has_declared_types():
    """
    Given: weighted_if_model (an If whose branches compute and read their own tensors),
           with every shape inferred
    When: has_declared_types is called, before and after a tensor in a branch loses its
          shape, then its dtype
    Then: 1) True while every tensor declares both
          2) Without the shape: False if shapes are required, else True
          3) Without the dtype: False
    """
    model = onnx_ir.from_proto(
        onnx.shape_inference.infer_shapes(models_for_tests.weighted_if_model())
    )
    assert ir_utils.has_declared_types(model, shapes=True)

    _, branch, *_ = model.graphs()
    value = next(value for node in branch for value in node.outputs)
    value.shape = None
    assert not ir_utils.has_declared_types(model, shapes=True)
    assert ir_utils.has_declared_types(model, shapes=False)

    value.dtype = None
    assert not ir_utils.has_declared_types(model, shapes=False)


def _model_with_initializers(arrays: dict) -> onnx_ir.Model:
    initializers = [
        onnx_ir.Value(
            name=name,
            type=onnx_ir.TensorType(onnx_ir.DataType.FLOAT),
            shape=onnx_ir.Shape(arr.shape),
            const_value=onnx_ir.tensor(arr, name=name),
        )
        for name, arr in arrays.items()
    ]
    graph = onnx_ir.Graph(
        [], [], nodes=[], initializers=initializers, opset_imports={"": 17}
    )
    return onnx_ir.Model(graph, ir_version=9)


def test_own_initializers_splits_large_and_small(tmp_path):
    """
    Given: A model with one initializer above 1 MiB and one below it
    When: own_initializers is called with a real directory
    Then: The large initializer is an ExternalTensor above the threshold, the small one
          stays in memory with correct data, and the returned weights file exists
    """
    big = np.arange(512 * 1024, dtype=np.float32).reshape(512, 1024)  # 2 MiB
    small = np.arange(4, dtype=np.float32)
    model = _model_with_initializers({"big": big, "small": small})

    path = ir_utils.own_initializers(model, str(tmp_path))

    inits = model.graph.initializers
    assert isinstance(inits["big"].const_value, onnx_ir.ExternalTensor)
    assert inits["big"].const_value.nbytes > 1024**2
    assert not isinstance(inits["small"].const_value, onnx_ir.ExternalTensor)
    assert np.array_equal(inits["small"].const_value.numpy(), small)
    assert np.array_equal(inits["big"].const_value.numpy(), big)
    assert path is not None and os.path.isfile(path)
    assert os.path.dirname(path) == str(tmp_path)


def test_own_initializers_without_directory_uses_temp_dir():
    """
    Given: A model with one initializer above 1 MiB
    When: own_initializers is called with directory=None
    Then: It succeeds, returns a path inside a directory that exists on disk, and the
          large initializer is an ExternalTensor
    """
    big = np.ones((512, 1024), dtype=np.float32)
    model = _model_with_initializers({"big": big})

    path = ir_utils.own_initializers(model, None)

    assert path is not None
    assert os.path.isdir(os.path.dirname(path))
    assert isinstance(
        model.graph.initializers["big"].const_value, onnx_ir.ExternalTensor
    )


def test_own_initializers_with_weight_names_touches_only_named_ones(tmp_path):
    """
    Given: A model with two large initializers
    When: own_initializers is called with weight_names naming only one of them
    Then: Only the named one becomes an ExternalTensor; the other large initializer's
          const_value object is left exactly as it was (not even copied), unlike the
          default (weight_names=None) path, which touches every initializer in the model
    """
    big_a = np.arange(512 * 1024, dtype=np.float32).reshape(512, 1024)  # 2 MiB
    big_b = np.ones((512, 1024), dtype=np.float32)  # 2 MiB
    model = _model_with_initializers({"big_a": big_a, "big_b": big_b})
    original_big_b_const_value = model.graph.initializers["big_b"].const_value

    path = ir_utils.own_initializers(model, str(tmp_path), weight_names=["big_a"])

    inits = model.graph.initializers
    assert isinstance(inits["big_a"].const_value, onnx_ir.ExternalTensor)
    assert np.array_equal(inits["big_a"].const_value.numpy(), big_a)
    assert inits["big_b"].const_value is original_big_b_const_value
    assert not isinstance(inits["big_b"].const_value, onnx_ir.ExternalTensor)
    assert path is not None and os.path.isfile(path)
    assert os.path.dirname(path) == str(tmp_path)


def test_to_proto_is_self_contained_and_non_destructive(tmp_path):
    """
    Given: A model whose initializer is an ExternalTensor backed by a real file
    When: ir_utils.to_proto is called on it
    Then: The proto serialized and reloaded from a different directory carries the raw
          data without any external-data reference, and the original model's tensor is
          still a valid ExternalTensor with the same values
    """
    data_dir = tmp_path / "weights"
    data_dir.mkdir()
    arr = np.arange(16, dtype=np.float32).reshape(4, 4)
    (data_dir / "w.data").write_bytes(arr.tobytes())
    ext = onnx_ir.ExternalTensor(
        "w.data",
        0,
        arr.nbytes,
        onnx_ir.DataType.FLOAT,
        shape=onnx_ir.Shape(arr.shape),
        name="w",
        base_dir=str(data_dir),
    )
    value = onnx_ir.Value(
        name="w",
        type=onnx_ir.TensorType(onnx_ir.DataType.FLOAT),
        shape=onnx_ir.Shape(arr.shape),
        const_value=ext,
    )
    graph = onnx_ir.Graph(
        [], [], nodes=[], initializers=[value], opset_imports={"": 17}
    )
    model = onnx_ir.Model(graph, ir_version=9)

    proto = ir_utils.to_proto(model)

    # Serialize and reload from a different directory: no external reference may remain
    out_path = tmp_path / "out" / "model.onnx"
    out_path.parent.mkdir()
    onnx.save_model(proto, str(out_path))
    reloaded = onnx.load(str(out_path))
    (init,) = [t for t in reloaded.graph.initializer if t.name == "w"]
    assert init.data_location != onnx.TensorProto.EXTERNAL
    assert len(init.external_data) == 0
    assert np.array_equal(onnx.numpy_helper.to_array(init), arr)

    # The original model is untouched and its tensor still readable
    assert isinstance(model.graph.initializers["w"].const_value, onnx_ir.ExternalTensor)
    assert np.array_equal(model.graph.initializers["w"].const_value.numpy(), arr)


def test_load_to_model_releases_source_external_tensor_mmap(tmp_path):
    """
    Given: A model whose initializer is an ExternalTensor backed by a real file, cloned
           the way per-block subgraph extraction does (the clone shares tensor objects
           with the source, per onnx_ir.Model.clone())
    When: ir_utils.load_to_model materializes the clone's initializers in place
    Then: The copy is correct, and the *source* ExternalTensor's mmap is released (not
          left open) -- otherwise every clone/subgraph extraction that touches an
          initializer leaks one full-file mmap for the rest of the process (e.g. once
          per AdaScale block). The release does not corrupt the source: reading it
          again afterward transparently reopens the same file and returns the same data.
    """
    data_dir = tmp_path / "weights"
    data_dir.mkdir()
    arr = np.arange(16, dtype=np.float32).reshape(4, 4)
    (data_dir / "w.data").write_bytes(arr.tobytes())
    ext = onnx_ir.ExternalTensor(
        "w.data",
        0,
        arr.nbytes,
        onnx_ir.DataType.FLOAT,
        shape=onnx_ir.Shape(arr.shape),
        name="w",
        base_dir=str(data_dir),
    )
    value = onnx_ir.Value(
        name="w",
        type=onnx_ir.TensorType(onnx_ir.DataType.FLOAT),
        shape=onnx_ir.Shape(arr.shape),
        const_value=ext,
    )
    graph = onnx_ir.Graph(
        [], [], nodes=[], initializers=[value], opset_imports={"": 17}
    )
    model = onnx_ir.Model(graph, ir_version=9)
    clone = model.clone()
    source_tensor = model.graph.initializers["w"].const_value

    # Touch it once before cloning/materializing so the mmap actually opens.
    source_tensor.numpy()
    assert source_tensor.raw is not None

    ir_utils.load_to_model(clone)

    assert np.array_equal(clone.graph.initializers["w"].const_value.numpy(), arr)
    assert source_tensor.raw is None

    # Releasing the clone's (shared) tensor does not corrupt the source: it only
    # drops the cached mmap/array, and reading it again transparently reloads
    # from the same file and returns the same data.
    assert np.array_equal(source_tensor.numpy(), arr)
    assert source_tensor.raw is not None
