# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

# pylint: disable=redefined-builtin
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
import ml_dtypes
import numpy as np
import onnx
from typing import Any, Literal, TypeVar, Type, TYPE_CHECKING
from aimet_onnx.common.defs import (
    EncodingType,
    QuantizationDataType,
    float8e4m3fn,
    float8e5m2,
    float16,
    qtype,
)
from aimet_onnx.common import libpymo
from aimet_onnx.common.quantsim import _max_representable_value

if TYPE_CHECKING:
    from aimet_onnx.qc_quantize_op import QcQuantizeOp


T = TypeVar("T", bound="EncodingBase")


class EncodingBase(ABC):
    @abstractmethod
    def to_qnn_encoding_dict(
        self, encoding_version: str | None = None
    ) -> list | dict[str, Any]:
        """
        Convert EncodingBase object to QNN encoding dict format.

        Args:
          encoding_version: Version of QNN encoding format
        """

    @classmethod
    @abstractmethod
    def from_qnn_encoding_dict(
        cls: Type[T],
        encoding_dict: list | dict[str, Any],
        input_shape: tuple[int, ...] | None = None,
        default_channel_axis: int | None = None,
        default_block_axis: int | None = None,
    ) -> T:
        """
        Create EncodingBase object from QNN encoding dict format.

        Args:
            encoding_dict: QNN encoding dict
            input_shape (optional):
                Input shape of the tensor being quantized.
                Used to infer encoding shape for blockwise quantization.
                Only required for 1.0.0 BQ encoding; ignored in all other cases
            default_channel_axis (optional):
                Default channel axis to use if channel axis isn't specified in encoding_dict.
                Required for 1.0.0 BQ encoding;
                optional but recommended for 2.0.0 BQ encoding;
                ignored in all other cases
            default_block_axis (optional):
                Default block axis to use if block axis isn't specified in encoding_dict.
                Only required for 1.0.0 BQ encoding; ignored in all other cases
        """
        subcls = cls.get_subclass(encoding_dict)

        return subcls.from_qnn_encoding_dict(
            encoding_dict,
            input_shape=input_shape,
            default_channel_axis=default_channel_axis,
            default_block_axis=default_block_axis,
        )

    @classmethod
    def get_subclass(cls, encoding_dict) -> Type[EncodingBase]:
        version = cls._infer_encoding_version(encoding_dict)

        if version == "0.6.1":
            subcls = (
                AffineEncoding if encoding_dict[0]["dtype"] == "int" else FloatEncoding
            )
        elif version == "1.0.0":
            if encoding_dict["enc_type"] == EncodingType.LPBQ.name:
                subcls = LPBQEncoding
            elif encoding_dict["dtype"] == "INT":
                subcls = AffineEncoding
            else:
                subcls = FloatEncoding
        else:
            # LPBQ spells its quantized scale per_block_int_scale in 2.0.0, and nests it
            # in y_scale in 2.1.0
            if "per_block_int_scale" in encoding_dict or (
                "int" in encoding_dict["output_dtype"]
                and isinstance(encoding_dict.get("y_scale"), dict)
            ):
                subcls = LPBQEncoding
            elif "int" in encoding_dict["output_dtype"]:
                subcls = AffineEncoding
            elif encoding_dict["output_dtype"] == "float4e2m1":
                # FP4 is only supported as MXFP4 or NVFP4, so validate its scales on load.
                # NVFP4 is the 2.1.0 form, with a quantized scale nested in y_scale.
                subcls = (
                    _NVFP4Encoding
                    if isinstance(encoding_dict.get("y_scale"), dict)
                    else _MXFP4Encoding
                )
            else:
                subcls = FloatEncoding

        return subcls

    @abstractmethod
    def load_to(self, qtzr: QcQuantizeOp) -> None:
        """
        Load encoding to QcQuantizeOp object
        """

    @classmethod
    def _infer_encoding_version(cls, encoding_dict: list | dict[str, Any]) -> str:
        if isinstance(encoding_dict, list):
            version = "0.6.1"
        else:
            version = "1.0.0" if "bw" in encoding_dict else "2.0.0"

        return version

    @classmethod
    @abstractmethod
    def from_quantizer(cls: Type[T], qtzr: QcQuantizeOp) -> T | None:
        """
        Create EncodingBase object from QcQuantizeOp object.

        Args:
            qtzr: QcQuantizeOp object
        """
        if qtzr._encoding_type() == EncodingType.LPBQ:  # pylint:disable = protected-access
            subcls = LPBQEncoding
        elif qtzr.data_type == QuantizationDataType.int:
            subcls = AffineEncoding
        else:
            subcls = FloatEncoding

        return subcls.from_quantizer(qtzr)


class AffineEncoding(EncodingBase):
    """
    Represents an affine quantization encoding.

                                              N..1
                                            ┌─────> 0.6.1 format
                    1..1                    | N..1
    QcQuantizeOp <--------> AffineEncoding ─┼─────> 1.0.0 format
                                            | 1..1
                                            └─────> 2.0.0 format


    Meaning of attributes are as follows:
      x_q = (x / scale - offset).round().clamp(qmin, qmax)
    """

    dtype: str
    channel_axis: int | Literal["auto"] | None = None
    block_axis: int | Literal["auto"] | None = None
    block_size: int | None = None

    def __init__(
        self,
        scale: np.ndarray,
        offset: np.ndarray,
        dtype: str,
        channel_axis: int | Literal["auto"] | None = None,
        block_axis: int | Literal["auto"] | None = None,
        block_size: int | None = None,
    ):
        self.scale = scale
        self.offset = offset
        self.dtype = dtype
        self.channel_axis = channel_axis
        self.block_axis = block_axis
        self.block_size = block_size

        if not isinstance(self.scale, np.ndarray):
            self.scale = np.array(self.scale, dtype=np.float64)

        if not isinstance(self.offset, np.ndarray):
            self.offset = np.array(self.offset, dtype=np.float64)

        if self.scale.shape != self.offset.shape:
            raise ValueError(
                f"Scale shape {self.scale.shape} does not match "
                f"offset shape {self.offset.shape}."
            )

        if self.channel_axis is not None and self.scale.ndim == 0:
            raise ValueError("Channel axis must be None for 0-dimensional scale")

        if self.channel_axis is None and self.scale.ndim != 0:
            if self.scale.shape == (1,):
                self.scale = self.scale.squeeze()
                self.offset = self.offset.squeeze()
            else:
                raise ValueError(
                    f"channel_axis must be specified for {self.scale.ndim}-dimensional scale"
                )

        if (self.block_axis is None) != (self.block_size is None):
            raise ValueError(
                "block_axis and block_size must be both specified or both None."
            )

        if isinstance(self.block_axis, int) and self.scale.ndim < 2:
            choices = " or ".join(
                ["None"] if self.scale.ndim == 0 else ["None", "'auto'"]
            )
            raise ValueError(
                f"block_axis must be {choices} for {self.scale.ndim}-dimensional scale."
            )

    def __repr__(self) -> str:
        attributes = [f"  dtype={self.dtype},"]

        if self.channel_axis is not None:
            attributes.append(f"  channel_axis={self.channel_axis},")

        if self.block_axis is not None:
            attributes.append(f"  block_axis={self.block_axis},")
            attributes.append(f"  block_size={self.block_size},")

        attributes += [
            f"  scale={self.scale},",
            f"  offset={self.offset},",
        ]
        return "\n".join(
            [
                "AffineEncoding(",
                *attributes,
                ")",
            ]
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AffineEncoding):
            return False
        return self.is_equal(other, allow_auto_axis=False)

    def is_equal(self, other: AffineEncoding, allow_auto_axis: bool = False) -> bool:
        return self._allclose(
            other, rtol=0.0, atol=0.0, allow_auto_axis=allow_auto_axis
        )

    def allclose(
        self,
        other: AffineEncoding,
        rtol: float = 1e-05,
        atol: float = 1e-08,
        allow_auto_axis: bool = False,
    ) -> bool:
        return self._allclose(
            other, rtol=rtol, atol=atol, allow_auto_axis=allow_auto_axis
        )

    def _allclose(
        self,
        other: AffineEncoding,
        rtol: float,
        atol: float,
        allow_auto_axis: bool = False,
    ) -> bool:
        if (
            self.dtype != other.dtype
            or self.block_size != other.block_size
            or self.scale.size != other.scale.size
            or self.offset.size != other.offset.size
        ):
            return False

        channel_axis = other.channel_axis
        block_axis = other.block_axis
        scale = other.scale
        offset = other.offset

        if allow_auto_axis:
            if "auto" in (self.channel_axis, other.channel_axis):
                channel_axis = self.channel_axis

            if "auto" in (self.block_axis, other.block_axis):
                block_axis = self.block_axis

            scale = other.scale.reshape(self.scale.shape)
            offset = other.offset.reshape(self.offset.shape)

        return bool(
            self.channel_axis == channel_axis
            and self.block_axis == block_axis
            and np.allclose(self.scale, scale, rtol=rtol, atol=atol)
            and np.array_equal(self.offset, offset)
        )

    def to_signed(self) -> AffineEncoding:
        if self.signed:
            return self

        return AffineEncoding(
            scale=self.scale,
            offset=self.offset + 2 ** (self.bitwidth - 1),
            dtype=f"int{self.bitwidth}",
            channel_axis=self.channel_axis,
            block_axis=self.block_axis,
            block_size=self.block_size,
        )

    def to_unsigned(self) -> AffineEncoding:
        if not self.signed:
            return self

        return AffineEncoding(
            scale=self.scale,
            offset=self.offset - 2 ** (self.bitwidth - 1),
            dtype=f"uint{self.bitwidth}",
            channel_axis=self.channel_axis,
            block_axis=self.block_axis,
            block_size=self.block_size,
        )

    @property
    def signed(self) -> bool:
        unsigned, _ = self.dtype.split("int")
        return not bool(unsigned)

    @property
    def bitwidth(self) -> int:
        _, bitwidth = self.dtype.split("int")
        return int(bitwidth)

    @property
    def qmin(self) -> int:
        unsigned, bitwidth = self.dtype.split("int")

        if unsigned:
            return 0

        return -(2 ** (int(bitwidth) - 1))

    @property
    def qmax(self) -> int:
        unsigned, bitwidth = self.dtype.split("int")

        if unsigned:
            return 2 ** int(bitwidth) - 1

        return 2 ** (int(bitwidth) - 1) - 1

    @property
    def min(self) -> np.ndarray:
        """
        Returns the min value of the quantizer encoding
        """
        return (self.offset + self.qmin) * self.scale

    @property
    def max(self) -> np.ndarray:
        """
        Returns the min value of the quantizer encoding
        """
        return (self.offset + self.qmax) * self.scale

    def to_TfEncoding(self) -> list[libpymo.TfEncoding]:
        """
        Convert AffineEncoding object to list of TfEncoding objects.
        """
        tf_encodings = []
        bitwidth = self.bitwidth
        unsigned_encoding = self.to_unsigned()
        for scale, offset, min, max in zip(
            unsigned_encoding.scale.flatten(),
            unsigned_encoding.offset.flatten(),
            unsigned_encoding.min.flatten(),
            unsigned_encoding.max.flatten(),
        ):
            tf_encoding = libpymo.TfEncoding()
            tf_encoding.min = min
            tf_encoding.max = max
            tf_encoding.delta = scale
            tf_encoding.offset = offset
            tf_encoding.bw = bitwidth
            tf_encodings.append(tf_encoding)

        return tf_encodings

    def to_qnn_encoding_dict(
        self, encoding_version: str | None = None
    ) -> list | dict[str, Any]:
        if encoding_version == "0.6.1":
            return self._to_0_6_1()

        if encoding_version == "1.0.0":
            return self._to_1_0_0()

        if encoding_version in ("2.0.0", "2.1.0"):
            # 2.1.0 only differs from 2.0.0 for encodings with a quantized scale (LPBQ)
            return self._to_2_0_0()

        raise ValueError(
            f"Unsupported encoding version: {encoding_version}. "
            "Supported versions are: 0.6.1, 1.0.0, 2.0.0, 2.1.0."
        )

    def _to_0_6_1(self) -> list[dict[str, Any]]:
        bitwidth = self.bitwidth

        return [
            {
                "min": min_,
                "max": max_,
                "scale": scale_,
                "offset": offset_,
                "bitwidth": bitwidth,
                "dtype": "int",
                "is_symmetric": str(self.signed),
            }
            for min_, max_, scale_, offset_ in zip(
                self.min.flatten().tolist(),
                self.max.flatten().tolist(),
                self.scale.flatten().tolist(),
                # 0.6.1 encoding offset assumes uint
                self.to_unsigned().offset.flatten().tolist(),
            )
        ]

    def _should_permute_to_1_0_0_blockwise_ordering(self) -> bool:
        """
        For Gemm and MatMul operators where the tensor is ordered (in_channels, out_channels),
        the 1.0.0 encoding format expects the encodings to be ordered in (out_channels, in_channels) order
        when blockwise quantization is used.

        This is a short-term fix to handle this until 1.0.0 format is deprecated.
        """
        # Note: This is a hacky way of preventing permute for ConvTranspose encodings,
        # since the quantizer is not aware of the operator type.
        return bool(
            self.block_size
            and self.scale.ndim == 2
            and isinstance(self.channel_axis, int)
            and self.channel_axis in (1, -1)
        )

    def _to_1_0_0(self) -> dict[str, Any]:
        scale = self.scale
        # 1.0.0 encoding offset assumes uint
        offset = self.to_unsigned().offset.astype(np.float64)

        if self._should_permute_to_1_0_0_blockwise_ordering():
            scale = scale.transpose((1, 0))
            offset = offset.transpose((1, 0))

        zero_point_shift = offset % 1.0
        offset = offset // 1.0

        encoding_dict = {
            "dtype": "INT",
            "bw": self.bitwidth,
            "is_sym": self.signed,
            "scale": scale.flatten().tolist(),
            "offset": offset.flatten().tolist(),
        }

        if np.any(zero_point_shift != 0.0):
            encoding_dict["zero_point_shift"] = zero_point_shift.flatten().tolist()

        if self.scale.ndim == 0:
            encoding_dict["enc_type"] = EncodingType.PER_TENSOR.name
        elif self.scale.ndim == 1 and not self.block_size:
            encoding_dict["enc_type"] = EncodingType.PER_CHANNEL.name
        else:
            encoding_dict["enc_type"] = EncodingType.PER_BLOCK.name
            encoding_dict["block_size"] = self.block_size

        return encoding_dict

    def _to_2_0_0(self) -> dict[str, Any]:
        y_scale = self.scale
        y_zero_point = -self.offset
        y_zero_point = y_zero_point.astype(
            np.int64 if np.all(y_zero_point % 1.0 == 0) else np.float64
        )

        if self.block_axis is not None:
            axis = self.block_axis
            block_size = self.block_size
        elif self.channel_axis is not None:
            axis = self.channel_axis
            block_size = None
            y_scale = y_scale.flatten()
            y_zero_point = y_zero_point.flatten()
        else:
            axis = None
            block_size = None
            y_scale = y_scale.squeeze()
            y_zero_point = y_zero_point.squeeze()

        if axis == "auto":
            raise RuntimeError(
                "AffineEncoding with axis='auto' cannot be "
                f"exported to 2.0.0 encoding format; got\n{self}"
            )

        y_scale = y_scale.tolist()
        y_zero_point = None if np.all(y_zero_point == 0) else y_zero_point.tolist()

        ret = {
            "output_dtype": self.dtype,
            "y_scale": y_scale,
        }
        if y_zero_point is not None:
            ret.update({"y_zero_point": y_zero_point})
        if axis is not None:
            ret.update({"axis": axis})
        if block_size is not None:
            ret.update({"block_size": block_size})

        return ret

    @classmethod
    def from_qnn_encoding_dict(
        cls,
        encoding_dict: list | dict[str, Any],
        input_shape: tuple[int, ...] | None = None,
        default_channel_axis: int | None = None,
        default_block_axis: int | None = None,
    ) -> AffineEncoding:
        version = cls._infer_encoding_version(encoding_dict)

        if version == "0.6.1":
            return cls._from_0_6_1(encoding_dict)
        if version == "1.0.0":
            return cls._from_1_0_0(
                encoding_dict,
                input_shape=input_shape,
                default_channel_axis=default_channel_axis,
                default_block_axis=default_block_axis,
            )
        else:
            return cls._from_2_0_0(
                encoding_dict,
                input_shape=input_shape,
                default_channel_axis=default_channel_axis,
                default_block_axis=default_block_axis,
            )

    @classmethod
    def _from_0_6_1(cls, encoding_dict) -> AffineEncoding:
        bitwidth = encoding_dict[0]["bitwidth"]
        signed = encoding_dict[0]["is_symmetric"] == "True"
        dtype = f"int{bitwidth}" if signed else f"uint{bitwidth}"

        scale = np.array(
            [enc["scale"] for enc in encoding_dict],
            dtype=np.float64,
        ).squeeze()
        offset = np.array(
            [enc["offset"] for enc in encoding_dict],
            dtype=np.float64,
        ).squeeze()

        if signed:
            offset += 2 ** (bitwidth - 1)

        channel_axis = None if scale.ndim == 0 else "auto"
        block_axis = None
        block_size = None

        return AffineEncoding(
            scale=scale,
            offset=offset,
            dtype=dtype,
            channel_axis=channel_axis,
            block_axis=block_axis,
            block_size=block_size,
        )

    @classmethod
    def _from_1_0_0(
        cls,
        encoding_dict,
        input_shape: tuple[int, ...] | None = None,
        default_channel_axis: int | None = None,
        default_block_axis: int | None = None,
    ) -> AffineEncoding:
        bitwidth = encoding_dict["bw"]
        signed = encoding_dict["is_sym"]
        dtype = f"int{bitwidth}" if signed else f"uint{bitwidth}"
        scale = np.array(encoding_dict["scale"], dtype=np.float64)
        offset = np.array(encoding_dict["offset"], dtype=np.float64)
        zero_point_shift = encoding_dict.get("zero_point_shift", 0.0)
        offset += zero_point_shift

        encoding_shape = scale.shape

        if encoding_dict["enc_type"] == EncodingType.PER_TENSOR.name:
            channel_axis = None
            block_axis = None
            block_size = None
            encoding_shape = []
        elif encoding_dict["enc_type"] == EncodingType.PER_CHANNEL.name:
            channel_axis = (
                "auto" if default_channel_axis is None else default_channel_axis
            )
            block_axis = None
            block_size = None
            encoding_shape = [scale.size]
        elif encoding_dict["enc_type"] == EncodingType.PER_BLOCK.name:
            channel_axis = (
                "auto" if default_channel_axis is None else default_channel_axis
            )
            block_axis = "auto" if default_block_axis is None else default_block_axis
            block_size = encoding_dict["block_size"]

            if (
                input_shape is not None
                and isinstance(channel_axis, int)
                and isinstance(block_axis, int)
            ):
                # Convert to positive index
                channel_axis = (len(input_shape) + channel_axis) % len(input_shape)
                block_axis = (len(input_shape) + block_axis) % len(input_shape)

                encoding_shape = [
                    dim
                    if axis == channel_axis
                    else dim // block_size
                    if axis == block_axis and block_size
                    else 1
                    for axis, dim in enumerate(input_shape)
                ]
        else:
            raise RuntimeError(f"Unsupported enc_type: {encoding_dict['enc_type']}")

        encoding = AffineEncoding(
            scale=scale.reshape(encoding_shape),
            offset=offset.reshape(encoding_shape),
            dtype=dtype,
            channel_axis=channel_axis,
            block_axis=block_axis,
            block_size=block_size,
        )

        # Legacy behavior is to shift offset by qmin
        encoding.offset -= encoding.qmin

        if encoding._should_permute_to_1_0_0_blockwise_ordering():
            # Reverse the temporary permutation done during export to 1.0.0 format
            encoding = AffineEncoding(
                scale=scale.reshape(*reversed(encoding_shape)).transpose((1, 0)),
                offset=offset.reshape(*reversed(encoding_shape)).transpose((1, 0)),
                dtype=dtype,
                channel_axis=channel_axis,
                block_axis=block_axis,
                block_size=block_size,
            )

        return encoding

    @classmethod
    def _from_2_0_0(
        cls,
        encoding_dict,
        input_shape: tuple[int, ...] | None = None,  # pylint: disable=unused-argument
        default_channel_axis: int | None = None,
        default_block_axis: int | None = None,  # pylint: disable=unused-argument
    ) -> AffineEncoding:
        if "per_block_int_scale" in encoding_dict:
            raise NotImplementedError("LPBQ encodings are not supported")

        scale = np.array(encoding_dict["y_scale"], dtype=np.float64)
        zp = encoding_dict.get("y_zero_point", None)

        if zp is None:
            offset = np.zeros_like(scale, dtype=np.float64)
        else:
            offset = -np.array(zp, dtype=np.float64)

        if "block_size" in encoding_dict:
            channel_axis = (
                "auto" if default_channel_axis is None else default_channel_axis
            )
            block_axis = encoding_dict["axis"]
            block_size = encoding_dict["block_size"]
        else:
            channel_axis = encoding_dict.get("axis", None)
            block_axis = None
            block_size = None

        return AffineEncoding(
            scale=scale,
            offset=offset,
            dtype=encoding_dict["output_dtype"],
            channel_axis=channel_axis,
            block_axis=block_axis,
            block_size=block_size,
        )

    @classmethod
    def from_quantizer(cls, qtzr: QcQuantizeOp) -> AffineEncoding | None:
        # pylint: disable=protected-access
        if not qtzr.enabled:
            return None

        if qtzr.quant_info.usePerChannelMode:
            # Per-channel scale is a vector, so an axis must be emitted alongside it.
            # Source the axis from quant_info -- the same fields _encoding_shape() uses
            # to shape the scale vector -- rather than tensor_quantizer_params, whose
            # channel_axis is unset for fused/derived int32 bias quantizers.
            channel_axis = qtzr.quant_info.channelAxis
            block_size = qtzr.quant_info.blockSize or None
            block_axis = None if block_size is None else qtzr.quant_info.blockAxis
        else:
            channel_axis = None
            block_size = None
            block_axis = None

        encodings = qtzr.get_encodings()

        if encodings is None:
            # This means one of the three:
            #   1. This quantizer not enabled
            #   2. This quantizer not initialized
            #   3. This quantizer is a floating point quantizer
            # In any case, this corresponds to no-encoding in encoding_version 2.0.0
            return None

        signed = qtzr.use_symmetric_encodings
        bw = encodings[0].bw

        scale = np.array([e.delta for e in encodings])
        offset = np.array([e.offset for e in encodings])

        if signed:
            dtype = f"int{bw}"
            offset += 2 ** (bw - 1)
        else:
            dtype = f"uint{bw}"

        return AffineEncoding(
            scale=scale.reshape(qtzr._encoding_shape()),
            offset=offset.reshape(qtzr._encoding_shape()),
            dtype=dtype,
            channel_axis=channel_axis,
            block_axis=block_axis,
            block_size=block_size,
        )

    def load_to(self, qtzr: QcQuantizeOp) -> None:
        """
        Load encoding to QcQuantizeOp object
        """
        if (
            self.channel_axis is not None or self.block_axis is not None
        ) and qtzr.tensor_quantizer_params is None:
            raise RuntimeError(
                "QcQuantizeOp.tensor_quantizer_params is None; cannot set "
                "channel/block quantization."
            )

        if isinstance(self.channel_axis, int):
            qtzr.tensor_quantizer_params.channel_axis = self.channel_axis

        if isinstance(self.block_axis, int):
            qtzr.tensor_quantizer_params.block_axis = self.block_axis

        if self.channel_axis is None:
            qtzr.enable_per_channel_quantization(False)
        else:
            qtzr.enable_per_channel_quantization(True)

            if self.block_axis is None:
                # block_size=0 indicates no block quantization
                qtzr._enable_blockwise_quantization(block_size=0)  # pylint: disable=protected-access
            else:
                if not isinstance(self.block_size, int):
                    raise RuntimeError(
                        f"Cannot load encoding with block_size={self.block_size} to QcQuantizeOp."
                    )
                qtzr._enable_blockwise_quantization(block_size=self.block_size)  # pylint: disable=protected-access

        zero_point_shift = (self.offset % 1.0).flatten()
        if len(set(zero_point_shift.tolist())) > 1:
            raise RuntimeError(
                "Value of zero-point-shift must be the same for all encodings"
            )

        qtzr.set_precision(qtype.int(self.bitwidth))
        qtzr.use_symmetric_encodings = self.signed
        qtzr.use_strict_symmetric = self.signed and bool(np.all(self.offset == 1))
        qtzr.use_unsigned_symmetric = self.signed and bool(
            np.all(self.offset == 2 ** (self.bitwidth - 1))
        )
        qtzr.quant_info.tensorQuantizerRef.setEncodings(self.to_TfEncoding())
        qtzr.quant_info.tensorQuantizerRef.setZeroPointShift(zero_point_shift[0])
        qtzr.op_mode = libpymo.TensorQuantizerOpMode.quantizeDequantize


class LPBQEncoding(AffineEncoding):
    per_channel_float_scale: np.ndarray
    per_block_int_scale: np.ndarray
    dtype: str
    channel_axis: int | Literal["auto"]
    block_axis: int | Literal["auto"]
    block_size: int
    decompressed_dtype: str

    def decompressed_bitwidth(self) -> int:
        _, bitwidth = self.decompressed_dtype.split("int")
        return int(bitwidth)

    def __init__(  # pylint: disable=super-init-not-called
        self,
        per_channel_float_scale: np.ndarray,
        per_block_int_scale: np.ndarray,
        dtype: str,
        channel_axis: int | Literal["auto"] | None,
        block_axis: int | Literal["auto"] | None,
        block_size: int | None,
        decompressed_dtype: str | None = None,
    ):
        if per_block_int_scale.ndim == 2:
            if channel_axis == "auto" and isinstance(block_axis, int):
                channel_axis = (block_axis + 1) % 2

            if block_axis == "auto" and isinstance(channel_axis, int):
                block_axis = (channel_axis + 1) % 2

            if per_channel_float_scale.ndim == 1:
                per_channel_float_scale = per_channel_float_scale.reshape(
                    (per_channel_float_scale.size, 1)
                    if channel_axis in (0, -2)
                    else (1, per_channel_float_scale.size)
                )

        self.per_channel_float_scale = per_channel_float_scale
        self.per_block_int_scale = per_block_int_scale
        self.dtype = dtype
        self.channel_axis = channel_axis
        self.block_axis = block_axis
        self.block_size = block_size
        self.decompressed_dtype = decompressed_dtype or (
            f"int{self.bitwidth * 2}" if self.signed else f"uint{self.bitwidth * 2}"
        )

        if (
            self.channel_axis is None
            or self.block_axis is None
            or self.block_size is None
        ):
            raise ValueError(
                "LPBQEncoding requires channel_axis, block_axis and block_size to be specified; got "
                f"channel_axis={self.channel_axis}, "
                f"block_axis={self.block_axis}, "
                f"block_size={self.block_size}."
            )

        if self.per_block_int_scale.ndim != self.per_channel_float_scale.ndim:
            raise ValueError(
                "per_channel_float_scale and per_block_int_scale "
                "must have the same number of dimensions; got "
                f"per_channel_float_scale.ndim={self.per_channel_float_scale.ndim}, "
                f"per_block_int_scale.ndim={self.per_block_int_scale.ndim}, "
            )

        if isinstance(self.block_axis, int):
            if self.per_block_int_scale.ndim < 2:
                raise ValueError(
                    "block_axis must be 'auto' for "
                    f"{self.per_block_int_scale.ndim}-dimensional per_block_int_scale."
                )
            # Convert to positive index
            self.block_axis = (
                self.per_block_int_scale.ndim + self.block_axis
            ) % self.per_block_int_scale.ndim

            if not (
                self.per_channel_float_scale.shape[: self.block_axis]
                == self.per_block_int_scale.shape[: self.block_axis]
                and self.per_channel_float_scale.shape[self.block_axis + 1 :]
                == self.per_block_int_scale.shape[self.block_axis + 1 :]
            ):
                raise ValueError(
                    "per_channel_float_scale and per_block_int_scale shapes are incompatible; got "
                    f"per_channel_float_scale.shape={self.per_channel_float_scale.shape}, "
                    f"per_block_int_scale.shape={self.per_block_int_scale.shape}, "
                )

    def __repr__(self) -> str:
        return "\n".join(
            [
                "LPBQEncoding(",
                f"  dtype={self.dtype},",
                f"  decompressed_dtype={self.decompressed_dtype},",
                f"  channel_axis={self.channel_axis},",
                f"  block_axis={self.block_axis},",
                f"  block_size={self.block_size},",
                f"  per_channel_float_scale={self.per_channel_float_scale},",
                f"  per_block_int_scale={self.per_block_int_scale},",
                ")",
            ]
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LPBQEncoding):
            return False
        return self.is_equal(other, allow_auto_axis=False)

    def is_equal(self, other: LPBQEncoding, allow_auto_axis: bool = False) -> bool:
        return self._allclose(
            other, rtol=0.0, atol=0.0, allow_auto_axis=allow_auto_axis
        )

    def allclose(
        self,
        other: LPBQEncoding,
        rtol: float = 1e-05,
        atol: float = 1e-08,
        allow_auto_axis: bool = False,
    ) -> bool:
        return self._allclose(
            other, rtol=rtol, atol=atol, allow_auto_axis=allow_auto_axis
        )

    def _allclose(
        self,
        other: LPBQEncoding,
        rtol: float,
        atol: float,
        allow_auto_axis: bool = False,
    ) -> bool:
        if (
            self.dtype != other.dtype
            or self.block_size != other.block_size
            or self.per_block_int_scale.size != other.per_block_int_scale.size
            or self.per_channel_float_scale.size != other.per_channel_float_scale.size
        ):
            return False

        channel_axis = other.channel_axis
        block_axis = other.block_axis
        per_channel_float_scale = other.per_channel_float_scale
        per_block_int_scale = other.per_block_int_scale

        if allow_auto_axis:
            if "auto" in (self.channel_axis, other.channel_axis):
                channel_axis = self.channel_axis

            if "auto" in (self.block_axis, other.block_axis):
                block_axis = self.block_axis

            per_channel_float_scale = other.per_channel_float_scale.reshape(
                self.per_channel_float_scale.shape
            )
            per_block_int_scale = other.per_block_int_scale.reshape(
                self.per_block_int_scale.shape
            )

        return bool(
            self.channel_axis == channel_axis
            and self.block_axis == block_axis
            and np.allclose(
                self.per_channel_float_scale,
                per_channel_float_scale,
                rtol=rtol,
                atol=atol,
            )
            and np.array_equal(self.per_block_int_scale, per_block_int_scale)
        )

    def to_qnn_encoding_dict(
        self, encoding_version: str | None = None
    ) -> dict[str, Any]:
        if encoding_version == "1.0.0":
            return self._to_1_0_0()
        if encoding_version == "2.0.0":
            return self._to_2_0_0()
        if encoding_version == "2.1.0":
            return self._to_2_1_0()

        raise ValueError(
            f"Unsupported encoding version: {encoding_version}. "
            "Supported versions are: 1.0.0, 2.0.0, 2.1.0."
        )

    def _should_permute_to_1_0_0_blockwise_ordering(self) -> bool:
        """
        For Gemm and MatMul operators where the tensor is ordered (in_channels, out_channels),
        the 1.0.0 encoding format expects the encodings to be ordered in (out_channels, in_channels) order
        when blockwise quantization is used.

        This is a short-term fix to handle this until 1.0.0 format is deprecated.
        """
        # Note: This is a hacky way of preventing permute for ConvTranspose encodings,
        # since the quantizer is not aware of the operator type.
        return bool(
            self.block_size
            and self.per_block_int_scale.ndim == 2
            and isinstance(self.channel_axis, int)
            and self.channel_axis in (1, -1)
        )

    def _to_1_0_0(self) -> dict[str, Any]:
        per_block_int_scale = self.per_block_int_scale.astype(np.int64)

        if self._should_permute_to_1_0_0_blockwise_ordering():
            per_block_int_scale = per_block_int_scale.transpose((1, 0))

        offset = -(2 ** (self.decompressed_bitwidth() - 1))
        return {
            "dtype": "INT",
            "enc_type": EncodingType.LPBQ.name,
            "compressed_bw": self.bitwidth,
            "bw": self.decompressed_bitwidth(),
            "is_sym": True,
            "scale": self.per_channel_float_scale.flatten().tolist(),
            "per_block_int_scale": per_block_int_scale.flatten().tolist(),
            "offset": [offset] * self.per_channel_float_scale.size,
            "block_size": self.block_size,
        }

    def _to_2_0_0(self) -> dict[str, Any]:
        if self.decompressed_bitwidth() != self.bitwidth * 2:
            raise RuntimeError(
                "LPBQEncoding with decompressed_bitwidth != 2 * bitwidth cannot be "
                f"exported to 2.0.0 encoding format; got\n{self}"
            )

        return {
            "output_dtype": self.dtype,
            "per_channel_float_scale": self.per_channel_float_scale.tolist(),
            "per_block_int_scale": self.per_block_int_scale.astype(np.int64).tolist(),
            "axis": self.block_axis,
            "block_size": self.block_size,
        }

    def _to_2_1_0(self) -> dict[str, Any]:
        """
        2.1.0 nests the integer block scales in y_scale, dequantized by the per-channel
        float scales along the channel axis, as aimet-torch exports LPBQ.
        """
        encoding = self._to_2_0_0()
        if not isinstance(self.channel_axis, int):
            raise RuntimeError(
                f"{type(self).__name__} with channel_axis={self.channel_axis!r} cannot be "
                f"exported to 2.1.0 encoding format; got\n{self}"
            )

        return {
            "output_dtype": encoding["output_dtype"],
            "y_scale": {
                "x": encoding["per_block_int_scale"],
                "x_scale": self.per_channel_float_scale.flatten().tolist(),
                "axis": self.channel_axis,
            },
            "axis": encoding["axis"],
            "block_size": encoding["block_size"],
        }

    @classmethod
    def from_qnn_encoding_dict(
        cls,
        encoding_dict: list | dict[str, Any],
        input_shape: tuple[int, ...] | None = None,
        default_channel_axis: int | None = None,
        default_block_axis: int | None = None,
    ) -> LPBQEncoding:
        version = cls._infer_encoding_version(encoding_dict)

        if version == "0.6.1":
            raise RuntimeError(
                "LPBQEncoding cannot be created from 0.6.1 encoding format."
            )
        elif version == "1.0.0":
            return cls._from_1_0_0(
                encoding_dict,
                input_shape=input_shape,
                default_channel_axis=default_channel_axis,
                default_block_axis=default_block_axis,
            )
        else:
            return cls._from_2_0_0(encoding_dict)

    @classmethod
    def _from_1_0_0(
        cls,
        encoding_dict,
        input_shape: tuple[int, ...] | None = None,
        default_channel_axis: int | None = None,
        default_block_axis: int | None = None,
    ) -> LPBQEncoding:
        bitwidth = encoding_dict["compressed_bw"]
        dtype = f"int{bitwidth}"
        decompressed_bw = encoding_dict["bw"]
        decompressed_dtype = f"int{decompressed_bw}"
        per_channel_float_scale = np.array(encoding_dict["scale"], dtype=np.float64)
        per_block_int_scale = np.array(
            encoding_dict["per_block_int_scale"], dtype=np.int32
        )
        block_size = encoding_dict["block_size"]
        channel_axis = "auto"
        block_axis = "auto"

        if (
            input_shape is not None
            and default_channel_axis is not None
            and default_block_axis is not None
        ):
            # Convert to positive index
            channel_axis = (len(input_shape) + default_channel_axis) % len(input_shape)
            block_axis = (len(input_shape) + default_block_axis) % len(input_shape)

            per_block_int_scale = per_block_int_scale.reshape(
                [
                    dim
                    if axis == channel_axis
                    else dim // block_size
                    if axis == block_axis
                    else 1
                    for axis, dim in enumerate(input_shape)
                ]
            )
            per_channel_float_scale = per_channel_float_scale.reshape(
                [
                    dim if axis == channel_axis else 1
                    for axis, dim in enumerate(input_shape)
                ]
            )

        encoding = LPBQEncoding(
            per_channel_float_scale=per_channel_float_scale,
            per_block_int_scale=per_block_int_scale,
            dtype=dtype,
            channel_axis=channel_axis,
            block_axis=block_axis,
            block_size=block_size,
            decompressed_dtype=decompressed_dtype,
        )

        if encoding._should_permute_to_1_0_0_blockwise_ordering():
            # Reverse the temporary permutation done during export to 1.0.0 format
            encoding = LPBQEncoding(
                per_channel_float_scale=per_channel_float_scale,
                per_block_int_scale=per_block_int_scale.reshape(
                    *reversed(encoding.per_block_int_scale.shape)
                ).transpose((1, 0)),
                dtype=dtype,
                channel_axis=channel_axis,
                block_axis=block_axis,
                block_size=block_size,
                decompressed_dtype=decompressed_dtype,
            )

        return encoding

    @classmethod
    def _from_2_0_0(
        cls,
        encoding_dict,
        input_shape: tuple[int, ...] | None = None,  # pylint: disable=unused-argument
        default_channel_axis: int | None = None,
        default_block_axis: int | None = None,  # pylint: disable=unused-argument
    ) -> LPBQEncoding:
        block_size = encoding_dict["block_size"]
        channel_axis = "auto" if default_channel_axis is None else default_channel_axis

        if isinstance(encoding_dict.get("y_scale"), dict):
            # 2.1.0: integer block scales nested in y_scale, with flat per-channel scales
            y_scale = encoding_dict["y_scale"]
            per_block_int_scale = np.array(y_scale["x"], dtype=np.int64)
            per_channel_float_scale = np.array(y_scale["x_scale"], dtype=np.float64)
            channel_axis = y_scale.get("axis", channel_axis)

            block_axis = encoding_dict["axis"] % per_block_int_scale.ndim
            shape = list(per_block_int_scale.shape)
            shape[block_axis] = 1
            if per_channel_float_scale.size == math.prod(shape):
                per_channel_float_scale = per_channel_float_scale.reshape(shape)
        else:
            per_channel_float_scale = np.array(
                encoding_dict["per_channel_float_scale"], dtype=np.float64
            )
            per_block_int_scale = np.array(
                encoding_dict["per_block_int_scale"], dtype=np.int64
            )

        return LPBQEncoding(
            per_channel_float_scale=per_channel_float_scale,
            per_block_int_scale=per_block_int_scale,
            dtype=encoding_dict["output_dtype"],
            channel_axis=channel_axis,
            block_axis=encoding_dict["axis"],
            block_size=block_size,
        )

    @classmethod
    def from_quantizer(cls, qtzr: QcQuantizeOp) -> LPBQEncoding | None:
        # pylint: disable=protected-access
        if not qtzr.enabled:
            return None

        if qtzr.quant_info.usePerChannelMode and qtzr.tensor_quantizer_params:
            block_size = qtzr.quant_info.blockSize or None
        else:
            block_size = None

        if not block_size:
            raise RuntimeError("LPBQEncoding requires block_size to be specified.")

        channel_axis = qtzr.tensor_quantizer_params.channel_axis
        block_axis = qtzr.tensor_quantizer_params.block_axis

        encodings = qtzr.get_encodings()

        if encodings is None:
            # This means one of the three:
            #   1. This quantizer not enabled
            #   2. This quantizer not initialized
            #   3. This quantizer is a floating point quantizer
            # In any case, this corresponds to no-encoding in encoding_version 2.0.0
            return None

        compressed_bw = qtzr.bitwidth
        scale_encoding = qtzr._scale_encoding_dict()
        decompressed_bw = scale_encoding["input_dtype"].bits + compressed_bw

        return LPBQEncoding(
            per_channel_float_scale=scale_encoding["x_scale"],
            per_block_int_scale=scale_encoding["x"],
            dtype=f"int{compressed_bw}",
            decompressed_dtype=f"int{decompressed_bw}",
            channel_axis=channel_axis,
            block_axis=block_axis,
            block_size=block_size,
        )

    def load_to(self, qtzr: QcQuantizeOp) -> None:
        """
        Load encoding to QcQuantizeOp object
        """
        # pylint:disable = protected-access
        from aimet_onnx.qc_quantize_op import LPBQScaleQuantizer

        super().load_to(qtzr)

        qtzr._scale_quantizer = LPBQScaleQuantizer(
            self.decompressed_bitwidth() - self.bitwidth
        )

    @property
    def scale(self) -> np.ndarray:
        """
        Get the effective scale of the LPBQEncoding.
        """
        try:
            return self.per_block_int_scale * self.per_channel_float_scale
        except ValueError as e:
            raise ValueError(
                "Failed to compute combined scale from per_channel_float_scale and "
                "per_block_int_scale due to incompatible shapes; got "
                f"per_channel_float_scale.shape={self.per_channel_float_scale.shape}, "
                f"per_block_int_scale.shape={self.per_block_int_scale.shape}. "
            ) from e

    @property
    def offset(self) -> np.ndarray:
        centroid = math.ceil((self.qmax + self.qmin) / 2)
        return np.full(self.per_block_int_scale.shape, -centroid, dtype=np.float64)

    def to_signed(self) -> AffineEncoding:
        if self.signed:
            return self

        return LPBQEncoding(
            per_channel_float_scale=self.per_channel_float_scale,
            per_block_int_scale=self.per_block_int_scale,
            dtype=f"int{self.bitwidth}",
            channel_axis=self.channel_axis,
            block_axis=self.block_axis,
            block_size=self.block_size,
            decompressed_dtype=f"int{self.decompressed_bitwidth()}",
        )

    def to_unsigned(self) -> LPBQEncoding:
        if not self.signed:
            return self

        return LPBQEncoding(
            per_channel_float_scale=self.per_channel_float_scale,
            per_block_int_scale=self.per_block_int_scale,
            dtype=f"uint{self.bitwidth}",
            channel_axis=self.channel_axis,
            block_axis=self.block_axis,
            block_size=self.block_size,
            decompressed_dtype=f"uint{self.decompressed_bitwidth()}",
        )


@dataclass(frozen=True, eq=False)
class FloatEncoding(EncodingBase):
    """
    Encoding object for float quantization.

    Covers two kinds of float quantization, distinguished by whether a scale is present:

    * **Plain cast** (fp16, bf16): ``scale`` is None. The tensor is simulated by rounding
      to the nearest representable value of the target format. There is no calibrated
      state, so 2.0.0 export emits no encoding for these.
    * **Scaled** (float8e4m3fn, float8e5m2): ``scale`` is set. The tensor is simulated as
      ``fake_cast_to_float(x / scale) * scale``, which is ``onnx::QuantizeLinear`` with a
      float8 ``y_zero_point`` of 0. Float8's dynamic range is too narrow to use unscaled,
      so a calibrated scale is required.

    Structured after ``aimet_torch.quantization.float.FloatEncoding``, which likewise
    holds a format description plus a scale in a single class.
    """

    exponent_bits: int
    mantissa_bits: int
    finite: bool = False
    unsigned_zero: bool = False
    scale: np.ndarray | None = None
    channel_axis: int | Literal["auto"] | None = None
    block_axis: int | Literal["auto"] | None = None
    block_size: int | None = None

    def __post_init__(self):
        if self.scale is None:
            if self.channel_axis is not None or self.block_axis is not None:
                raise ValueError(
                    "channel_axis and block_axis require a scale; a plain-cast float "
                    "encoding has no scale to lay out."
                )
            return

        if not isinstance(self.scale, np.ndarray):
            self._set("scale", np.array(self.scale, dtype=np.float64))

        self._validate_granularity()

    def _set(self, name: str, value: Any) -> None:
        """Assign to a field of this frozen encoding during construction."""
        object.__setattr__(self, name, value)

    def _validate_granularity(self):
        """
        Mirrors the shape/axis validation in :class:`AffineEncoding`, so a scaled float
        encoding rejects the same malformed inputs an affine one does.
        """
        if self.channel_axis is not None and self.scale.ndim == 0:
            raise ValueError("Channel axis must be None for 0-dimensional scale")

        if self.channel_axis is None and self.scale.ndim != 0:
            if self.scale.shape == (1,):
                self._set("scale", self.scale.squeeze())
            else:
                raise ValueError(
                    f"channel_axis must be specified for {self.scale.ndim}-dimensional scale"
                )

        if (self.block_axis is None) != (self.block_size is None):
            raise ValueError(
                "block_axis and block_size must be both specified or both None."
            )

        if isinstance(self.block_axis, int) and self.scale.ndim < 2:
            choices = " or ".join(
                ["None"] if self.scale.ndim == 0 else ["None", "'auto'"]
            )
            raise ValueError(
                f"block_axis must be {choices} for {self.scale.ndim}-dimensional scale."
            )

    @property
    def _format(self) -> tuple[int, int, bool, bool]:
        return (
            self.exponent_bits,
            self.mantissa_bits,
            self.finite,
            self.unsigned_zero,
        )

    def __repr__(self) -> str:
        if self.scale is None:
            return (
                f"{type(self).__name__}(exponent_bits={self.exponent_bits}, "
                f"mantissa_bits={self.mantissa_bits}, finite={self.finite}, "
                f"unsigned_zero={self.unsigned_zero})"
            )

        attributes = [f"  dtype={self.dtype},"]
        if self.channel_axis is not None:
            attributes.append(f"  channel_axis={self.channel_axis},")
        if self.block_axis is not None:
            attributes.append(f"  block_axis={self.block_axis},")
            attributes.append(f"  block_size={self.block_size},")
        if self.scale is not None:
            attributes.append(f"  scale={self.scale},")
        return "\n".join([f"{type(self).__name__}(", *attributes, ")"])

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return False
        return self.is_equal(other, allow_auto_axis=False)

    def is_equal(self, other: FloatEncoding, allow_auto_axis: bool = False) -> bool:
        return self._allclose(
            other, rtol=0.0, atol=0.0, allow_auto_axis=allow_auto_axis
        )

    def allclose(
        self,
        other: FloatEncoding,
        rtol: float = 1e-05,
        atol: float = 1e-08,
        allow_auto_axis: bool = False,
    ) -> bool:
        return self._allclose(
            other, rtol=rtol, atol=atol, allow_auto_axis=allow_auto_axis
        )

    def _allclose(
        self,
        other: FloatEncoding,
        rtol: float,
        atol: float,
        allow_auto_axis: bool = False,
    ) -> bool:
        if not isinstance(other, FloatEncoding) or self._format != other._format:  # pylint: disable=protected-access
            return False
        if (self.scale is None) != (other.scale is None):
            return False
        if self.scale is None:
            return True
        if self.block_size != other.block_size or self.scale.size != other.scale.size:
            return False

        channel_axis = other.channel_axis
        block_axis = other.block_axis
        scale = other.scale

        if allow_auto_axis:
            if "auto" in (self.channel_axis, other.channel_axis):
                channel_axis = self.channel_axis
            if "auto" in (self.block_axis, other.block_axis):
                block_axis = self.block_axis
            scale = other.scale.reshape(self.scale.shape)

        return bool(
            self.channel_axis == channel_axis
            and self.block_axis == block_axis
            and np.allclose(self.scale, scale, rtol=rtol, atol=atol)
        )

    def __hash__(self) -> int:
        # Hash the format only. The fields are frozen, but a scale array's contents can
        # still be mutated in place, so hashing them would let an encoding go missing from
        # a set it was added to. Equal encodings still hash equally, and for a plain-cast
        # encoding this is the same tuple hash the frozen dataclass generated before.
        return hash(self._format)

    @property
    def onnx_dtype(self) -> int:
        """ONNX TensorProto data type for this float format."""
        try:
            return _FLOAT_FORMAT_TO_ONNX_DTYPE[self._format]
        except KeyError as e:
            raise RuntimeError(
                f"No ONNX data type for float format with {self.exponent_bits} exponent "
                f"bits, {self.mantissa_bits} mantissa bits, finite={self.finite}, "
                f"unsigned_zero={self.unsigned_zero}"
            ) from e

    @property
    def dtype(self) -> str:
        """Name of the float format, e.g. ``"float8e4m3fn"``."""
        return onnx.TensorProto.DataType.Name(self.onnx_dtype).lower()

    @property
    def bitwidth(self) -> int:
        """Total width of the format, including the sign bit."""
        return self.exponent_bits + self.mantissa_bits + 1

    @property
    def max_representable(self) -> float:
        """
        Largest finite magnitude the format can represent.

        Reuse the common Python helper that is kept in parity with the C++ runtime.
        """
        return _max_representable_value(
            qtype.float(
                self.exponent_bits,
                self.mantissa_bits,
                self.finite,
                self.unsigned_zero,
            )
        )

    @property
    def is_scaled(self) -> bool:
        """True if this format is simulated through a calibrated scale."""
        return self.scale is not None

    def _encoding_type(self) -> EncodingType:
        if self.channel_axis is None:
            return EncodingType.PER_TENSOR
        if self.block_axis is None:
            return EncodingType.PER_CHANNEL
        return EncodingType.PER_BLOCK

    def to_TfEncoding(self) -> list[libpymo.TfEncoding]:
        """
        Convert to a list of TfEncoding objects.

        Only scaled formats have a grid to describe. The C++ float kernel reads only
        ``delta``; ``min``/``max`` are populated with the representable range of the
        format so that consumers which inspect them see the true bounds.
        """
        if self.scale is None:
            raise RuntimeError(
                f"{self.dtype} is simulated by a plain cast and has no encoding to "
                "convert to TfEncoding."
            )

        max_representable = self.max_representable

        tf_encodings = []
        for scale in np.asarray(self.scale, dtype=np.float64).flatten():
            tf_encoding = libpymo.TfEncoding()
            tf_encoding.delta = scale
            tf_encoding.offset = 0
            tf_encoding.min = -max_representable * scale
            tf_encoding.max = max_representable * scale
            tf_encoding.bw = self.bitwidth
            tf_encodings.append(tf_encoding)

        return tf_encodings

    def to_qnn_encoding_dict(
        self, encoding_version: str | None = None
    ) -> list | dict[str, Any]:
        if encoding_version == "0.6.1":
            return self._to_0_6_1()

        if encoding_version == "1.0.0":
            return self._to_1_0_0()

        if encoding_version in ("2.0.0", "2.1.0"):
            # 2.1.0 only differs from 2.0.0 for encodings with a quantized scale (NVFP4)
            return self._to_2_0_0()

        raise ValueError(
            f"Unsupported encoding version: {encoding_version}. "
            "Supported versions are: 0.6.1, 1.0.0, 2.0.0, 2.1.0"
        )

    def _assert_legacy_representable(self, encoding_version: str):
        """
        The 0.6.1 and 1.0.0 QNN schemas describe integer affine grids (bitwidth, is_sym,
        offset) and carry no scale for float types, so float16 is the only float encoding
        they can represent.
        """
        if self != _float16:
            raise RuntimeError(
                f"{self.dtype} cannot be exported to {encoding_version} encoding "
                "format; use the 2.0.0 format or onnx QDQ export instead."
            )

    def _to_0_6_1(self) -> list[dict[str, Any]]:
        self._assert_legacy_representable("0.6.1")
        return [{"bitwidth": 16, "dtype": "float"}]

    def _to_1_0_0(self) -> dict[str, Any]:
        self._assert_legacy_representable("1.0.0")
        return {
            "dtype": "FLOAT",
            "bw": 16,
            "enc_type": EncodingType.PER_TENSOR.name,
        }

    def _to_2_0_0(self) -> dict[str, Any]:
        if self.scale is None:
            # v2.0.0 doesn't treat plain-cast floats as quantized dtypes
            if self._format in (
                _float16._format,  # pylint: disable=protected-access
                _bfloat16._format,  # pylint: disable=protected-access
            ):
                return {}
            raise RuntimeError(
                f"{self.dtype} cannot be exported to 2.0.0 encoding format without a scale."
            )

        y_scale = self.scale

        # Mirrors AffineEncoding._to_2_0_0: the blockwise case keeps the scale
        # multi-dimensional and emits block_size, while per-channel flattens it.
        if self.block_axis is not None:
            axis = self.block_axis
            block_size = self.block_size
        elif self.channel_axis is not None:
            axis = self.channel_axis
            block_size = None
            y_scale = y_scale.flatten()
        else:
            axis = None
            block_size = None
            y_scale = y_scale.squeeze()

        if axis == "auto":
            raise RuntimeError(
                f"{type(self).__name__} with axis='auto' cannot be "
                f"exported to 2.0.0 encoding format; got\n{self}"
            )

        ret = {
            "output_dtype": self.dtype,
            "y_scale": y_scale.tolist(),
        }
        # y_zero_point is omitted: it is always zero for scaled floats, and
        # _add_onnx_qdq_nodes creates a correctly typed zero tensor itself
        if axis is not None:
            ret["axis"] = axis
        if block_size is not None:
            ret["block_size"] = block_size

        return ret

    @classmethod
    def from_qnn_encoding_dict(
        cls,
        encoding_dict: list | dict[str, Any],
        input_shape: tuple[int, ...] | None = None,  # pylint: disable=unused-argument
        default_channel_axis: int | None = None,
        default_block_axis: int | None = None,  # pylint: disable=unused-argument
    ) -> FloatEncoding:
        version = cls._infer_encoding_version(encoding_dict)

        if version == "0.6.1":
            return cls._from_0_6_1(encoding_dict)
        if version == "1.0.0":
            return cls._from_1_0_0(encoding_dict)
        return cls._from_2_0_0(encoding_dict, default_channel_axis=default_channel_axis)

    @classmethod
    def _from_0_6_1(cls, encoding_dict) -> FloatEncoding:
        if encoding_dict == _float16.to_qnn_encoding_dict("0.6.1"):
            return _float16
        raise RuntimeError

    @classmethod
    def _from_1_0_0(cls, encoding_dict) -> FloatEncoding:
        encoding_dict = encoding_dict.copy()
        encoding_dict.pop("name", None)
        if encoding_dict == _float16.to_qnn_encoding_dict("1.0.0"):
            return _float16
        raise RuntimeError

    @classmethod
    def _from_2_0_0(
        cls, encoding_dict, default_channel_axis: int | None = None
    ) -> FloatEncoding:
        dtype = encoding_dict["output_dtype"]

        try:
            onnx_dtype = getattr(onnx.TensorProto, dtype.upper())
            fmt = _ONNX_DTYPE_TO_FLOAT_FORMAT[onnx_dtype]
        except (AttributeError, KeyError) as e:
            raise RuntimeError(
                f"Unrecognized float output_dtype {dtype!r} in 2.0.0 encoding"
            ) from e

        scale = np.array(encoding_dict["y_scale"], dtype=np.float64)

        if "block_size" in encoding_dict:
            channel_axis = (
                "auto" if default_channel_axis is None else default_channel_axis
            )
            block_axis = encoding_dict["axis"]
            block_size = encoding_dict["block_size"]
        else:
            channel_axis = encoding_dict.get("axis", None)
            block_axis = None
            block_size = None

        exponent_bits, mantissa_bits, finite, unsigned_zero = fmt
        return cls(
            exponent_bits=exponent_bits,
            mantissa_bits=mantissa_bits,
            finite=finite,
            unsigned_zero=unsigned_zero,
            scale=scale,
            channel_axis=channel_axis,
            block_axis=block_axis,
            block_size=block_size,
        )

    @classmethod
    def from_quantizer(cls, qtzr: QcQuantizeOp) -> FloatEncoding | None:
        # pylint: disable=protected-access
        if qtzr.data_type != QuantizationDataType.float:
            raise RuntimeError(
                f"Can't create FloatEncoding from QcQuantizeOp with data_type={qtzr.data_type}"
            )

        if not qtzr.enabled:
            return None

        precision = qtzr.precision()

        if precision not in _QDQ_FLOAT_TYPES:
            # Plain-cast formats carry no calibrated state
            if qtzr.bitwidth == 16:
                return _float16
            raise NotImplementedError(
                f"FloatEncoding.from_quantizer supports float16 and "
                f"{', '.join(str(dtype) for dtype in _QDQ_FLOAT_TYPES)}; "
                f"got {precision}."
            )

        encodings = qtzr.get_encodings()
        if not encodings:
            return None

        # Source granularity from quant_info -- the same fields _encoding_shape() uses to
        # shape the scale -- exactly as AffineEncoding.from_quantizer does.
        if qtzr.quant_info.usePerChannelMode:
            channel_axis = qtzr.quant_info.channelAxis
            block_size = qtzr.quant_info.blockSize or None
            block_axis = None if block_size is None else qtzr.quant_info.blockAxis
        else:
            channel_axis = None
            block_size = None
            block_axis = None

        scale = np.array([e.delta for e in encodings], dtype=np.float64).reshape(
            qtzr._encoding_shape()
        )

        return cls(
            exponent_bits=precision.exponent_bits,
            mantissa_bits=precision.mantissa_bits,
            finite=precision.finite,
            unsigned_zero=precision.unsigned_zero,
            scale=scale,
            channel_axis=channel_axis,
            block_axis=block_axis,
            block_size=block_size,
        )

    def load_to(self, qtzr: QcQuantizeOp) -> None:
        """
        Load encoding to QcQuantizeOp object
        """
        # pylint: disable=protected-access
        if self.scale is None:
            if self == _float16:
                qtzr.set_precision(float16)
                qtzr.enabled = True
                return

            raise NotImplementedError(
                f"FloatEncoding.load_to only supports float16 among the plain-cast "
                f"formats; got\n{self}"
            )

        precision = qtype.from_string(self.dtype)
        if self.bitwidth < 16 and precision not in _QDQ_FLOAT_TYPES:
            # Same check as QcQuantizeOp.set_precision, but raised before touching qtzr:
            # set_precision is a no-op on frozen quantizers, which would otherwise let
            # these scales load onto a mismatched grid.
            raise NotImplementedError(
                f"{self.dtype} encodings can't be loaded to a QcQuantizeOp; "
                f"supported scaled float formats are "
                f"{', '.join(str(dtype) for dtype in _QDQ_FLOAT_TYPES)}."
            )

        if (
            self.channel_axis is not None or self.block_axis is not None
        ) and qtzr.tensor_quantizer_params is None:
            raise RuntimeError(
                "QcQuantizeOp.tensor_quantizer_params is None; cannot set "
                "channel/block quantization."
            )

        qtzr.set_precision(precision)

        if isinstance(self.channel_axis, int):
            qtzr.tensor_quantizer_params.channel_axis = self.channel_axis

        if isinstance(self.block_axis, int):
            qtzr.tensor_quantizer_params.block_axis = self.block_axis

        if self.channel_axis is None:
            qtzr.enable_per_channel_quantization(False)
        else:
            qtzr.enable_per_channel_quantization(True)

            if self.block_axis is None:
                # block_size=0 indicates no block quantization
                qtzr._enable_blockwise_quantization(block_size=0)
            else:
                if not isinstance(self.block_size, int):
                    raise RuntimeError(
                        f"Cannot load encoding with block_size={self.block_size} to QcQuantizeOp."
                    )
                qtzr._enable_blockwise_quantization(block_size=self.block_size)

        qtzr.quant_info.tensorQuantizerRef.setEncodings(self.to_TfEncoding())
        qtzr.op_mode = libpymo.TensorQuantizerOpMode.quantizeDequantize


class _MXFP4Encoding(FloatEncoding):
    """
    OCP microscaling FP4 (MXFP4) encoding: float4e2m1 elements sharing one power-of-two
    (float8e8m0) scale per block.

    MXFP4 is a weight-only format, so the encoding is always blockwise. Structured after
    ``aimet_torch.quantization.float.encoding._MXFP4Encoding``.
    """

    def __init__(
        self,
        scale: np.ndarray,
        channel_axis: int | Literal["auto"],
        block_axis: int | Literal["auto"],
        block_size: int,
    ):
        exponent_bits, mantissa_bits, finite, unsigned_zero = _FLOAT4E2M1_FORMAT
        super().__init__(
            exponent_bits=exponent_bits,
            mantissa_bits=mantissa_bits,
            finite=finite,
            unsigned_zero=unsigned_zero,
            scale=scale,
            channel_axis=channel_axis,
            block_axis=block_axis,
            block_size=block_size,
        )

    def __post_init__(self):
        if self.scale is None:
            raise ValueError("MXFP4 encoding requires a scale.")

        super().__post_init__()

        if self.block_axis is None:
            raise ValueError(
                "MXFP4 encoding must be blockwise; block_axis and block_size are required."
            )

        if not _is_e8m0_representable(self.scale):
            raise ValueError(
                "MXFP4 scales must be powers of two representable in float8e8m0 "
                f"(2**-127 to 2**127); got\n{self.scale}"
            )

    @classmethod
    def from_float_encoding(cls, encoding: FloatEncoding) -> _MXFP4Encoding:
        """
        Create an MXFP4 encoding from a blockwise float4e2m1 :class:`FloatEncoding`
        whose scales are float8e8m0-representable.
        """
        if isinstance(encoding, cls):
            return encoding

        if not isinstance(encoding, FloatEncoding):
            raise TypeError(f"Expected FloatEncoding; got {type(encoding)}")

        fmt = encoding._format  # pylint: disable=protected-access
        if fmt != _FLOAT4E2M1_FORMAT:
            exponent_bits, mantissa_bits, finite, unsigned_zero = fmt
            raise ValueError(
                "MXFP4 encoding requires float4e2m1 elements; got a float format with "
                f"{exponent_bits} exponent bits, {mantissa_bits} mantissa bits, "
                f"finite={finite}, unsigned_zero={unsigned_zero}."
            )

        return cls(
            scale=encoding.scale,
            channel_axis=encoding.channel_axis,
            block_axis=encoding.block_axis,
            block_size=encoding.block_size,
        )

    @classmethod
    def from_qnn_encoding_dict(
        cls,
        encoding_dict: list | dict[str, Any],
        input_shape: tuple[int, ...] | None = None,
        default_channel_axis: int | None = None,
        default_block_axis: int | None = None,
    ) -> _MXFP4Encoding:
        # The 2.0.0 schema has no distinct MXFP4 dtype: MXFP4 is a blockwise float4e2m1
        # encoding whose scales happen to be powers of two.
        encoding = FloatEncoding.from_qnn_encoding_dict(
            encoding_dict,
            input_shape=input_shape,
            default_channel_axis=default_channel_axis,
            default_block_axis=default_block_axis,
        )
        return cls.from_float_encoding(encoding)

    @classmethod
    def from_quantizer(cls, qtzr: QcQuantizeOp) -> _MXFP4Encoding | None:
        raise NotImplementedError(
            "MXFP4 is not simulated by a QcQuantizeOp, so there is no quantizer to "
            "create an MXFP4 encoding from."
        )

    def quantize_dequantize(self, tensor: np.ndarray) -> np.ndarray:
        """
        Quantize-dequantize ``tensor`` to MXFP4 with this encoding's block scales, as in
        ``aimet_torch.quantization.float.encoding.FloatEncoding.quantize_dequantize``.

        Args:
            tensor: float16, bfloat16, float32, or float64 tensor whose shape matches
                this encoding's scales. The encoding must have integer channel/block axes

        Returns:
            Quantize-dequantized tensor in the dtype of ``tensor``
        """
        # pylint: disable=import-outside-toplevel, cyclic-import
        from aimet_onnx._mxfp4 import _quantize_dequantize_fp4

        return _quantize_dequantize_fp4(tensor, self)


def _is_e8m0_representable(scale: np.ndarray) -> bool:
    """
    True if every element of ``scale`` is a power of two within the float8e8m0 range,
    2**-127 to 2**127. Negative, zero, and non-finite values are rejected.
    """
    # frexp gives scale = mantissa * 2**exponent with mantissa in [0.5, 1), so a power of
    # two 2**k has mantissa 0.5 and exponent k + 1.
    mantissa, exponent = np.frexp(scale)
    return bool(
        np.all(mantissa == 0.5) and np.all((-126 <= exponent) & (exponent <= 128))
    )


class _NVFP4Encoding(FloatEncoding):
    """
    NVIDIA FP4 (NVFP4) encoding: float4e2m1 elements with one scale per block. Each block
    scale is a float8e4m3fn value times one float32 scale for the whole tensor,
    ``meta_scale``.

    ``scale`` holds the dequantized block scales, ``scale_q * meta_scale``, as in
    ``aimet_torch.quantization.float.encoding._NVFP4Encoding``. NVFP4 is a weight-only
    format, so the encoding is always blockwise.
    """

    # float32 scalar. Not a dataclass field: this subclass isn't a dataclass, and the scale
    # validation in __post_init__ needs it before FloatEncoding.__init__ runs.
    meta_scale: np.ndarray

    def __init__(
        self,
        scale: np.ndarray,
        meta_scale: np.ndarray | float,
        channel_axis: int | Literal["auto"],
        block_axis: int | Literal["auto"],
        block_size: int,
    ):
        meta_scale = np.asarray(meta_scale, dtype=np.float32)
        if meta_scale.size != 1:
            raise ValueError(
                f"NVFP4 meta_scale must be a scalar; got shape {meta_scale.shape}."
            )
        # Set before FloatEncoding.__init__, which validates the scales in __post_init__
        object.__setattr__(self, "meta_scale", meta_scale.reshape(()))

        exponent_bits, mantissa_bits, finite, unsigned_zero = _FLOAT4E2M1_FORMAT
        super().__init__(
            exponent_bits=exponent_bits,
            mantissa_bits=mantissa_bits,
            finite=finite,
            unsigned_zero=unsigned_zero,
            scale=scale,
            channel_axis=channel_axis,
            block_axis=block_axis,
            block_size=block_size,
        )

    def __post_init__(self):
        if self.scale is None:
            raise ValueError("NVFP4 encoding requires a scale.")

        super().__post_init__()

        if self.block_axis is None:
            raise ValueError(
                "NVFP4 encoding must be blockwise; block_axis and block_size are required."
            )

        if not (np.isfinite(self.meta_scale) and self.meta_scale > 0):
            raise ValueError(
                f"NVFP4 meta_scale must be positive and finite; got {self.meta_scale}."
            )

        # scale is computed as float32(scale_q * meta_scale), so scale / meta_scale is
        # within float32 rounding of a float8e4m3fn value
        ratio = self.scale / np.float64(self.meta_scale)
        if not (
            np.all(ratio > 0)
            and np.allclose(_round_to_float8e4m3fn(ratio), ratio, rtol=2**-20, atol=0)
        ):
            raise ValueError(
                "NVFP4 scales must be positive float8e4m3fn values times meta_scale "
                f"{self.meta_scale}; got\n{self.scale}"
            )

    @property
    def scale_q(self) -> np.ndarray:
        """Block scales as float8e4m3fn values (in float32), ``scale / meta_scale``."""
        return _round_to_float8e4m3fn(self.scale / np.float64(self.meta_scale)).astype(
            np.float32
        )

    def __repr__(self) -> str:
        # Insert meta_scale before the closing parenthesis
        return f"{super().__repr__()[:-1]}  meta_scale={self.meta_scale[()]!s},\n)"

    def _allclose(
        self,
        other: FloatEncoding,
        rtol: float,
        atol: float,
        allow_auto_axis: bool = False,
    ) -> bool:
        return bool(
            isinstance(other, _NVFP4Encoding)
            and np.allclose(self.meta_scale, other.meta_scale, rtol=rtol, atol=atol)
            and super()._allclose(other, rtol, atol, allow_auto_axis=allow_auto_axis)
        )

    def to_qnn_encoding_dict(
        self, encoding_version: str | None = None
    ) -> dict[str, Any]:
        # Only 2.1.0 can nest a quantized scale in y_scale, as aimet-torch exports NVFP4
        if encoding_version != "2.1.0":
            raise RuntimeError(
                "NVFP4 encodings can only be exported to the 2.1.0 encoding format, which "
                f"can describe their float8e4m3fn block scales; got {encoding_version}."
            )

        encoding_dict = self._to_2_0_0()
        encoding_dict["y_scale"] = {
            "x": self.scale_q.tolist(),
            "x_scale": self.meta_scale.tolist(),
            "input_dtype": "float8e4m3fn",
        }
        return encoding_dict

    @classmethod
    def from_qnn_encoding_dict(
        cls,
        encoding_dict: list | dict[str, Any],
        input_shape: tuple[int, ...] | None = None,
        default_channel_axis: int | None = None,
        default_block_axis: int | None = None,
    ) -> _NVFP4Encoding:
        y_scale = encoding_dict.get("y_scale")
        if not isinstance(y_scale, dict):
            raise ValueError(
                "NVFP4 encoding requires a 2.1.0 y_scale holding a float8e4m3fn quantized "
                f"scale; got {y_scale!r}."
            )
        if y_scale.get("input_dtype") != "float8e4m3fn":
            raise ValueError(
                "NVFP4 block scales must be float8e4m3fn; got input_dtype "
                f"{y_scale.get('input_dtype')!r}."
            )
        if any(key in y_scale for key in ("axis", "block_size")) or np.any(
            np.array(y_scale.get("x_zero_point", 0))
        ):
            raise ValueError(
                "NVFP4 block scales must be dequantized by a single meta_scale, with "
                f"no axis, block_size, or zero point; got {y_scale}."
            )

        meta_scale = np.array(y_scale["x_scale"], dtype=np.float32)
        if meta_scale.size != 1:
            raise ValueError(
                f"NVFP4 meta_scale must be a scalar; got shape {meta_scale.shape}."
            )
        # Dequantize the block scales as onnx::DequantizeLinear does, in float32
        scale = np.array(y_scale["x"], dtype=np.float32) * meta_scale.reshape(())

        # The rest of the dict is a blockwise float4e2m1 encoding with these block scales
        encoding = FloatEncoding.from_qnn_encoding_dict(
            {**encoding_dict, "y_scale": scale.tolist()},
            input_shape=input_shape,
            default_channel_axis=default_channel_axis,
            default_block_axis=default_block_axis,
        )
        fmt = encoding._format  # pylint: disable=protected-access
        if fmt != _FLOAT4E2M1_FORMAT:
            raise ValueError(
                f"NVFP4 encoding requires float4e2m1 elements; got {encoding.dtype}."
            )

        return cls(
            scale=encoding.scale,
            meta_scale=meta_scale,
            channel_axis=encoding.channel_axis,
            block_axis=encoding.block_axis,
            block_size=encoding.block_size,
        )

    @classmethod
    def from_quantizer(cls, qtzr: QcQuantizeOp) -> _NVFP4Encoding | None:
        raise NotImplementedError(
            "NVFP4 is not simulated by a QcQuantizeOp, so there is no quantizer to "
            "create an NVFP4 encoding from."
        )

    def quantize_dequantize(self, tensor: np.ndarray) -> np.ndarray:
        """
        Quantize-dequantize ``tensor`` to NVFP4 with this encoding's block scales, as in
        ``aimet_torch.quantization.float.encoding.FloatEncoding.quantize_dequantize``.

        Args:
            tensor: float16, bfloat16, float32, or float64 tensor whose shape matches
                this encoding's scales. The encoding must have integer channel/block axes

        Returns:
            Quantize-dequantized tensor in the dtype of ``tensor``
        """
        # pylint: disable=import-outside-toplevel, cyclic-import
        from aimet_onnx._mxfp4 import _quantize_dequantize_fp4

        return _quantize_dequantize_fp4(tensor, self)


# Largest float8e4m3fn magnitude. Larger values have no encoding but NaN.
_FLOAT8E4M3FN_MAX = 448.0


def _round_to_float8e4m3fn(x: np.ndarray) -> np.ndarray:
    """
    Round ``x`` to the nearest float8e4m3fn value (ties to even), saturating at 448.
    Returns the dtype of ``x``, which represents every float8e4m3fn value exactly if it is
    float16, bfloat16, float32, or float64.
    """
    clipped = np.clip(x, -_FLOAT8E4M3FN_MAX, _FLOAT8E4M3FN_MAX)
    return clipped.astype(ml_dtypes.float8_e4m3fn).astype(clipped.dtype)


# ONNX floating point data types. These describe a format only; a scaled encoding pairs
# one of these formats with a calibrated scale.
_float16 = FloatEncoding(
    exponent_bits=5, mantissa_bits=10, finite=False, unsigned_zero=False
)
_bfloat16 = FloatEncoding(
    exponent_bits=8, mantissa_bits=7, finite=False, unsigned_zero=False
)
_float8e4m3fn = FloatEncoding(
    exponent_bits=4, mantissa_bits=3, finite=True, unsigned_zero=False
)
_float8e4m3fnuz = FloatEncoding(
    exponent_bits=4, mantissa_bits=3, finite=True, unsigned_zero=True
)
_float8e5m2 = FloatEncoding(
    exponent_bits=5, mantissa_bits=2, finite=False, unsigned_zero=False
)
_float8e5m2fnuz = FloatEncoding(
    exponent_bits=5, mantissa_bits=2, finite=True, unsigned_zero=True
)
# Element type of MXFP4. Unlike FP8 "fn" formats, e2m1 has no NaN encoding at all.
_float4e2m1 = FloatEncoding(
    exponent_bits=2, mantissa_bits=1, finite=True, unsigned_zero=False
)
_FLOAT4E2M1_FORMAT = _float4e2m1._format  # pylint: disable=protected-access

_FLOAT_FORMAT_TO_ONNX_DTYPE = {
    (5, 10, False, False): onnx.TensorProto.FLOAT16,
    (8, 7, False, False): onnx.TensorProto.BFLOAT16,
    (4, 3, True, False): onnx.TensorProto.FLOAT8E4M3FN,
    (4, 3, True, True): onnx.TensorProto.FLOAT8E4M3FNUZ,
    (5, 2, False, False): onnx.TensorProto.FLOAT8E5M2,
    (5, 2, True, True): onnx.TensorProto.FLOAT8E5M2FNUZ,
}
if hasattr(onnx.TensorProto, "FLOAT4E2M1"):  # onnx >= 1.18
    _FLOAT_FORMAT_TO_ONNX_DTYPE[_FLOAT4E2M1_FORMAT] = onnx.TensorProto.FLOAT4E2M1
_ONNX_DTYPE_TO_FLOAT_FORMAT = {v: k for k, v in _FLOAT_FORMAT_TO_ONNX_DTYPE.items()}

# Float precisions which are simulated by quantize-dequantize through a calibrated scale,
# and which therefore carry an exportable encoding. Higher-precision floats (fp16, bf16)
# are simulated by a plain cast and have no scale.
_QDQ_FLOAT_TYPES = (float8e4m3fn, float8e5m2)
