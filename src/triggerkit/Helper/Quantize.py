"""Fixed-point formats (``SQ8.8`` / ``UQ4.0``) and their arithmetic, as the HLS registers do it (wrap or saturate, truncate or round).

Written with ``keras.ops``: the functions run under any Keras backend. The integer registers are 64-bit: JAX only has them with
``jax.config.update("jax_enable_x64", True)``, set before anything is computed. Without it JAX would silently compute in 32 bits (a wide accumulator
would wrap at the wrong place), so the functions that go through the integer registers refuse to run (see :func:`_require_64_bits`).
"""
import re

import keras
from keras import ops


_OVERFLOW_MODE_ALIASES = {
    "WRAP": "AP_WRAP",
    "AP_WRAP": "AP_WRAP",
    "SAT": "AP_SAT",
    "AP_SAT": "AP_SAT",
}

_QUANTIZATION_MODE_ALIASES = {
    "TRN": "AP_TRN",
    "AP_TRN": "AP_TRN",
    "RND": "AP_RND",
    "AP_RND": "AP_RND",
}


def _build_spec(int_bits, frac_bits, signed):
    int_bits = int(int_bits)
    frac_bits = int(frac_bits)
    signed = bool(signed)

    if signed:
        if int_bits < 1:
            raise ValueError("Signed integer bits (including sign) must be >= 1")
    elif int_bits < 0:
        raise ValueError("Unsigned integer bits must be >= 0")

    if frac_bits < 0:
        raise ValueError("Fractional bits must be >= 0")

    word_bits = int_bits + frac_bits
    if word_bits < 1:
        raise ValueError("Total word length must be >= 1")

    prefix = "SQ" if signed else "UQ"
    return {
        "signed": signed,
        "int_bits": int_bits,
        "frac_bits": frac_bits,
        "word_bits": word_bits,
        "canonical_qspec": f"{prefix}{int_bits}.{frac_bits}",
    }


def _resolve_spec(frac_bits=None, word_bits=None, qspec=None, signed=None):
    """Return a parsed quantization spec dict or None if quantization is disabled."""
    if qspec is not None:
        return parse_qspec(qspec)
    if frac_bits is None or word_bits is None:
        return None
    word_bits = int(word_bits)
    frac_bits = int(frac_bits)
    int_bits = word_bits - frac_bits
    return _build_spec(int_bits=int_bits, frac_bits=frac_bits, signed=True if signed is None else signed)


def parse_qspec(spec):
    """
    Parse strings like ``SQ8.8`` or ``UQ8.8`` into a normalized spec dict.

    Backward compatibility:
    - ``Q8.8`` is accepted as a signed alias for ``SQ8.8``.
    - ``(word_bits, frac_bits)`` is accepted as a signed legacy tuple.
    """
    if spec is None:
        return None
    if isinstance(spec, dict):
        required = {"signed", "int_bits", "frac_bits", "word_bits", "canonical_qspec"}
        if not required.issubset(spec):
            missing = ", ".join(sorted(required - set(spec)))
            raise ValueError(f"Quantization spec dict is missing keys: {missing}")
        return {
            "signed": bool(spec["signed"]),
            "int_bits": int(spec["int_bits"]),
            "frac_bits": int(spec["frac_bits"]),
            "word_bits": int(spec["word_bits"]),
            "canonical_qspec": str(spec["canonical_qspec"]),
        }
    if isinstance(spec, (tuple, list)):
        if len(spec) == 2:
            word_bits, frac_bits = spec
            return _resolve_spec(word_bits=word_bits, frac_bits=frac_bits, signed=True)
        if len(spec) == 3:
            word_bits, frac_bits, signed = spec
            return _resolve_spec(word_bits=word_bits, frac_bits=frac_bits, signed=signed)
        raise ValueError("Tuple/list quantization specs must be (word_bits, frac_bits) or (word_bits, frac_bits, signed).")
    if not isinstance(spec, str):
        raise ValueError(f"Unsupported quantization spec type: {type(spec)}")

    s = spec.strip()
    if not s:
        return None

    m = re.match(r"^(?:(S|U))?[Qq](\d+)\.(\d+)$", s, flags=re.IGNORECASE)
    if not m:
        raise ValueError(
            f"Quantization format '{spec}' must look like SQ<int>.<frac> or UQ<int>.<frac>, e.g. 'SQ8.8'."
        )

    prefix = m.group(1)
    signed = True if prefix is None else prefix.upper() == "S"
    int_bits = int(m.group(2))
    frac_bits = int(m.group(3))
    return _build_spec(int_bits=int_bits, frac_bits=frac_bits, signed=signed)


def parse_overflow_mode(mode):
    """
    Normalize an HLS overflow mode string.

    Supported modes:
    - ``AP_WRAP``: HLS default wrap-around behavior
    - ``AP_SAT``: saturating behavior
    """
    if mode is None:
        return "AP_WRAP"
    if not isinstance(mode, str):
        raise ValueError(f"Unsupported overflow mode type: {type(mode)}")

    canonical = _OVERFLOW_MODE_ALIASES.get(mode.strip().upper())
    if canonical is None:
        raise ValueError(
            f"Unsupported overflow mode '{mode}'. Expected AP_WRAP or AP_SAT."
        )
    return canonical


def parse_quantization_mode(mode):
    """
    Normalize an HLS quantization mode string.

    Supported modes:
    - ``AP_TRN``: HLS default truncation
    - ``AP_RND``: round to nearest with ties toward +inf
    """
    if mode is None:
        return "AP_TRN"
    if not isinstance(mode, str):
        raise ValueError(f"Unsupported quantization mode type: {type(mode)}")

    canonical = _QUANTIZATION_MODE_ALIASES.get(mode.strip().upper())
    if canonical is None:
        raise ValueError(
            f"Unsupported quantization mode '{mode}'. Expected AP_TRN or AP_RND."
        )
    return canonical


def _require_64_bits():
    """The integer registers are int64 (and float64 for a value that is not a float): refuse a backend that would give 32 bits without a word."""
    if keras.backend.backend() == "jax":
        import jax

        if not jax.config.jax_enable_x64:
            raise RuntimeError('triggerkit fixed-point arithmetic needs 64-bit integers: under the JAX backend, call '
                               'jax.config.update("jax_enable_x64", True) before any computation (JAX computes in 32 bits by default, and the registers would wrap at the wrong place)')


def _is_float(tensor):
    return keras.backend.standardize_dtype(tensor.dtype).startswith(("float", "bfloat"))


def _fixed_point_limits(word_bits, signed=True):
    if signed:
        min_i = -(2 ** (int(word_bits) - 1))
        max_i = (2 ** (int(word_bits) - 1)) - 1
        return min_i, max_i
    min_i = 0
    max_i = (2 ** int(word_bits)) - 1
    return min_i, max_i


def _fixed_point_normalize_int(w_int, word_bits, signed=True, overflow_mode="AP_WRAP"):
    overflow_mode = parse_overflow_mode(overflow_mode)
    _require_64_bits()
    values = ops.cast(w_int, "int64")

    if overflow_mode == "AP_SAT":
        min_i, max_i = _fixed_point_limits(word_bits, signed=signed)
        # the limits as int64 tensors: given as Python integers, PyTorch takes them for int32 and refuses a register wider than 32 bits
        return ops.clip(values, ops.convert_to_tensor(min_i, dtype="int64"), ops.convert_to_tensor(max_i, dtype="int64"))

    modulus = ops.convert_to_tensor(2 ** int(word_bits), dtype="int64")
    wrapped = ops.mod(values, modulus)                     # floor modulo: the result has the sign of the modulus (the former floormod)
    if not signed:
        return wrapped

    sign_threshold = ops.convert_to_tensor(2 ** (int(word_bits) - 1), dtype="int64")
    return ops.where(wrapped >= sign_threshold, wrapped - modulus, wrapped)


def _fixed_point_quantize_scaled(values, quantization_mode="AP_TRN"):
    quantization_mode = parse_quantization_mode(quantization_mode)
    values = ops.convert_to_tensor(values)

    if quantization_mode == "AP_TRN":
        return ops.floor(values)
    return ops.floor(values + ops.cast(0.5, values.dtype))


def fixed_point_clip_int(
    w_int,
    word_bits=None,
    qspec=None,
    dtype="int64",
    signed=True,
    overflow_mode="AP_WRAP",
):
    """
    Normalize an integer tensor to the range of a fixed-point register.

    ``overflow_mode`` follows HLS semantics:
    - ``AP_WRAP``: wrap around on overflow (default, like ``ap_fixed``/``ap_ufixed``)
    - ``AP_SAT``: saturate to min/max representable value
    """
    if qspec is not None:
        spec = parse_qspec(qspec)
        word_bits = spec["word_bits"]
        signed = spec["signed"]
    if word_bits is None:
        return ops.cast(w_int, dtype)

    w_int = _fixed_point_normalize_int(
        w_int,
        word_bits=word_bits,
        signed=signed,
        overflow_mode=overflow_mode,
    )
    return ops.cast(w_int, dtype)


def fixed_point_to_int(
    w,
    frac_bits=None,
    word_bits=None,
    qspec=None,
    dtype="int64",
    signed=True,
    overflow_mode="AP_WRAP",
    quantization_mode="AP_TRN",
):
    """
    Quantize tensor ``w`` and return its fixed-point integer representation.

    ``quantization_mode`` follows HLS semantics:
    - ``AP_TRN``: truncation (default, like ``ap_fixed``/``ap_ufixed``)
    - ``AP_RND``: round to nearest with ties toward +inf
    """
    spec = _resolve_spec(frac_bits=frac_bits, word_bits=word_bits, qspec=qspec, signed=signed)
    if spec is None:
        return ops.cast(w, dtype)

    _require_64_bits()
    tensor = ops.convert_to_tensor(w)
    quant_dtype = keras.backend.standardize_dtype(tensor.dtype) if _is_float(tensor) else "float64"
    tensor = ops.cast(tensor, quant_dtype)
    scale = ops.cast(2 ** int(spec["frac_bits"]), quant_dtype)

    w_int = _fixed_point_quantize_scaled(
        tensor * scale,
        quantization_mode=quantization_mode,
    )
    w_int = _fixed_point_normalize_int(
        w_int,
        word_bits=spec["word_bits"],
        signed=spec["signed"],
        overflow_mode=overflow_mode,
    )
    return ops.cast(w_int, dtype)


def fixed_point_from_int(
    w_int,
    frac_bits=None,
    word_bits=None,
    qspec=None,
    dtype="float32",
    signed=True,
    overflow_mode="AP_WRAP",
):
    """
    Convert fixed-point integers back to floating point values.
    """
    spec = _resolve_spec(frac_bits=frac_bits, word_bits=word_bits, qspec=qspec, signed=signed)
    if spec is None:
        return ops.cast(w_int, dtype)

    w_int = fixed_point_clip_int(
        w_int,
        word_bits=spec["word_bits"],
        signed=spec["signed"],
        dtype="int64",
        overflow_mode=overflow_mode,
    )
    scale = ops.cast(2 ** int(spec["frac_bits"]), dtype)
    return ops.cast(w_int, dtype) / scale


def fixed_point_rescale_int(
    w_int,
    *,
    src_qspec=None,
    dst_qspec=None,
    src_frac_bits=None,
    src_word_bits=None,
    dst_frac_bits=None,
    dst_word_bits=None,
    src_signed=True,
    dst_signed=True,
    dtype="int64",
    shift=0,
    overflow_mode="AP_WRAP",
):
    """
    Rescale a fixed-point integer register by keeping the most significant bits
    of the full source register.

    ``shift`` reduces the amount of right-shift applied before cropping. If it
    makes the selected value wider than the destination register, the result is
    normalized according to ``overflow_mode``.
    """
    overflow_mode = parse_overflow_mode(overflow_mode)
    src_spec = _resolve_spec(
        frac_bits=src_frac_bits,
        word_bits=src_word_bits,
        qspec=src_qspec,
        signed=src_signed,
    )
    dst_spec = _resolve_spec(
        frac_bits=dst_frac_bits,
        word_bits=dst_word_bits,
        qspec=dst_qspec,
        signed=dst_signed,
    )

    if dst_spec is None:
        return ops.cast(w_int, dtype)
    if src_spec is None:
        raise ValueError("fixed_point_rescale_int requires a source quantization spec.")
    shift = int(shift)
    if shift < 0:
        raise ValueError(f"fixed_point_rescale_int shift must be >= 0, got {shift}.")

    values = fixed_point_clip_int(
        w_int,
        qspec=src_spec,
        dtype="int64",
        overflow_mode=overflow_mode,
    )

    register_shift = int(src_spec["word_bits"]) - int(dst_spec["word_bits"]) - shift
    if register_shift >= 0:
        divisor = ops.convert_to_tensor(2 ** register_shift, dtype="int64")
        candidate = ops.floor_divide(values, divisor)
    else:
        candidate = values * ops.convert_to_tensor(2 ** (-register_shift), dtype="int64")

    dst_int = fixed_point_clip_int(
        candidate,
        qspec=dst_spec,
        dtype="int64",
        overflow_mode=overflow_mode,
    )
    return ops.cast(dst_int, dtype)


def fixed_point_quantize(
    w,
    frac_bits=None,
    word_bits=None,
    qspec=None,
    signed=True,
    overflow_mode="AP_WRAP",
    quantization_mode="AP_TRN",
):
    """
    Quantize tensor ``w`` to fixed-point. If ``qspec`` is None, returns ``w``.
    ``qspec``: string like ``SQ8.8``/``UQ8.8`` or a legacy tuple.
    ``frac_bits``/``word_bits`` are kept for backward compatibility.
    """
    spec = _resolve_spec(frac_bits=frac_bits, word_bits=word_bits, qspec=qspec, signed=signed)
    if spec is None:
        return w

    tensor = ops.convert_to_tensor(w)
    scale = ops.cast(2 ** int(spec["frac_bits"]), tensor.dtype)
    w_int = fixed_point_to_int(
        tensor,
        word_bits=spec["word_bits"],
        frac_bits=spec["frac_bits"],
        signed=spec["signed"],
        overflow_mode=overflow_mode,
        quantization_mode=quantization_mode,
    )
    return ops.cast(w_int, tensor.dtype) / scale


def ste_fixed_point(
    w,
    frac_bits=None,
    word_bits=None,
    qspec=None,
    signed=True,
    overflow_mode="AP_WRAP",
    quantization_mode="AP_TRN",
):
    """Straight-through estimator version of ``fixed_point_quantize``."""
    q = fixed_point_quantize(
        w,
        frac_bits=frac_bits,
        word_bits=word_bits,
        qspec=qspec,
        signed=signed,
        overflow_mode=overflow_mode,
        quantization_mode=quantization_mode,
    )
    return w + ops.stop_gradient(q - w)


class FixedPointConstraint(keras.constraints.Constraint):
    def __init__(
        self,
        qspec=None,
        frac_bits=None,
        word_bits=None,
        signed=True,
        overflow_mode="AP_WRAP",
        quantization_mode="AP_TRN",
    ):
        self.qspec = qspec
        self.frac_bits = frac_bits
        self.word_bits = word_bits
        self.signed = signed
        self.overflow_mode = parse_overflow_mode(overflow_mode)
        self.quantization_mode = parse_quantization_mode(quantization_mode)

    def __call__(self, w):
        return fixed_point_quantize(
            w,
            frac_bits=self.frac_bits,
            word_bits=self.word_bits,
            qspec=self.qspec,
            signed=self.signed,
            overflow_mode=self.overflow_mode,
            quantization_mode=self.quantization_mode,
        )

    def get_config(self):
        return {
            "qspec": self.qspec,
            "frac_bits": self.frac_bits,
            "word_bits": self.word_bits,
            "signed": self.signed,
            "overflow_mode": self.overflow_mode,
            "quantization_mode": self.quantization_mode,
        }
