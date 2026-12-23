from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import xarray as xr
from xarray.coding import variables
from xarray.conventions import decode_cf_variable, encode_cf_variable
from xarray.tests import (
    assert_allclose,
    assert_equal,
    assert_identical,
    dask_array_type,
    requires_dask,
)


def test_CFMaskCoder_decode() -> None:
    original = xr.Variable(("x",), [0, -1, 1], {"_FillValue": -1})
    expected = xr.Variable(("x",), [0, np.nan, 1])
    coder = variables.CFMaskCoder()
    encoded = coder.decode(original)
    assert_identical(expected, encoded)


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
@pytest.mark.parametrize("attribute", ["_FillValue", "missing_value"])
def test_decode_cf_floating_fill_value(
    dtype: str, attribute: str, use_dask: bool
) -> None:
    # https://github.com/pydata/xarray/issues/9381
    fill_value = -99.9
    stored_fill = np.array(fill_value, dtype=dtype)[()]
    below = np.nextafter(stored_fill, np.array(-np.inf, dtype=dtype))
    above = np.nextafter(stored_fill, np.array(np.inf, dtype=dtype))
    data = np.array([below, stored_fill, above, 0], dtype=dtype)
    attrs = {attribute: fill_value}
    original = xr.Dataset({"a": ("x", data, attrs)})
    if use_dask:
        original = original.chunk(x=2)

    actual = xr.decode_cf(original)

    expected_data = data.copy()
    expected_data[1] = np.nan
    assert_identical(actual, xr.Dataset({"a": ("x", expected_data)}))
    assert actual.a.encoding[attribute] == fill_value
    if use_dask:
        assert isinstance(actual.a.data, dask_array_type)


@pytest.mark.parametrize(
    "packed_dtype, decoded_dtype",
    [
        ("int8", "float32"),
        ("uint8", "float32"),
        ("int16", "float32"),
        ("uint16", "float32"),
        ("int32", "float64"),
        ("uint32", "float64"),
    ],
)
@pytest.mark.parametrize("attribute", ["_FillValue", "missing_value"])
def test_decode_cf_packed_fill_value(
    packed_dtype: str, decoded_dtype: str, attribute: str, use_dask: bool
) -> None:
    data = np.array([0, 1, 2, 3], dtype=packed_dtype)
    fill_value = data[1]
    scalar = np.dtype(decoded_dtype).type
    attrs = {
        attribute: fill_value,
        "scale_factor": scalar(0.5),
        "add_offset": scalar(1),
    }
    original = xr.Dataset({"a": ("x", data, attrs)})
    if use_dask:
        original = original.chunk(x=2)

    actual = xr.decode_cf(original)

    expected = xr.Dataset(
        {"a": ("x", np.array([1, np.nan, 2, 2.5], dtype=decoded_dtype))}
    )
    assert_identical(actual, expected)
    assert actual.a.encoding[attribute] == fill_value
    assert actual.a.encoding[attribute].dtype == data.dtype
    if use_dask:
        assert isinstance(actual.a.data, dask_array_type)


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_decode_cf_out_of_range_floating_fill_value(dtype: str) -> None:
    original = xr.Dataset(
        {"a": ("x", np.array([-np.inf, 0, np.inf], dtype=dtype), {"_FillValue": 1e100})}
    )
    actual = xr.decode_cf(original)
    expected = xr.Dataset({"a": ("x", np.array([-np.inf, 0, np.inf], dtype=dtype))})
    assert_identical(actual, expected)


def test_decode_cf_multiple_floating_fill_values() -> None:
    original = xr.Dataset(
        {
            "a": (
                "x",
                np.array([-99.9, -88.8, np.nan, 1], dtype="float32"),
                {"missing_value": np.array([-99.9, -88.8, np.nan])},
            )
        }
    )
    with pytest.warns(variables.SerializationWarning, match="multiple fill values"):
        actual = xr.decode_cf(original)
    expected = xr.Dataset(
        {"a": ("x", np.array([np.nan, np.nan, np.nan, 1], dtype="float32"))}
    )
    assert_identical(actual, expected)
    np.testing.assert_equal(
        actual.a.encoding["missing_value"], original.a.attrs["missing_value"]
    )


@pytest.mark.parametrize("fill_value", [1.5, 257.0])
def test_decode_cf_unrepresentable_integer_fill_value(fill_value: float) -> None:
    original = xr.Dataset(
        {"a": ("x", np.array([0, 1, 2], dtype="uint8"), {"_FillValue": fill_value})}
    )
    actual = xr.decode_cf(original)
    expected = xr.Dataset({"a": ("x", np.array([0, 1, 2], dtype="float32"))})
    assert_identical(actual, expected)


encoding_with_dtype = {
    "dtype": np.dtype("float64"),
    "_FillValue": np.float32(1e20),
    "missing_value": np.float64(1e20),
}
encoding_without_dtype = {
    "_FillValue": np.float32(1e20),
    "missing_value": np.float64(1e20),
}
CFMASKCODER_ENCODE_DTYPE_CONFLICT_TESTS = {
    "numeric-with-dtype": ([0.0, -1.0, 1.0], encoding_with_dtype),
    "numeric-without-dtype": ([0.0, -1.0, 1.0], encoding_without_dtype),
    "times-with-dtype": (pd.date_range("2000", periods=3), encoding_with_dtype),
}


@pytest.mark.parametrize(
    ("data", "encoding"),
    CFMASKCODER_ENCODE_DTYPE_CONFLICT_TESTS.values(),
    ids=list(CFMASKCODER_ENCODE_DTYPE_CONFLICT_TESTS.keys()),
)
def test_CFMaskCoder_encode_missing_fill_values_conflict(data, encoding) -> None:
    original = xr.Variable(("x",), data, encoding=encoding)
    encoded = encode_cf_variable(original)

    assert encoded.dtype == encoded.attrs["missing_value"].dtype
    assert encoded.dtype == encoded.attrs["_FillValue"].dtype

    roundtripped = decode_cf_variable("foo", encoded)
    assert_identical(roundtripped, original)


def test_CFMaskCoder_missing_value() -> None:
    expected = xr.DataArray(
        np.array([[26915, 27755, -9999, 27705], [25595, -9999, 28315, -9999]]),
        dims=["npts", "ntimes"],
        name="tmpk",
    )
    expected.attrs["missing_value"] = -9999

    decoded = xr.decode_cf(expected.to_dataset())
    encoded, _ = xr.conventions.cf_encoder(decoded.variables, decoded.attrs)

    assert_equal(encoded["tmpk"], expected.variable)

    decoded.tmpk.encoding["_FillValue"] = -9940
    with pytest.raises(ValueError):
        encoded, _ = xr.conventions.cf_encoder(decoded.variables, decoded.attrs)


@requires_dask
def test_CFMaskCoder_decode_dask() -> None:
    original = xr.Variable(("x",), [0, -1, 1], {"_FillValue": -1}).chunk()
    expected = xr.Variable(("x",), [0, np.nan, 1])
    coder = variables.CFMaskCoder()
    encoded = coder.decode(original)
    assert isinstance(encoded.data, dask_array_type)
    assert_identical(expected, encoded)


# TODO(shoyer): port other fill-value tests


# TODO(shoyer): parameterize when we have more coders
def test_coder_roundtrip() -> None:
    original = xr.Variable(("x",), [0.0, np.nan, 1.0])
    coder = variables.CFMaskCoder()
    roundtripped = coder.decode(coder.encode(original))
    assert_identical(original, roundtripped)


@pytest.mark.parametrize("dtype", ["u1", "u2", "i1", "i2", "f2", "f4"])
@pytest.mark.parametrize("dtype2", ["f4", "f8"])
def test_scaling_converts_to_float(dtype: str, dtype2: str) -> None:
    dt = np.dtype(dtype2)
    original = xr.Variable(
        ("x",), np.arange(10, dtype=dtype), encoding=dict(scale_factor=dt.type(10))
    )
    coder = variables.CFScaleOffsetCoder()
    encoded = coder.encode(original)
    assert encoded.dtype == dt
    roundtripped = coder.decode(encoded)
    assert_identical(original, roundtripped)
    assert roundtripped.dtype == dt


@pytest.mark.parametrize("scale_factor", (10, [10]))
@pytest.mark.parametrize("add_offset", (0.1, [0.1]))
def test_scaling_offset_as_list(scale_factor, add_offset) -> None:
    # test for #4631
    encoding = dict(scale_factor=scale_factor, add_offset=add_offset)
    original = xr.Variable(("x",), np.arange(10.0), encoding=encoding)
    coder = variables.CFScaleOffsetCoder()
    encoded = coder.encode(original)
    roundtripped = coder.decode(encoded)
    assert_allclose(original, roundtripped)


@pytest.mark.parametrize("bits", [1, 2, 4, 8])
def test_decode_unsigned_from_signed(bits) -> None:
    unsigned_dtype = np.dtype(f"u{bits}")
    signed_dtype = np.dtype(f"i{bits}")
    original_values = np.array([np.iinfo(unsigned_dtype).max], dtype=unsigned_dtype)
    encoded = xr.Variable(
        ("x",), original_values.astype(signed_dtype), attrs={"_Unsigned": "true"}
    )
    coder = variables.CFMaskCoder()
    decoded = coder.decode(encoded)
    assert decoded.dtype == unsigned_dtype
    assert decoded.values == original_values


@pytest.mark.parametrize("bits", [1, 2, 4, 8])
def test_decode_signed_from_unsigned(bits) -> None:
    unsigned_dtype = np.dtype(f"u{bits}")
    signed_dtype = np.dtype(f"i{bits}")
    original_values = np.array([-1], dtype=signed_dtype)
    encoded = xr.Variable(
        ("x",), original_values.astype(unsigned_dtype), attrs={"_Unsigned": "false"}
    )
    coder = variables.CFMaskCoder()
    decoded = coder.decode(encoded)
    assert decoded.dtype == signed_dtype
    assert decoded.values == original_values


@pytest.mark.filterwarnings("ignore:saving variable None with floating point data")
@pytest.mark.parametrize("has_fill_value", [False, True])
@pytest.mark.parametrize(
    "attrs",
    [
        {},
        {"scale_factor": 0.5, "add_offset": 10.0},
        {"scale_factor": np.float32(0.5)},
        {"scale_factor": 0.5, "units": "seconds since 2000-01-01"},
    ],
)
@pytest.mark.parametrize(
    "unsigned, dtype, value",
    [
        ("true", "int8", 200),
        ("false", "uint8", 200),
        ("true", "int16", 40_000),
        ("true", "int32", 3_000_000_000),
        ("false", "uint32", 3_000_000_000),
        ("true", "int64", 3 * 2**62),
        ("true", "uint64", 3 * 2**62),
        ("false", "int64", 2**62),
        ("false", "uint64", 3 * 2**62),
    ],
)
def test_unsigned_roundtrip(
    unsigned: str,
    dtype: str,
    value: int,
    attrs: dict,
    has_fill_value: bool,
    use_dask: bool,
) -> None:
    bits = 8 * np.dtype(dtype).itemsize
    largest = 2 ** (bits if unsigned == "true" else bits - 1) - 1
    data = np.array([0, 100, value, largest], dtype="uint64").astype(dtype)
    attrs = {"_Unsigned": unsigned, **attrs}
    if has_fill_value:
        fill_value = np.array(2 ** (bits - 1), dtype="uint64").astype(dtype)[()]
        data = np.append(data, fill_value)
        attrs["_FillValue"] = fill_value
    original = xr.Variable(("x",), data, attrs)
    if use_dask:
        original = original.chunk(x=2)

    decoded = decode_cf_variable("a", original, decode_times=False)
    actual = encode_cf_variable(decoded)

    assert_identical(actual, original)
    assert actual.dtype == original.dtype


def test_unsigned_negative_fill_value() -> None:
    # casting -1.0 to uint64 gives 0 on some platforms, for example on arm64
    data = np.array([-1, 0, 100], dtype="int64")
    attrs = {"_Unsigned": "true", "_FillValue": np.int64(-1)}
    original = xr.Variable(("x",), data, attrs)

    assert_identical(encode_cf_variable(decode_cf_variable("a", original)), original)


@pytest.mark.parametrize("attrs", [{}, {"_FillValue": np.int8(-1)}])
@pytest.mark.parametrize("in_encoding", [False, True])
def test_unsigned_added_to_attrs_by_hand(attrs: dict, in_encoding: bool) -> None:
    data = np.array([0, 100, -56, -1], dtype="int8")
    original = xr.Variable(("x",), data, {"_Unsigned": "true", **attrs})

    decoded = decode_cf_variable("a", original)
    decoded.attrs["_Unsigned"] = "true"
    if not in_encoding:
        del decoded.encoding["_Unsigned"]

    assert_identical(encode_cf_variable(decoded), original)


@pytest.mark.parametrize("attrs", [{}, {"_FillValue": np.float32(-999)}])
def test_unsigned_attribute_does_not_round_float_data(attrs: dict) -> None:
    data = np.array([273.15, 0.25, -999], dtype="float32")
    original = xr.Variable(("x",), data, {"_Unsigned": "true", **attrs})

    with pytest.warns(xr.SerializationWarning, match="not of integer type"):
        decoded = decode_cf_variable("a", original)
    actual = encode_cf_variable(decoded)

    np.testing.assert_array_equal(actual.values, data)
    assert actual.dtype == data.dtype


@pytest.mark.parametrize("attrs", [{}, {"units": "seconds since 2000-01-01"}])
def test_unsigned_integer_data_with_fill_value(attrs: dict, use_dask: bool) -> None:
    # the common type of uint64 and int64 is float64, which would lose the last digits
    data = np.array([2**53 + 1, 2**63 - 1, 2**63, 2**64 - 2], dtype="uint64")
    encoding = {"dtype": "int64", "_Unsigned": "true", "_FillValue": np.int64(-1)}
    var = xr.Variable(("x",), data, attrs, encoding)
    if use_dask:
        var = var.chunk(x=2)

    actual = encode_cf_variable(var)

    assert actual.dtype == np.dtype("int64")
    np.testing.assert_array_equal(actual.values, data.astype("int64"))


def test_unsigned_integer_times_with_nat() -> None:
    data = np.array([2**53 + 1, np.iinfo("int64").min], dtype="int64")
    attrs = {"units": "seconds since 2000-01-01"}
    encoding = {"dtype": "uint64", "_Unsigned": "true", "_FillValue": 2**64 - 1}

    actual = encode_cf_variable(xr.Variable(("x",), data, attrs, encoding))

    assert actual.dtype == np.dtype("uint64")
    assert actual.values.tolist() == [2**53 + 1, 2**64 - 1]


@pytest.mark.parametrize("dtype", ["int16", "int32", "int64"])
def test_unsigned_half_precision_data(dtype: str) -> None:
    # the limits of these integer types don't fit in float16
    data = np.array([1, np.nan, 100], dtype="float16")
    encoding = {"dtype": dtype, "_Unsigned": "true", "_FillValue": -1}

    with np.errstate(over="raise"):
        actual = encode_cf_variable(xr.Variable(("x",), data, {}, encoding))

    assert actual.dtype == np.dtype(dtype)
    assert actual.values.tolist() == [1, -1, 100]
