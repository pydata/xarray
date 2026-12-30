"""Tests related to subclassing xarray objects.

Subclassing is not yet officially supported, but some github issues
ask for changes to make it easier (e.g. #3980) or to make it fundamentally
possible to enable subclasses to behave in intuitive ways (#11829).

Maybe some day it will be officially supported. This file can help
build towards that, as the setup and tests here can serve as
"internal guidelines" for what's possible with subclassing, and also
a place to accumulate subclassing-related behavior tests over time.
To keep these "guidelines" concise, the Foo classes below should be
limited to only the minimum logic needed to enable the tests here,
unless otherwise noted.
"""

import operator

import numpy as np
import pytest

import xarray as xr

# Binary math operators which xarray should guarantee work as expected, for operations
# involving at least one subclass of DataArray or Dataset.
# Comprehensive list, hard-coded here to guard against any missing or mishandled ops;
# when first writing these tests, most ops were fine but __rlshift__ and __rrshift__
# caused crashes since they were missing in generate_ops.py / arithmetic.py.
BINARY_OPERATORS = (
    # math
    operator.add,
    operator.sub,
    operator.mul,
    operator.pow,
    operator.truediv,
    operator.floordiv,
    operator.mod,
    operator.and_,
    operator.xor,
    operator.or_,
    operator.lshift,
    operator.rshift,
    # comparisons
    operator.lt,
    operator.le,
    operator.gt,
    operator.ge,
    operator.eq,
    operator.ne,
)

# Similar to BINARY_OPERATORS, but binary ufuncs instead.
# Just spot checking a few; this is not intenteded to be a comprehensive list.
BINARY_UFUNCS_TO_TEST = (
    np.add,
    np.subtract,
    np.multiply,
    np.divide,
    np.minimum,
    np.maximum,
)


class FooBase:
    """minimal base class for overriding binary ops."""

    # The "type: ignore[misc]" comments in this class silence mypy errors about super() calls.
    # There's no "good way" to tell mypy here that FooBase will be used only in
    # FooArray and FooDataset, where super() will resolve to xr.DataArray and xr.Dataset.

    __slots__ = ()

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        # convert any xr.DataArray / xr.Dataset outputs to appropriate Foo type
        # (While this is sufficient for the small example here, a more generic
        # implementation should consider the possibility of tuple results, too)
        result = super().__array_ufunc__(ufunc, method, *inputs, **kwargs)  # type: ignore[misc]
        if isinstance(result, xr.DataArray):
            result = FooArray(result)
        elif isinstance(result, xr.Dataset):
            result = FooDataset(result)
        return result

    def _binary_op(self, other, f, reflexive=False, *args_super, **kw_super):
        # Overriding _binary_op, even if just a no-op with super()'s result,
        # tells xarray internals to defer to the subclass's _binary_op,
        # so the results can keep the more specialized Foo types here.
        # This automatically accounts for all binary dunder methods like __add__,
        # __radd__, etc; there's no need to override each one individually.
        return super()._binary_op(other, f, reflexive, *args_super, **kw_super)  # type: ignore[misc]


# The "type: ignore[misc]" comments in FooArray and FooDataset class definitions
# silence mypy complaints about the __array_ufunc__ signature, similarly to arithmetic.py
class FooArray(FooBase, xr.DataArray):  # type: ignore[misc]
    """minimal DataArray subclass for overriding binary ops."""

    __slots__ = ()

    def _binary_op(self, other, f, reflexive=False, **kw_super):
        if isinstance(other, xr.Dataset) and not isinstance(other, FooBase):
            return FooDataset(other)._binary_op(
                self, f, reflexive=not reflexive, **kw_super
            )
            # ^E.g. self - other --> result = FooDataset(other).__rsub__(self).
        return super()._binary_op(other, f, reflexive=reflexive, **kw_super)


class FooDataset(FooBase, xr.Dataset):  # type: ignore[misc]
    """minimal Dataset subclass for overriding binary ops."""

    __slots__ = ()

    def __init__(self, *args, **kwargs):
        # As of xarray's 2026.4.0, `xr.Dataset(xr.Dataset)` is prohibited;
        # hence this check, i.e. if we get `xr.Dataset` as input, use its `data_vars`
        # as `dict` and handle `coords` and `attrs` properly as well
        if args and isinstance(args[0], xr.Dataset):
            ds = args[0]
            args = (dict(ds.data_vars),) + args[1:]
            if len(args) < 2:  # coords not passed positionally
                kwargs.setdefault("coords", dict(ds.coords))
            if len(args) < 3:  # attrs not passed positionally
                kwargs.setdefault("attrs", ds.attrs)
        super().__init__(*args, **kwargs)

    def _calculate_binary_op(self, *args, **kwargs):
        result = super()._calculate_binary_op(*args, **kwargs)
        if not isinstance(result, type(self)):
            result = type(self)(result)
        return result

    # __getitem__ technically does not need to be overridden just for the tests below,
    # but it is included here because overriding it provides very "natural" behavior, where
    # indexing a FooDataset returns a FooDataset or FooArray, not a plain xarray object.
    def __getitem__(self, key):
        result = super().__getitem__(key)
        if isinstance(result, xr.Dataset):
            return FooDataset(result)
        elif isinstance(result, xr.DataArray):
            return FooArray(result)
        return result


# All combinations of xarray or subclass and Dataset or DataArray,
# with at least one operand being a subclass.
_BINARY_OPS_SUBCLASS_CASES = [
    # (left, right, expected_result_type)
    ("farr", "farr", FooArray),
    ("farr", "fds", FooDataset),
    ("farr", "xarr", FooArray),
    ("farr", "xds", FooDataset),
    ("fds", "farr", FooDataset),
    ("fds", "fds", FooDataset),
    ("fds", "xarr", FooDataset),
    ("fds", "xds", FooDataset),
    ("xarr", "farr", FooArray),
    ("xarr", "fds", FooDataset),
    ("xds", "farr", FooDataset),
    ("xds", "fds", FooDataset),
]


def _get_operand(name):
    if name == "farr":
        return FooArray(3)
    elif name == "fds":
        return FooDataset({"v": 8})
    elif name == "xarr":
        return xr.DataArray(1)
    elif name == "xds":
        return xr.Dataset({"v": 7})
    else:
        raise ValueError(f"Unknown operand name: {name}")


@pytest.mark.parametrize("left,right,expected_type", _BINARY_OPS_SUBCLASS_CASES)
@pytest.mark.parametrize("op", BINARY_OPERATORS)
def test_binary_ops_can_preserve_subclass_types(op, left, right, expected_type):
    """Ensure subclasses can preserve subclass typing across binary ops.

    Regression test for issue #11829.
    """
    a = _get_operand(left)
    b = _get_operand(right)
    assert isinstance(op(a, b), expected_type)


@pytest.mark.parametrize("left,right,expected_type", _BINARY_OPS_SUBCLASS_CASES)
@pytest.mark.parametrize("ufunc", BINARY_UFUNCS_TO_TEST)
def test_binary_ufuncs_can_preserve_subclass_types(ufunc, left, right, expected_type):
    """Ensure subclasses can preserve subclass typing across binary ufuncs.

    Regression test for issue #11829.
    """
    a = _get_operand(left)
    b = _get_operand(right)
    assert isinstance(ufunc(a, b), expected_type)


class RaddFooArray(FooArray):
    """Subclass of FooArray which overrides __radd__."""

    __slots__ = ()

    def __radd__(self, other):
        return super().__radd__(other + 100)


class RaddFooDataset(FooDataset):
    """Subclass of FooDataset which overrides __radd__."""

    __slots__ = ()

    def __radd__(self, other):
        return super().__radd__(other + 200)


_BINARY_OPS_OVERRIDDEN_RADD_CASES = [
    # (left, right, expected_result_type, expected_value)
    # (expected value from inputs, plus an extra 100 if rarr; 200 if rds.
    # input values are: xarr:1, xds:7, rarr:30, rds:80)
    ("xarr", "rarr", RaddFooArray, 131),
    ("xds", "rds", RaddFooDataset, 287),
    ("xarr", "rds", RaddFooDataset, 281),
    # The xds, rarr case doesn't upcast to RaddFooDataset because
    # RaddFooArray didn't override FooArray's logic for upcasting to FooDataset.
    # (A more realistic extension would do so; FooArray could also be more subclass-friendly
    # by adding a class attribute like dataset_cls=FooDataset, so that the override could
    # just be for RaddFooArray to set dataset_cls=RaddFooDataset.
    # But, that isn't necessary just for xarray testing purposes.)
    ("xds", "rarr", FooDataset, 137),
]


def _get_raddfoo_operand(name):
    if name == "rarr":
        return RaddFooArray(30)
    elif name == "rds":
        return RaddFooDataset({"v": 80})
    else:
        raise ValueError(f"Unknown operand name: {name}")


@pytest.mark.parametrize(
    "left,right,expected_type,expected_value", _BINARY_OPS_OVERRIDDEN_RADD_CASES
)
def test_binary_ops_respect_overridden_reverse_dunder_methods(
    left, right, expected_type, expected_value
):
    """Ensure xarray's binary op logic respects overridden reverse dunder methods.

    E.g., xr.Dataset + array_subclass must actually call the subclass's __radd__.
    Just a spot check with the addition operator, assumes other operators behave similarly
    (there's no reason to expect otherwise, unless xarray treats them differently somewhere).

    The xds + rarr case in particular is a regression test for a suggestion raised
    during the PR discussion of issue #11829.
    """
    a = _get_operand(left)
    b = _get_raddfoo_operand(right)
    result = a + b
    assert type(result) is expected_type
    if isinstance(result, xr.DataArray):
        value = result.item()
    else:  # isinstance(result, xr.Dataset):
        value = result["v"].item()
    assert value == expected_value
