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

import numpy as np
import pytest

import xarray as xr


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

    # Need to override binary operations even if just no-ops with super()'s result;
    # relevant machinery just checks if they have been overridden at all.
    # E.g., shadowing __rsub__ ensures that xarr - farr goes to farr.__rsub__(xarr),
    # instead of xarr.__sub__(farr), so the result can actually be a FooArray.
    # For dunder methods the machinery comes directly from Python builtin behaviors;
    # for _binary_op it comes from xarray internals.
    # Technically forward binary ops (like __sub__) don't need to be overridden,
    # but it is included here for clearer symmetry with the reverse ops.

    def _binary_op(self, other, f, reflexive=False, *args_super, **kw_super):
        return super()._binary_op(other, f, reflexive, *args_super, **kw_super)  # type: ignore[misc]

    def __sub__(self, other):
        return super().__sub__(other)  # type: ignore[misc]

    def __rsub__(self, other):
        return super().__rsub__(other)  # type: ignore[misc]

    # A real subclass would probably repeat this for all binary ops,
    # such as __add__, __radd__, __mul__, __rmul__, ...,
    # but just doing sub / rsub is sufficient for testing purposes here.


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
def test_binary_ops_can_preserve_subclass_types(left, right, expected_type):
    """Ensure subclasses can preserve subclass typing across binary ops.

    Regression test for issue #11829.
    """
    a = _get_operand(left)
    b = _get_operand(right)
    assert isinstance(a - b, expected_type)


@pytest.mark.parametrize("left,right,expected_type", _BINARY_OPS_SUBCLASS_CASES)
def test_binary_ops_can_preserve_subclass_types_reverse(left, right, expected_type):
    """Ensure subclasses can preserve subclass typing across ufunc binary ops.

    Regression test for issue #11829.
    """
    a = _get_operand(left)
    b = _get_operand(right)
    assert isinstance(np.subtract(a, b), expected_type)
