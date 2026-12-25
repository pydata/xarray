"""Base classes implementing arithmetic for xarray objects."""

from __future__ import annotations

import numbers
import operator
from typing import TYPE_CHECKING, Any, Generic, Literal, NoReturn, Self, overload

import numpy as np

from xarray.computation.ops import IncludeNumpySameMethods

# _typed_ops.py is a generated file
from xarray.core._typed_ops import (
    DataArrayGroupByOpsMixin,
    DataArrayOpsMixin,
    DatasetGroupByOpsMixin,
    DatasetOpsMixin,
    VariableOpsMixin,
)
from xarray.core.common import (
    AbstractArray,
    ImplementsArrayReduce,
    ImplementsDatasetReduce,
)
from xarray.core.options import OPTIONS, _get_keep_attrs
from xarray.namedarray._typing import DimType_co, DType_co, ShapeType_co
from xarray.namedarray.utils import is_duck_array

if TYPE_CHECKING:
    from xarray.core.dataarray import DataArray
    from xarray.core.dataset import Dataset
    from xarray.core.variable import Variable
    from xarray.namedarray._typing import Shape

# Operands besides xarray objects that `__array_ufunc__` handles, see
# SupportsArithmetic._HANDLED_TYPES. Not `ArrayLike`, since that includes xarray
# objects themselves (they implement `__array__`). Other duck arrays are allowed
# at runtime, but not typed.
type _UfuncOperand = complex | str | bytes | np.generic | np.ndarray[Any, Any]
type _UnsupportedUfuncMethod = Literal[
    "reduce", "reduceat", "accumulate", "outer", "at"
]


class SupportsArithmetic:
    """Base class for xarray types that support arithmetic.

    Used by Dataset, DataArray, Variable and GroupBy.
    """

    __slots__ = ()

    # TODO: implement special methods for arithmetic here rather than injecting
    # them in xarray/computation/ops.py. Ideally, do so by inheriting from
    # numpy.lib.mixins.NDArrayOperatorsMixin.

    # TODO: allow extending this with some sort of registration system
    _HANDLED_TYPES = (
        np.generic,
        numbers.Number,
        bytes,
        str,
    )

    # The subclasses add typed overloads of `__array_ufunc__`, so that NumPy's
    # `__array_ufunc__` protocols (e.g. `_CanUfuncCall1`, `_CanUfuncCall2L` and
    # `_CanUfuncCall2R` in numpy/_core/umath.pyi) infer the result type of e.g.
    # `np.exp(da)` or `np.add(da, ds)`. Type checkers only infer the result from
    # the first overload whose shape matches a protocol, therefore:
    # - There is a single binary overload, that covers the xarray object as left
    #   and right operand. It returns the type with the highest priority (Dataset >
    #   DataArray > Variable), and lists the operands this type wins against.
    #   Combinations with a higher priority type fail it, so that the type checker
    #   uses the `__array_ufunc__` of the other operand.
    # - The binary overload comes before the unary one.
    # - There is no catch-all overload for `method: str`.
    # The overloads are not compatible with this signature, as they only accept the
    # methods and numbers of inputs that are supported at runtime.
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        from xarray.computation.apply_ufunc import apply_ufunc

        # See the docstring example for numpy.lib.mixins.NDArrayOperatorsMixin.
        out = kwargs.get("out", ())
        for x in inputs + out:
            if not is_duck_array(x) and not isinstance(
                x, self._HANDLED_TYPES + (SupportsArithmetic,)
            ):
                return NotImplemented
            if (
                isinstance(x, SupportsArithmetic)
                and type(x).__array_ufunc__ is not SupportsArithmetic.__array_ufunc__
                and type(self).__array_ufunc__ is SupportsArithmetic.__array_ufunc__
            ):
                # defer to subclasses that override __array_ufunc__ (see #11829)
                return NotImplemented

        if ufunc.signature is not None:
            raise NotImplementedError(
                f"{ufunc} not supported: xarray objects do not directly implement "
                "generalized ufuncs. Instead, use xarray.apply_ufunc or "
                "explicitly convert to xarray objects to NumPy arrays "
                "(e.g., with `.values`)."
            )

        if method != "__call__":
            # TODO: support other methods, e.g., reduce and accumulate.
            raise NotImplementedError(
                f"{method} method for ufunc {ufunc} is not implemented on xarray objects, "
                "which currently only support the __call__ method. As an "
                "alternative, consider explicitly converting xarray objects "
                "to NumPy arrays (e.g., with `.values`)."
            )

        if any(isinstance(o, SupportsArithmetic) for o in out):
            # TODO: implement this with logic like _inplace_binary_op. This
            # will be necessary to use NDArrayOperatorsMixin.
            raise NotImplementedError(
                "xarray objects are not yet supported in the `out` argument "
                "for ufuncs. As an alternative, consider explicitly "
                "converting xarray objects to NumPy arrays (e.g., with "
                "`.values`)."
            )

        join = dataset_join = OPTIONS["arithmetic_join"]

        return apply_ufunc(
            ufunc,
            *inputs,
            input_core_dims=((),) * ufunc.nin,
            output_core_dims=((),) * ufunc.nout,
            join=join,
            dataset_join=dataset_join,
            dataset_fill_value=np.nan,
            kwargs=kwargs,
            dask="allowed",
            keep_attrs=_get_keep_attrs(default=True),
        )


class VariablePermissiveApi(
    VariableOpsMixin[ShapeType_co, DType_co, DimType_co],
    Generic[ShapeType_co, DType_co, DimType_co],  # noqa: UP046
):
    """Carries xarray's own ND array API over the one ``NamedArray`` provides.

    ``NamedArray`` implements the array API operators and the scalar and iteration
    protocols, which only take array API arrays and Python scalars, and which
    return and yield bare arrays. ``Variable`` stays permissive: its operators also
    take lists, bare duck arrays (dask or pandas backed) and index coordinates,
    through ``Variable._binary_op``, ``_inplace_binary_op`` and the named
    broadcasting of ``_broadcast_compat_data``, while its iteration yields
    ``Variable`` objects and its conversions use ``Variable.values``.
    """

    __slots__ = ()

    # Only members in this class's own namespace come before the operators that
    # NamedArray defines in Variable's MRO, so xarray's operators are bound here
    # instead of being inherited from VariableOpsMixin alone. They are not
    # redefined: _typed_ops.py is generated, and these implementations call back
    # into Variable._binary_op, _inplace_binary_op and _unary_op.
    __add__ = VariableOpsMixin.__add__
    __and__ = VariableOpsMixin.__and__
    __eq__ = VariableOpsMixin.__eq__
    __floordiv__ = VariableOpsMixin.__floordiv__
    __ge__ = VariableOpsMixin.__ge__
    __gt__ = VariableOpsMixin.__gt__
    __iadd__ = VariableOpsMixin.__iadd__
    __iand__ = VariableOpsMixin.__iand__
    __ifloordiv__ = VariableOpsMixin.__ifloordiv__
    __ilshift__ = VariableOpsMixin.__ilshift__
    __imod__ = VariableOpsMixin.__imod__
    __imul__ = VariableOpsMixin.__imul__
    __invert__ = VariableOpsMixin.__invert__
    __ior__ = VariableOpsMixin.__ior__
    __ipow__ = VariableOpsMixin.__ipow__
    __irshift__ = VariableOpsMixin.__irshift__
    __isub__ = VariableOpsMixin.__isub__
    __itruediv__ = VariableOpsMixin.__itruediv__
    __ixor__ = VariableOpsMixin.__ixor__
    __le__ = VariableOpsMixin.__le__
    __lshift__ = VariableOpsMixin.__lshift__
    __lt__ = VariableOpsMixin.__lt__
    __mod__ = VariableOpsMixin.__mod__
    __mul__ = VariableOpsMixin.__mul__
    __ne__ = VariableOpsMixin.__ne__
    __neg__ = VariableOpsMixin.__neg__
    __or__ = VariableOpsMixin.__or__
    __pos__ = VariableOpsMixin.__pos__
    __pow__ = VariableOpsMixin.__pow__
    __radd__ = VariableOpsMixin.__radd__
    __rand__ = VariableOpsMixin.__rand__
    __rfloordiv__ = VariableOpsMixin.__rfloordiv__
    __rmod__ = VariableOpsMixin.__rmod__
    __rmul__ = VariableOpsMixin.__rmul__
    __ror__ = VariableOpsMixin.__ror__
    __rpow__ = VariableOpsMixin.__rpow__
    __rshift__ = VariableOpsMixin.__rshift__
    __rsub__ = VariableOpsMixin.__rsub__
    __rtruediv__ = VariableOpsMixin.__rtruediv__
    __rxor__ = VariableOpsMixin.__rxor__
    __sub__ = VariableOpsMixin.__sub__
    __truediv__ = VariableOpsMixin.__truediv__
    __xor__ = VariableOpsMixin.__xor__

    # Same for the ND array protocol members: xarray's implementations read
    # `.values`, which resolves indexing and caching adapters (and handles pandas
    # extension arrays), and iteration yields Variable objects rather than the
    # plain NamedArray objects that NamedArray.__iter__ builds.
    __array__ = AbstractArray.__array__
    __bool__ = AbstractArray.__bool__
    __complex__ = AbstractArray.__complex__
    __float__ = AbstractArray.__float__
    __int__ = AbstractArray.__int__
    __iter__ = AbstractArray.__iter__

    def __abs__(self) -> Variable[ShapeType_co, Any, DimType_co]:
        # not just bound from VariableOpsMixin like the operators above: abs() is
        # typed against SupportsAbs[T], whose T cannot be solved from the type
        # parameters of a generic Variable, so this needs the concrete signature
        # that the generated file uses for the unary operators. The dtype is Any
        # because numpy's abs() does not preserve it (int8 -> int64, bool ->
        # int64), so the result dtype cannot be expressed statically.
        return self._unary_op(operator.abs)


class VariableArithmetic(
    ImplementsArrayReduce,
    IncludeNumpySameMethods,
    SupportsArithmetic,
    VariableOpsMixin[ShapeType_co, DType_co, DimType_co],
    Generic[ShapeType_co, DType_co, DimType_co],  # noqa: UP046
):
    __slots__ = ()
    # prioritize our operations over those of numpy.ndarray (priority=0)
    __array_priority__ = 50

    if TYPE_CHECKING:
        # override: only the methods and numbers of inputs that work at runtime
        # ufuncs can change the shape (broadcasting) and the dtype of the data
        @overload  # type: ignore[override]
        def __array_ufunc__(
            self,
            ufunc: np.ufunc,
            method: Literal["__call__"],
            lhs: Variable | _UfuncOperand,
            rhs: Variable | _UfuncOperand,
            /,
            **kwargs: Any,
        ) -> Variable[Shape, Any, DimType_co]: ...
        @overload
        def __array_ufunc__(
            self,
            ufunc: np.ufunc,
            method: Literal["__call__"],
            x: Self,
            /,
            **kwargs: Any,
        ) -> Variable[Shape, Any, DimType_co]: ...
        @overload
        def __array_ufunc__(
            self,
            ufunc: np.ufunc,
            method: _UnsupportedUfuncMethod,
            /,
            *inputs: Any,
            **kwargs: Any,
        ) -> NoReturn: ...
        def __array_ufunc__(
            self, ufunc: np.ufunc, method: str, /, *inputs: Any, **kwargs: Any
        ) -> Any: ...


class DatasetArithmetic(
    ImplementsDatasetReduce,
    SupportsArithmetic,
    DatasetOpsMixin,
):
    __slots__ = ()
    __array_priority__ = 50

    if TYPE_CHECKING:
        # override: only the methods and numbers of inputs that work at runtime
        @overload  # type: ignore[override]
        def __array_ufunc__(
            self,
            ufunc: np.ufunc,
            method: Literal["__call__"],
            lhs: Dataset | DataArray | Variable | _UfuncOperand,
            rhs: Dataset | DataArray | Variable | _UfuncOperand,
            /,
            **kwargs: Any,
        ) -> Self: ...
        @overload
        def __array_ufunc__(
            self,
            ufunc: np.ufunc,
            method: Literal["__call__"],
            x: Self,
            /,
            **kwargs: Any,
        ) -> Self: ...
        @overload
        def __array_ufunc__(
            self,
            ufunc: np.ufunc,
            method: _UnsupportedUfuncMethod,
            /,
            *inputs: Any,
            **kwargs: Any,
        ) -> NoReturn: ...
        def __array_ufunc__(
            self, ufunc: np.ufunc, method: str, /, *inputs: Any, **kwargs: Any
        ) -> Any: ...


class DataArrayArithmetic(
    ImplementsArrayReduce,
    IncludeNumpySameMethods,
    SupportsArithmetic,
    DataArrayOpsMixin,
):
    __slots__ = ()
    # priority must be higher than Variable to properly work with binary ufuncs
    __array_priority__ = 60

    if TYPE_CHECKING:
        # override: only the methods and numbers of inputs that work at runtime
        @overload  # type: ignore[override]
        def __array_ufunc__(
            self,
            ufunc: np.ufunc,
            method: Literal["__call__"],
            lhs: DataArray | Variable | _UfuncOperand,
            rhs: DataArray | Variable | _UfuncOperand,
            /,
            **kwargs: Any,
        ) -> Self: ...
        @overload
        def __array_ufunc__(
            self,
            ufunc: np.ufunc,
            method: Literal["__call__"],
            x: Self,
            /,
            **kwargs: Any,
        ) -> Self: ...
        @overload
        def __array_ufunc__(
            self,
            ufunc: np.ufunc,
            method: _UnsupportedUfuncMethod,
            /,
            *inputs: Any,
            **kwargs: Any,
        ) -> NoReturn: ...
        def __array_ufunc__(
            self, ufunc: np.ufunc, method: str, /, *inputs: Any, **kwargs: Any
        ) -> Any: ...


class DataArrayGroupbyArithmetic(
    SupportsArithmetic,
    DataArrayGroupByOpsMixin,
):
    __slots__ = ()


class DatasetGroupbyArithmetic(
    SupportsArithmetic,
    DatasetGroupByOpsMixin,
):
    __slots__ = ()
