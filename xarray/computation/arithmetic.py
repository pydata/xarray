"""Base classes implementing arithmetic for xarray objects."""

from __future__ import annotations

import numbers
import operator
from collections.abc import Callable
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
from xarray.core.common import ImplementsArrayReduce, ImplementsDatasetReduce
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


def _wrap_unary_op(op: Callable[[Any], Any]) -> Callable[[Any], Any]:
    def wrapper(x: Any) -> Any:
        result = op(x)
        if result is NotImplemented:
            raise TypeError(
                f"unsupported operand type for {op.__name__}: {type(x).__name__}"
            )
        return result

    return wrapper


# Mapping from NumPy ufuncs to their corresponding Python operators, matching
# numpy.lib.mixins.NDArrayOperatorsMixin (excluding generalized ufuncs such as
# np.matmul, which are rejected via ufunc.signature). Used in
# SupportsArithmetic.__array_ufunc__ so expressions like `np.array(1.0) * da`
# dispatch through Python's operator protocol and preserve precedence for duck
# arrays (e.g., JAX) that do not implement __array_ufunc__.
_UFUNC_TO_OPERATOR: dict[np.ufunc, Callable[..., Any]] = {
    # comparisons
    np.less: operator.lt,
    np.less_equal: operator.le,
    np.equal: operator.eq,
    np.not_equal: operator.ne,
    np.greater: operator.gt,
    np.greater_equal: operator.ge,
    # binary numeric and bitwise operators
    np.add: operator.add,
    np.subtract: operator.sub,
    np.multiply: operator.mul,
    np.true_divide: operator.truediv,
    np.floor_divide: operator.floordiv,
    np.remainder: operator.mod,
    np.divmod: divmod,
    np.power: operator.pow,
    np.left_shift: operator.lshift,
    np.right_shift: operator.rshift,
    np.bitwise_and: operator.and_,
    np.bitwise_xor: operator.xor,
    np.bitwise_or: operator.or_,
    # unary operators
    np.negative: _wrap_unary_op(operator.neg),
    np.positive: _wrap_unary_op(operator.pos),
    np.absolute: _wrap_unary_op(operator.abs),
    np.invert: _wrap_unary_op(operator.invert),
}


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

        func: Callable[..., Any] = (
            _UFUNC_TO_OPERATOR.get(ufunc, ufunc) if not kwargs else ufunc
        )

        return apply_ufunc(
            func,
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
