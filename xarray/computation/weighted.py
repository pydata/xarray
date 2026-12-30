from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast, override

import numpy as np
from numpy.typing import ArrayLike

from xarray.computation.apply_ufunc import apply_ufunc
from xarray.computation.computation import dot
from xarray.core import dtypes, duck_array_ops, utils
from xarray.core.types import T_DataArray, T_Xarray
from xarray.namedarray._typing import DimsLike
from xarray.namedarray.utils import is_duck_dask_array
from xarray.structure.alignment import align, broadcast

# Weighted quantile methods are a subset of the numpy supported quantile methods.
QUANTILE_METHODS = Literal[
    "linear",
    "interpolated_inverted_cdf",
    "hazen",
    "weibull",
    "median_unbiased",
    "normal_unbiased",
]

_WEIGHTED_REDUCE_DOCSTRING_TEMPLATE = """
    Reduce this {cls}'s data by a weighted ``{fcn}`` along some dimension(s).

    Parameters
    ----------
    dim : Hashable or Iterable of Hashable, optional
        Dimension(s) over which to apply the weighted ``{fcn}``.
    skipna : bool or None, optional
        If True, skip missing values (as marked by NaN). By default, only
        skips missing values for float dtypes; other dtypes either do not
        have a sentinel missing value (int) or skipna=True has not been
        implemented (object, datetime64 or timedelta64).
    keep_attrs : bool or None, optional
        If True, the attributes (``attrs``) will be copied from the original
        object to the new one.  If False (default), the new object will be
        returned without attributes.

    Returns
    -------
    reduced : {cls}
        New {cls} object with weighted ``{fcn}`` applied to its data and
        the indicated dimension(s) removed.

    Notes
    -----
    Returns {on_zero} if the ``weights`` sum to 0.0 along the reduced
    dimension(s).

    The ``weights`` are not normalized: ``sum`` and ``sum_of_squares`` scale
    with them, whereas ``mean``, ``var`` and ``std`` don't depend on their scale.

    Data without some of the reduced dimensions is treated as if it had size 1
    along them, i.e. it is broadcast against the ``weights``.
    """

_SUM_OF_WEIGHTS_DOCSTRING = """
    Calculate the sum of weights, accounting for missing values in the data.

    Parameters
    ----------
    dim : str or sequence of str, optional
        Dimension(s) over which to sum the weights.
    keep_attrs : bool, optional
        If True, the attributes (``attrs``) will be copied from the original
        object to the new one.  If False (default), the new object will be
        returned without attributes.

    Returns
    -------
    reduced : {cls}
        New {cls} object with the sum of the weights over the given dimension.
    """

_WEIGHTED_QUANTILE_DOCSTRING_TEMPLATE = """
    Apply a weighted ``quantile`` to this {cls}'s data along some dimension(s).

    Weights are interpreted as *sampling weights* (or probability weights) and
    describe how a sample is scaled to the whole population [1]_. There are
    other possible interpretations for weights, *precision weights* describing the
    precision of observations, or *frequency weights* counting the number of identical
    observations, however, they are not implemented here.

    For compatibility with NumPy's non-weighted ``quantile`` (which is used by
    ``DataArray.quantile`` and ``Dataset.quantile``), the only interpolation
    method supported by this weighted version corresponds to the default "linear"
    option of ``numpy.quantile``. This is "Type 7" option, described in Hyndman
    and Fan (1996) [2]_. The implementation is largely inspired by a blog post
    from A. Akinshin's (2023) [3]_.

    Parameters
    ----------
    q : float or sequence of float
        Quantile to compute, which must be between 0 and 1 inclusive.
    dim : str or sequence of str, optional
        Dimension(s) over which to apply the weighted ``quantile``.
    skipna : bool, optional
        If True, skip missing values (as marked by NaN). By default, only
        skips missing values for float dtypes; other dtypes either do not
        have a sentinel missing value (int) or skipna=True has not been
        implemented (object, datetime64 or timedelta64).
    keep_attrs : bool, optional
        If True, the attributes (``attrs``) will be copied from the original
        object to the new one.  If False (default), the new object will be
        returned without attributes.

    Returns
    -------
    quantiles : {cls}
        New {cls} object with weighted ``quantile`` applied to its data and
        the indicated dimension(s) removed.

    See Also
    --------
    numpy.nanquantile, pandas.Series.quantile, Dataset.quantile, DataArray.quantile

    Notes
    -----
    Returns NaN if the ``weights`` sum to 0.0 along the reduced
    dimension(s).

    References
    ----------
    .. [1] https://notstatschat.rbind.io/2020/08/04/weights-in-statistics/
    .. [2] Hyndman, R. J. & Fan, Y. (1996). Sample Quantiles in Statistical Packages.
           The American Statistician, 50(4), 361–365. https://doi.org/10.2307/2684934
    .. [3] Akinshin, A. (2023) "Weighted quantile estimators" arXiv:2304.07265 [stat.ME]
           https://arxiv.org/abs/2304.07265
    """


if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from xarray.core.dataarray import DataArray
    from xarray.core.dataset import Dataset


class Weighted[T_Xarray: (DataArray, Dataset)]:
    """An object that implements weighted operations.

    You should create a Weighted object by using the ``DataArray.weighted`` or
    ``Dataset.weighted`` methods.

    See Also
    --------
    Dataset.weighted
    DataArray.weighted
    """

    __slots__ = ("obj", "weights")

    def __init__(self, obj: T_Xarray, weights: T_DataArray) -> None:
        """Create a Weighted object.

        Parameters
        ----------
        obj : DataArray or Dataset
            Object over which the weighted reduction operation is applied.
        weights : DataArray
            An array of weights associated with the values in the obj.
            Each value in the obj contributes to the reduction operation
            according to its associated weight.

        Notes
        -----
        ``weights`` must be a ``DataArray`` and cannot contain missing values.
        Missing values can be replaced by ``weights.fillna(0)``.
        """
        from xarray.core.dataarray import DataArray

        if not isinstance(weights, DataArray):
            raise ValueError("`weights` must be a DataArray")

        def _weight_check(w):
            # Ref https://github.com/pydata/xarray/pull/4559/files#r515968670
            if duck_array_ops.array_any(duck_array_ops.isnull(w)):
                raise ValueError(
                    "`weights` cannot contain missing values. "
                    "Missing values can be replaced by `weights.fillna(0)`."
                )
            return w

        if is_duck_dask_array(weights.data):
            # assign to copy - else the check is not triggered
            weights = weights.copy(
                data=weights.data.map_blocks(_weight_check, dtype=weights.dtype),  # type: ignore[call-arg, arg-type]
                deep=False,
            )

        else:
            _weight_check(weights.data)

        if obj.dims and weights.dims and not set(obj.dims) & set(weights.dims):
            utils.emit_user_level_warning(
                f"`weights` dimensions {tuple(weights.dims)} do not overlap with the "
                f"dimensions {tuple(obj.dims)} of the object being weighted, so they "
                "are broadcast against it. Check that the dimension names match.",
                UserWarning,
            )

        self.obj: T_Xarray = obj
        self.weights: T_DataArray = weights

    def _check_dim(self, dim: DimsLike):
        """Raise an error if any dimension is missing."""
        all_dims = set(self.obj.dims).union(set(self.weights.dims))
        dims = utils.parse_dims_as_set(dim, all_dims, check_exists=False)

        missing_dims = dims - all_dims
        if missing_dims:
            raise ValueError(
                f"Dimensions {tuple(missing_dims)} not found in {self.__class__.__name__} dimensions {tuple(all_dims)}"
            )

    @staticmethod
    def _reduce(
        da: T_DataArray,
        weights: T_DataArray,
        dim: DimsLike = None,
        skipna: bool | None = None,
    ) -> T_DataArray:
        """Reduce using dot; equivalent to (da * weights).sum(dim, skipna).

        for internal use only
        """
        # need to infer dims as we use `dot`
        if dim is None:
            dim = ...

        # need to mask invalid values in da, as `dot` does not implement skipna
        if skipna or (skipna is None and da.dtype.kind in "cfO"):
            da = da.fillna(0.0)

        # `dot` accumulates in the input dtype, so promote bool and small
        # integers like `sum` does; else e.g. uint8 weights overflow (GH11867)
        data_dtype = getattr(da.dtype, "numpy_dtype", da.dtype)
        weights_dtype = getattr(weights.dtype, "numpy_dtype", weights.dtype)
        dtype = np.result_type(data_dtype, weights_dtype)
        if dtype.kind in "biu" and dtype.itemsize < 8:
            dtype = np.dtype(np.uint64 if dtype.kind == "u" else np.int64)
            da = da.astype(dtype)
            weights = weights.astype(dtype)

        # `dot` does not broadcast arrays, so this avoids creating a large
        # DataArray (if `weights` has additional dimensions)
        return dot(da, weights, dim=dim)

    def _sum_of_weights(self, da: T_DataArray, dim: DimsLike = None) -> T_DataArray:
        """Calculate the sum of weights, accounting for missing values."""
        # we need to mask data values that are nan; else the weights are wrong
        mask = da.notnull()

        # bool -> int, because ``xr.dot([True, True], [True, True])`` -> True
        # (and not 2); GH4074
        if self.weights.dtype == bool:
            sum_of_weights = self._reduce(
                mask,
                duck_array_ops.astype(self.weights, dtype=int),
                dim=dim,
                skipna=False,
            )
        else:
            sum_of_weights = self._reduce(mask, self.weights, dim=dim, skipna=False)

        # 0-weights are not valid
        valid_weights = sum_of_weights != 0.0

        return sum_of_weights.where(valid_weights)

    def _sum_of_squares(
        self,
        da: T_DataArray,
        dim: DimsLike = None,
        skipna: bool | None = None,
    ) -> T_DataArray:
        """Reduce a DataArray by a weighted ``sum_of_squares`` along some dimension(s)."""
        demeaned = da - self._weighted_mean(da, dim=dim)
        squared = (
            (demeaned.conj() * demeaned).real if da.dtype.kind == "c" else demeaned**2
        )

        # TODO: unsure why mypy complains about these being DataArray return types
        # rather than T_DataArray?
        return self._reduce(squared, self.weights, dim=dim, skipna=skipna)  # type: ignore[return-value]

    def _weighted_sum(
        self,
        da: T_DataArray,
        dim: DimsLike = None,
        skipna: bool | None = None,
    ) -> T_DataArray:
        """Reduce a DataArray by a weighted ``sum`` along some dimension(s)."""
        return self._reduce(da, self.weights, dim=dim, skipna=skipna)  # type: ignore[return-value]

    def _timelike_weighted_mean(
        self,
        da: T_DataArray,
        dim: DimsLike = None,
        skipna: bool | None = None,
    ) -> T_DataArray:
        """Reduce datetime64 or timedelta64 data by a weighted mean.

        Mirrors ``duck_array_ops._timelike_reduce``: subtract the per-slice
        minimum in int64 ticks (converting distances to float64 via uint64 for
        full-range precision without overflow), compute the weighted mean, and
        add the offset back in the original dtype.
        """
        reduce_dims = da.dims if dim is None or dim is ... else dim
        reduce_dims_tuple = (
            (reduce_dims,) if isinstance(reduce_dims, str) else tuple(reduce_dims)
        )
        if any(da.sizes[d] == 0 for d in reduce_dims_tuple):
            empty_float = da.astype(np.int64).astype(float)
            mean_empty = self._weighted_mean(empty_float, dim=dim, skipna=skipna)
            return (
                mean_empty.fillna(0.0)
                .astype(np.int64)
                .where(False, np.int64(np.iinfo(np.int64).min))
                .astype(da.dtype)
            )

        nat = da.isnull()
        ticks = da.astype(np.int64)
        offset = ticks.where(~nat, np.int64(np.iinfo(np.int64).max)).min(
            dim=reduce_dims
        )
        # int64 subtraction wraps around, but the true distance fits in uint64
        distances = (ticks.where(~nat, offset) - offset).astype(np.uint64)
        distances = distances.astype(float).where(~nat)
        mean_distances = self._weighted_mean(distances, dim=dim, skipna=skipna)

        # Clamp to the representable uint64 magnitude before casting back; handle
        # negative results (possible with negative weights) explicitly so sign
        # conversion never relies on platform-specific float-to-uint64 behavior.
        limit = np.nextafter(2.0**64, 0)
        mean_distances = mean_distances.clip(min=-limit, max=limit)
        missing = mean_distances.isnull()
        valid = mean_distances.where(~missing, 0.0)
        neg = valid < 0
        mag = np.abs(valid).astype(np.uint64)
        offset_u64 = offset.astype(np.uint64)
        ticks_out = (
            (offset_u64 + mag)
            .astype(np.int64)
            .where(~neg, (offset_u64 - mag).astype(np.int64))
        )
        return ticks_out.where(~missing, np.int64(np.iinfo(np.int64).min)).astype(
            da.dtype
        )

    def _weighted_mean(
        self,
        da: T_DataArray,
        dim: DimsLike = None,
        skipna: bool | None = None,
    ) -> T_DataArray:
        """Reduce a DataArray by a weighted ``mean`` along some dimension(s)."""
        if dtypes.is_datetime_like(da.dtype):
            return self._timelike_weighted_mean(da, dim=dim, skipna=skipna)

        weighted_sum = self._weighted_sum(da, dim=dim, skipna=skipna)

        sum_of_weights = self._sum_of_weights(da, dim=dim)

        return weighted_sum / sum_of_weights

    def _weighted_var(
        self,
        da: T_DataArray,
        dim: DimsLike = None,
        skipna: bool | None = None,
    ) -> T_DataArray:
        """Reduce a DataArray by a weighted ``var`` along some dimension(s)."""
        sum_of_squares = self._sum_of_squares(da, dim=dim, skipna=skipna)

        sum_of_weights = self._sum_of_weights(da, dim=dim)

        return sum_of_squares / sum_of_weights

    def _weighted_std(
        self,
        da: T_DataArray,
        dim: DimsLike = None,
        skipna: bool | None = None,
    ) -> T_DataArray:
        """Reduce a DataArray by a weighted ``std`` along some dimension(s)."""
        return cast("T_DataArray", np.sqrt(self._weighted_var(da, dim, skipna)))

    def _weighted_quantile(
        self,
        da: T_DataArray,
        q: ArrayLike,
        dim: DimsLike = None,
        skipna: bool | None = None,
    ) -> T_DataArray:
        """Apply a weighted ``quantile`` to a DataArray along some dimension(s)."""

        def _get_h(n: float, q: np.ndarray, method: QUANTILE_METHODS) -> np.ndarray:
            """Return the interpolation parameter."""
            # Note that options are not yet exposed in the public API.
            h: np.ndarray
            if method == "linear":
                h = (n - 1) * q + 1
            elif method == "interpolated_inverted_cdf":
                h = n * q
            elif method == "hazen":
                h = n * q + 0.5
            elif method == "weibull":
                h = (n + 1) * q
            elif method == "median_unbiased":
                h = (n + 1 / 3) * q + 1 / 3
            elif method == "normal_unbiased":
                h = (n + 1 / 4) * q + 3 / 8
            else:
                raise ValueError(f"Invalid method: {method}.")
            return h.clip(1, n)

        def _weighted_quantile_1d(
            data: np.ndarray,
            weights: np.ndarray,
            q: np.ndarray,
            skipna: bool,
            method: QUANTILE_METHODS = "linear",
        ) -> np.ndarray:
            # This algorithm has been adapted from:
            #   https://aakinshin.net/posts/weighted-quantiles/#reference-implementation
            is_nan = np.isnan(data)
            if skipna:
                # Remove nans from data and weights
                not_nan = ~is_nan
                data = data[not_nan]
                weights = weights[not_nan]
            elif is_nan.any():
                # Return nan if data contains any nan
                return np.full(q.size, np.nan)

            # Filter out data (and weights) associated with zero weights, which also flattens them
            nonzero_weights = weights != 0
            data = data[nonzero_weights]
            weights = weights[nonzero_weights]
            n = data.size

            if n == 0:
                # Possibly empty after nan or zero weight filtering above
                return np.full(q.size, np.nan)

            # Kish's effective sample size
            nw = weights.sum() ** 2 / (weights**2).sum()

            # Sort data and weights
            sorter = np.argsort(data)
            data = data[sorter]
            weights = weights[sorter]

            # Normalize and sum the weights
            weights = weights / weights.sum()
            weights_cum = np.append(0, weights.cumsum())

            # Vectorize the computation by transposing q with respect to weights
            q = np.atleast_2d(q).T

            # Get the interpolation parameter for each q
            h = _get_h(nw, q, method)

            # Find the samples contributing to the quantile computation (at *positions* between (h-1)/nw and h/nw)
            u = np.maximum((h - 1) / nw, np.minimum(h / nw, weights_cum))

            # Compute their relative weight
            v = u * nw - h + 1
            w = np.diff(v)

            # Apply the weights
            return (data * w).sum(axis=1)

        if skipna is None and da.dtype.kind in "cfO":
            skipna = True

        scalar = utils.is_scalar(q)
        q = np.atleast_1d(np.asarray(q, dtype=np.float64))

        if q.ndim > 1:
            raise ValueError("q must be a scalar or 1d")

        if np.any((q < 0) | (q > 1)):
            raise ValueError("q values must be between 0 and 1")

        if dim is None or dim is ...:
            dim = da.dims

        if utils.is_scalar(dim):
            dim = [dim]

        # To satisfy mypy
        dim = cast(Sequence, dim)

        # need to align *and* broadcast
        # - `_weighted_quantile_1d` requires arrays with the same shape
        # - broadcast does an outer join, which can introduce NaN to weights
        # - therefore we first need to do align(..., join="inner")

        # TODO: use broadcast(..., join="inner") once available
        # see https://github.com/pydata/xarray/issues/6304

        da, weights = align(da, self.weights, join="inner")
        da, weights = broadcast(da, weights)

        result = apply_ufunc(
            _weighted_quantile_1d,
            da,
            weights,
            input_core_dims=[dim, dim],
            output_core_dims=[["quantile"]],
            output_dtypes=[np.float64],
            dask_gufunc_kwargs=dict(output_sizes={"quantile": len(q)}),
            dask="parallelized",
            vectorize=True,
            kwargs={"q": q, "skipna": skipna},
        )

        result = result.transpose("quantile", ...)
        result = result.assign_coords(quantile=q)
        if scalar:
            result = result.squeeze("quantile")
        return result

    def _map(
        self,
        func: Callable[..., DataArray],
        dataset: Dataset,
        dim: DimsLike,
        **kwargs: Any,
    ) -> Dataset:
        """Apply ``func`` to each data variable of ``dataset``.

        A variable is treated as if it had size 1 along the reduced dimensions
        it doesn't have, i.e. it is broadcast against the weights along them.
        Instead of broadcasting the data, the weights are summed along these
        dimensions, which gives the same result.
        """
        all_dims = set(self.obj.dims) | set(self.weights.dims)
        reduce_dims = utils.parse_dims_as_set(dim, all_dims, check_exists=False)
        keep_attrs = kwargs.pop("keep_attrs", None)

        def reduce(da: DataArray) -> DataArray:
            data_dims = [d for d in da.dims if d in reduce_dims]
            weight_dims = [
                d for d in self.weights.dims if d in reduce_dims and d not in da.dims
            ]

            if func == self._weighted_quantile:
                # the effective sample size depends on the individual weights,
                # so the data has to be broadcast against them
                return func(da, dim=data_dims + weight_dims, **kwargs)

            weighted = self
            if weight_dims:
                # summing valid weights can't introduce missing values
                weighted = copy.copy(self)
                weighted.weights = self.weights.sum(weight_dims)

            if func == self._weighted_mean and not data_dims:
                # the mean along size-1 dimensions is the value itself
                if da.dtype.kind in "biu":
                    da = da.astype(float)
                return da.where(weighted.weights != 0)

            return getattr(weighted, func.__name__)(da, dim=data_dims, **kwargs)

        return dataset.map(reduce, keep_attrs=keep_attrs)

    def _implementation(self, func, dim, **kwargs):
        raise NotImplementedError("Use `Dataset.weighted` or `DataArray.weighted`")

    def sum_of_weights(
        self,
        dim: DimsLike = None,
        *,
        keep_attrs: bool | None = None,
    ) -> T_Xarray:
        return self._implementation(
            self._sum_of_weights, dim=dim, keep_attrs=keep_attrs
        )

    def sum_of_squares(
        self,
        dim: DimsLike = None,
        *,
        skipna: bool | None = None,
        keep_attrs: bool | None = None,
    ) -> T_Xarray:
        return self._implementation(
            self._sum_of_squares, dim=dim, skipna=skipna, keep_attrs=keep_attrs
        )

    def sum(
        self,
        dim: DimsLike = None,
        *,
        skipna: bool | None = None,
        keep_attrs: bool | None = None,
    ) -> T_Xarray:
        return self._implementation(
            self._weighted_sum, dim=dim, skipna=skipna, keep_attrs=keep_attrs
        )

    def mean(
        self,
        dim: DimsLike = None,
        *,
        skipna: bool | None = None,
        keep_attrs: bool | None = None,
    ) -> T_Xarray:
        return self._implementation(
            self._weighted_mean, dim=dim, skipna=skipna, keep_attrs=keep_attrs
        )

    def var(
        self,
        dim: DimsLike = None,
        *,
        skipna: bool | None = None,
        keep_attrs: bool | None = None,
    ) -> T_Xarray:
        return self._implementation(
            self._weighted_var, dim=dim, skipna=skipna, keep_attrs=keep_attrs
        )

    def std(
        self,
        dim: DimsLike = None,
        *,
        skipna: bool | None = None,
        keep_attrs: bool | None = None,
    ) -> T_Xarray:
        return self._implementation(
            self._weighted_std, dim=dim, skipna=skipna, keep_attrs=keep_attrs
        )

    def quantile(
        self,
        q: ArrayLike,
        *,
        dim: DimsLike = None,
        keep_attrs: bool | None = None,
        skipna: bool = True,
    ) -> T_Xarray:
        return self._implementation(
            self._weighted_quantile, q=q, dim=dim, skipna=skipna, keep_attrs=keep_attrs
        )

    def __repr__(self) -> str:
        """Provide a nice str repr of our Weighted object."""
        klass = self.__class__.__name__
        weight_dims = ", ".join(map(str, self.weights.dims))
        return f"{klass} with weights along dimensions: {weight_dims}"


class DataArrayWeighted(Weighted["DataArray"]):
    @override
    def _implementation(self, func, dim, **kwargs) -> DataArray:
        self._check_dim(dim)

        dataset = self._map(func, self.obj._to_temp_dataset(), dim, **kwargs)
        result = self.obj._from_temp_dataset(dataset)

        # Clear attrs when keep_attrs is explicitly False
        # (weighted operations can propagate attrs from weights through internal computations)
        if kwargs.get("keep_attrs") is False:
            result.attrs = {}
            for var in result.coords.values():
                var.attrs = {}

        return result


class DatasetWeighted(Weighted["Dataset"]):
    def _restore_coords(self, dim: DimsLike, ds: Dataset) -> Dataset:
        """Restore orphaned coordinates and dimensions.

        self.obj.map will drop orphaned coordinates & dims that are not in
        the weights DataArray. This restores them.
        """
        all_dims = set(self.obj.dims) | set(self.weights.dims)
        reduced_dims = utils.parse_dims_as_set(dim, all_dims, check_exists=False)

        to_drop = [
            name
            for name, coord in self.obj.coords.items()
            if name in ds.coords or not reduced_dims.isdisjoint(coord.dims)
        ]
        return ds.assign_coords(self.obj.coords.drop_vars(to_drop))

    @override
    def _implementation(
        self, func: Callable[..., DataArray], dim: DimsLike, **kwargs: Any
    ) -> Dataset:
        self._check_dim(dim)
        dataset = self.obj
        # Counting valid weights works for nonnumeric variables too.
        if func != self._sum_of_weights:
            allowed_kinds = "biufcmM" if func == self._weighted_mean else "biufcm"
            numeric_vars = [
                name
                for name, var in dataset.data_vars.items()
                if var.dtype.kind in allowed_kinds
            ]
            dataset = dataset[numeric_vars]
        result = self._map(func, dataset, dim, **kwargs)
        result = self._restore_coords(dim, result)

        # Clear attrs when keep_attrs is explicitly False
        # (weighted operations can propagate attrs from weights through internal computations)
        if kwargs.get("keep_attrs") is False:
            result.attrs = {}
            for var in result.data_vars.values():
                var.attrs = {}
            for var in result.coords.values():
                var.attrs = {}

        return result


def _inject_docstring(cls, cls_name):
    cls.sum_of_weights.__doc__ = _SUM_OF_WEIGHTS_DOCSTRING.format(cls=cls_name)

    cls.sum.__doc__ = _WEIGHTED_REDUCE_DOCSTRING_TEMPLATE.format(
        cls=cls_name, fcn="sum", on_zero="0"
    )

    cls.mean.__doc__ = _WEIGHTED_REDUCE_DOCSTRING_TEMPLATE.format(
        cls=cls_name, fcn="mean", on_zero="NaN"
    )

    cls.sum_of_squares.__doc__ = _WEIGHTED_REDUCE_DOCSTRING_TEMPLATE.format(
        cls=cls_name, fcn="sum_of_squares", on_zero="0"
    )

    cls.var.__doc__ = _WEIGHTED_REDUCE_DOCSTRING_TEMPLATE.format(
        cls=cls_name, fcn="var", on_zero="NaN"
    )

    cls.std.__doc__ = _WEIGHTED_REDUCE_DOCSTRING_TEMPLATE.format(
        cls=cls_name, fcn="std", on_zero="NaN"
    )

    cls.quantile.__doc__ = _WEIGHTED_QUANTILE_DOCSTRING_TEMPLATE.format(cls=cls_name)


_inject_docstring(DataArrayWeighted, "DataArray")
_inject_docstring(DatasetWeighted, "Dataset")
