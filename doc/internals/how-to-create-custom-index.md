---
file_format: mystnb
kernelspec:
  name: python3
---

```{currentmodule} xarray

```

(internals.custom-indexes)=

# How to create a custom index

```{warning}
This feature is highly experimental. Support for custom indexes has been
introduced in v2022.06.0 and is still incomplete. API is subject to change
without deprecation notice. However we encourage you to experiment and report issues that arise.
```

Xarray's built-in support for label-based indexing (e.g. `ds.sel(latitude=40, method="nearest")`) and alignment operations
relies on {py:class}`pandas.Index` objects. Pandas Indexes are powerful and suitable for many
applications but also have some limitations:

- it only works with 1-dimensional coordinates where explicit labels
  are fully loaded in memory
- it is hard to reuse it with irregular data for which there exist more
  efficient, tree-based structures to perform data selection
- it doesn't support extra metadata that may be required for indexing and
  alignment (e.g., a coordinate reference system)

Fortunately, Xarray now allows extending this functionality with custom indexes,
which can be implemented in 3rd-party libraries.

## The Index base class

Every Xarray index must inherit from the {py:class}`Index` base class. It is for
example the case of Xarray built-in `PandasIndex` and `PandasMultiIndex`
subclasses, which wrap {py:class}`pandas.Index` and
{py:class}`pandas.MultiIndex` respectively.

The `Index` API closely follows the {py:class}`Dataset` and
{py:class}`DataArray` API, e.g., for an index to support {py:meth}`DataArray.sel` it needs to
implement {py:meth}`Index.sel`, to support {py:meth}`DataArray.stack` and {py:meth}`DataArray.unstack` it
needs to implement {py:meth}`Index.stack` and {py:meth}`Index.unstack`, etc.

Some guidelines and examples are given below. More details can be found in the
documented {py:class}`Index` API.

## Minimal requirements

Every index must at least implement the {py:meth}`Index.from_variables` class
method, which is used by Xarray to build a new index instance from one or more
existing coordinates in a Dataset or DataArray.

Since any collection of coordinates can be passed to that method (i.e., the
number, order and dimensions of the coordinates are all arbitrary), it is the
responsibility of the index to check the consistency and validity of those input
coordinates.

For example, {py:class}`~xarray.indexes.PandasIndex` accepts only one coordinate and
{py:class}`~xarray.indexes.PandasMultiIndex` accepts one or more 1-dimensional coordinates that must all
share the same dimension. Other, custom indexes need not have the same
constraints, e.g.,

- a georeferenced raster index which only accepts two 1-d coordinates with
  distinct dimensions
- a staggered grid index which takes coordinates with different dimension name
  suffixes (e.g., "\_c" and "\_l" for center and left)

## Optional requirements

Pretty much everything else is optional. Depending on the method, in the absence
of a (re)implementation, an index will either raise a `NotImplementedError`
or won't do anything specific (just drop, pass or copy itself
from/to the resulting Dataset or DataArray).

For example, you can just skip re-implementing {py:meth}`Index.rename` if there
is no internal attribute or object to rename according to the new desired
coordinate or dimension names. In the case of `PandasIndex`, we rename the
underlying `pandas.Index` object and/or update the `PandasIndex.dim`
attribute since the associated dimension name has been changed.

## Inline representations

Xarray uses the optional `_repr_inline_(max_width)` method when it needs a compact,
one-line representation of an index while formatting a Dataset or DataArray. A
custom index can implement this method to expose the information most useful for
identifying it. The method should return a string; `max_width` is provided so an
implementation can limit the amount of detail when appropriate.

For example, a range-like custom index might include its bounds in the inline
representation while keeping the full details in `__repr__`::

    def _repr_inline_(self, max_width: int) -> str:
        return f"{self.__class__.__name__} (start={self.start}, stop={self.stop})"

## Wrap index data as coordinate data

In some cases it is possible to reuse the index's underlying object or structure
as coordinate data and hence avoid data duplication.

For `PandasIndex` and `PandasMultiIndex`, we
leverage the fact that `pandas.Index` objects expose some array-like API. In
Xarray we use some wrappers around those underlying objects as a thin
compatibility layer to preserve dtypes, handle explicit and n-dimensional
indexing, etc.

Other structures like tree-based indexes (e.g., kd-tree) may differ too much
from arrays to reuse it as coordinate data.

If the index data can be reused as coordinate data, the `Index` subclass
should implement {py:meth}`Index.create_variables`. This method accepts a
dictionary of variable names as keys and {py:class}`Variable` objects as values (used for propagating
variable metadata) and should return a dictionary of new {py:class}`Variable` or
{py:class}`IndexVariable` objects.

## Data selection

For an index to support label-based selection, it needs to at least implement
{py:meth}`Index.sel`. This method accepts a dictionary of labels where the keys
are coordinate names (already filtered for the current index) and the values can
be pretty much anything (e.g., a slice, a tuple, a list, a numpy array, a
{py:class}`Variable` or a {py:class}`DataArray`). It is the responsibility of
the index to properly handle those input labels.

{py:meth}`Index.sel` must return an instance of {py:class}`IndexSelResult`. The
latter is a small data class that holds positional indexers (indices) and that
may also hold new variables, new indexes, names of variables or indexes to drop,
names of dimensions to rename, etc. For example, this is useful in the case of
`PandasMultiIndex` as it allows Xarray to convert it into a single `PandasIndex`
when only one level remains after the selection.

The {py:class}`IndexSelResult` class is also used to merge results from label-based
selection performed by different indexes. Note that it is now possible to have
two distinct indexes for two 1-d coordinates sharing the same dimension, but it
is not currently possible to use those two indexes in the same call to
{py:meth}`Dataset.sel`.

Optionally, the index may also implement {py:meth}`Index.isel`. In the case of
`PandasIndex` we use it to create a new index object by just indexing the
underlying `pandas.Index` object. In other cases this may not be possible,
e.g., a kd-tree object may not be easily indexed. If `Index.isel()` is not
implemented, the index in just dropped in the DataArray or Dataset resulting
from the selection.

## Alignment

For an index to support alignment, it needs to implement:

- {py:meth}`Index.equals`, which compares the index with another index and
  returns either `True` or `False`
- {py:meth}`Index.join`, which combines the index with another index and returns
  a new Index object
- {py:meth}`Index.reindex_like`, which queries the index with another index and
  returns positional indexers that are used to re-index Dataset or DataArray
  variables along one or more dimensions

Xarray ensures that those three methods are called with an index of the same
type as argument.

## Meta-indexes

Nothing prevents writing a custom Xarray index that itself encapsulates other
Xarray index(es). We call such index a "meta-index".

Here is a small example of a meta-index for geospatial, raster datasets (i.e.,
regularly spaced 2-dimensional data) that internally relies on two
`PandasIndex` instances for the x and y dimensions respectively:

```{code-cell}
from xarray import Index
from xarray.core.indexes import PandasIndex
from xarray.core.indexing import merge_sel_results


class RasterIndex(Index):
    def __init__(self, xy_indexes):
        assert len(xy_indexes) == 2

        # must have two distinct dimensions
        dim = [idx.dim for idx in xy_indexes.values()]
        assert dim[0] != dim[1]

        self._xy_indexes = xy_indexes

    @classmethod
    def from_variables(cls, variables, *, options):
        assert len(variables) == 2

        xy_indexes = {
            k: PandasIndex.from_variables({k: v}, options=options)
            for k, v in variables.items()
        }

        return cls(xy_indexes)

    def create_variables(self, variables):
        idx_variables = {}

        for index in self._xy_indexes.values():
            idx_variables.update(index.create_variables(variables))

        return idx_variables

    def sel(self, labels):
        results = []

        for k, index in self._xy_indexes.items():
            if k in labels:
                results.append(index.sel({k: labels[k]}))

        return merge_sel_results(results)
```

This basic index only supports label-based selection. Providing a full-featured
index by implementing the other `Index` methods should be pretty
straightforward for this example, though.

This example is also not very useful unless we add some extra functionality on
top of the two encapsulated `PandasIndex` objects, such as a coordinate
reference system.

## How to use a custom index

You can use {py:meth}`Dataset.set_xindex` or {py:meth}`DataArray.set_xindex` to assign a
custom index to a Dataset or DataArray, e.g., using the `RasterIndex` above:

```{code-cell}
import numpy as np
import xarray as xr

da = xr.DataArray(
    np.random.uniform(size=(100, 50)),
    coords={"x": ("x", np.arange(50)), "y": ("y", np.arange(100))},
    dims=("y", "x"),
)

# Build a RasterIndex from the 'x' and 'y' coordinates
# Xarray creates default indexes for the 'x' and 'y' coordinates
# this will automatically drop those indexes
da_raster = da.set_xindex(["x", "y"], RasterIndex)

# RasterIndex now takes care of label-based selection
selected = da_raster.sel(x=10, y=slice(20, 50))
selected
```

(internals.custom-indexes.dependent-coordinates)=

## Coordinates an index depends on

An index owns the coordinates it is built from, i.e., the coordinates passed to
{py:meth}`Index.from_variables` (e.g., via {py:meth}`DataArray.set_xindex`).
Xarray keeps an index and its coordinates consistent: dropping or updating only
some of the coordinates of an index raises an error, as this would corrupt the
index.

Xarray knows nothing about other coordinates that an index may depend on,
though. Consider a custom index built from a 2-dimensional coordinate `x` whose
values are only meaningful together with the labels of the `view` coordinate,
and that stores a copy of those labels. Since the index does not own `view`,
operations like `da.assign_coords(view=...)` or `da.drop_vars("view")` succeed
without notifying the index, which silently becomes stale.

When the internal consistency of an index depends on the labels of a
coordinate, the index should own that coordinate as well. It is then protected
by Xarray like any other coordinate of the index. This does not mean that the
index must reimplement the behavior of that coordinate: like the meta-index
above, it may wrap an existing index and forward the relevant operations to it.

Here is a `PerViewIndex` that owns both the `view` and `x` coordinates. It
delegates everything related to `view` to an underlying `PandasIndex` and only
keeps track of the `x` coordinate data. For brevity, it does not implement
{py:meth}`Index.join`, {py:meth}`Index.reindex_like` or
{py:meth}`Index.concat`, so it does not support aligning or concatenating
objects with different `view` labels (combining the `x` data in those cases
depends on the specifics of the index).

```{code-cell}
import xarray as xr
from xarray import Index
from xarray.indexes import PandasIndex


class PerViewIndex(Index):
    """Index owning both the ``view`` and ``x`` coordinates.

    The values of ``x`` are only meaningful together with the ``view`` labels.
    """

    def __init__(self, view_index, x_name, x_var):
        self._view_index = view_index  # a PandasIndex for the 'view' coordinate
        self._x_name = x_name
        self._x_var = x_var

    @classmethod
    def from_variables(cls, variables, *, options):
        x_name = options["x"]
        if len(variables) != 2 or x_name not in variables:
            raise ValueError(f"expected exactly 2 coordinates, including {x_name!r}")

        view_vars = {k: v for k, v in variables.items() if k != x_name}
        view_index = PandasIndex.from_variables(view_vars, options={})

        x_var = variables[x_name]
        if view_index.dim not in x_var.dims:
            raise ValueError(f"{x_name!r} must have dimension {view_index.dim!r}")

        return cls(view_index, x_name, x_var)

    @property
    def view_labels(self):
        return self._view_index.index.values

    def create_variables(self, variables=None):
        variables = variables or {}
        view_vars = {k: v for k, v in variables.items() if k != self._x_name}
        idx_vars = self._view_index.create_variables(view_vars)
        idx_vars[self._x_name] = self._x_var
        return idx_vars

    def sel(self, labels, **kwargs):
        if self._x_name in labels:
            raise NotImplementedError(f"cannot select on {self._x_name!r}")
        # label-based selection on 'view' is entirely handled by PandasIndex
        return self._view_index.sel(labels, **kwargs)

    def isel(self, indexers):
        view_index = self._view_index
        if view_index.dim in indexers:
            view_index = view_index.isel({view_index.dim: indexers[view_index.dim]})
            if view_index is None:
                # e.g., scalar selection along 'view': drop this index
                return None

        x_indexers = {k: v for k, v in indexers.items() if k in self._x_var.dims}
        return type(self)(view_index, self._x_name, self._x_var.isel(x_indexers))

    def rename(self, name_dict, dims_dict):
        view_index = self._view_index.rename(name_dict, dims_dict)
        x_name = name_dict.get(self._x_name, self._x_name)
        x_dims = tuple(dims_dict.get(d, d) for d in self._x_var.dims)
        x_var = xr.Variable(
            x_dims,
            self._x_var.data,
            attrs=self._x_var.attrs,
            encoding=self._x_var.encoding,
        )
        return type(self)(view_index, x_name, x_var)

    def equals(self, other, *, exclude=None):
        return (
            isinstance(other, type(self))
            and self._x_name == other._x_name
            and self._view_index.equals(other._view_index, exclude=exclude)
            and self._x_var.equals(other._x_var)
        )
```

Building the index from both coordinates replaces the default index of `view`:

```{code-cell}
da = xr.DataArray(
    np.arange(6.0).reshape(2, 3),
    dims=("view", "i"),
    coords={
        "view": [10, 20],
        "x": (("view", "i"), np.linspace(0.0, 1.0, 6).reshape(2, 3)),
    },
)
da = da.set_xindex(["view", "x"], PerViewIndex, x="x")
da
```

Label-based selection, positional indexing and renaming all go through the
wrapped `PandasIndex`:

```{code-cell}
da.sel(view=[20]).isel(i=slice(0, 2)).rename(view="v")
```

Since `PerViewIndex` owns `view`, replacing (or dropping) this coordinate
independently of `x` is rejected instead of leaving the index in an
inconsistent state:

```{code-cell}
:tags: [raises-exception]

da.assign_coords(view=[1, 2])
```

To relabel `view`, create a new index and replace it together with all of its
coordinates using {py:meth}`Coordinates.from_xindex`:

```{code-cell}
new_index = PerViewIndex.from_variables(
    {"view": xr.Variable("view", [1, 2]), "x": da.x.variable}, options={"x": "x"}
)
relabelled = da.assign_coords(xr.Coordinates.from_xindex(new_index))
relabelled.xindexes["x"].view_labels
```

Which coordinates an index should own, and which methods it should implement
or forward to a wrapped index, depend on the index. Wrapping a `PandasIndex` is
only one option, which is convenient when one of the coordinates is a regular
1-dimensional dimension coordinate.
