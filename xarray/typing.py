"""Public typing utilities for use by external libraries."""

from xarray.computation.rolling import (
    DataArrayCoarsen,
    DataArrayRolling,
    DatasetRolling,
)
from xarray.computation.weighted import DataArrayWeighted, DatasetWeighted, Weighted
from xarray.core.groupby import DataArrayGroupBy
from xarray.core.resample import DataArrayResample
from xarray.core.types import ChunksLike
from xarray.namedarray._typing import DimsLike

__all__ = [
    "ChunksLike",
    "DataArrayCoarsen",
    "DataArrayGroupBy",
    "DataArrayResample",
    "DataArrayRolling",
    "DataArrayWeighted",
    "DatasetRolling",
    "DatasetWeighted",
    "DimsLike",
    "Weighted",
]
