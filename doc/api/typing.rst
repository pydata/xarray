.. currentmodule:: xarray.typing

Typing
======

Type aliases used in the type hints of xarray's functions and methods. They can
also be imported from ``xarray.typing`` for the type hints of your own code.

.. py:type:: Dims
   :canonical: xarray.core.types.Dims

   One or more dimension names: ``str | Collection[Hashable] | EllipsisType | None``.
   ``None`` and ``...`` stand for all dimensions.
