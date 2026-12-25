import xarray as xr
from xarray.core.datatree import DataTree


class Datatree:
    def setup(self):
        run1 = DataTree.from_dict({"run1": xr.Dataset({"a": 1})})
        self.d_few = {"run1": run1}
        self.d_many = {f"run{i}": xr.Dataset({"a": 1}) for i in range(100)}

    def time_from_dict_few(self):
        DataTree.from_dict(self.d_few)

    def time_from_dict_many(self):
        DataTree.from_dict(self.d_many)


def chain_paths(depth: int) -> list[str]:
    return ["/".join(["a"] * (i + 1)) for i in range(depth)]


def flat_dict(n: int) -> dict[str, xr.Dataset]:
    return {f"child_{i}": xr.Dataset({"v": i}) for i in range(n)}


def deep_dict(depth: int) -> dict[str, xr.Dataset]:
    return {path: xr.Dataset({"v": i}) for i, path in enumerate(chain_paths(depth))}


def balanced_dict(depth: int) -> dict[str, xr.Dataset]:
    data = {}
    level = [""]
    for i in range(depth):
        next_level = []
        for parent in level:
            for side in ("left", "right"):
                path = f"{parent}/{side}" if parent else side
                next_level.append(path)
                data[path] = xr.Dataset({"a": i})
        level = next_level
    return data


def make_tree_dict(shape: str, size: int) -> dict[str, xr.Dataset]:
    if shape == "flat":
        return flat_dict(size)
    elif shape == "deep":
        return deep_dict(size)
    elif shape == "balanced":
        return balanced_dict(size)
    else:
        raise ValueError(shape)


# Keep the "deep" size small: copying a deep tree was exponential in its depth
# before GH9511, so larger sizes would effectively hang when benchmarking
# older commits.
COPY_CASES = [
    ("flat", 100),
    ("flat", 1000),
    ("deep", 15),
    ("balanced", 8),
    ("balanced", 10),
]


class DatatreeCopy:
    """Copy trees of different shapes, including deep hierarchies."""

    params = [COPY_CASES]
    param_names = ["case"]
    number = 1
    repeat = 3

    def setup(self, case):
        shape, size = case
        self.tree = DataTree.from_dict(make_tree_dict(shape, size))

    def time_copy(self, case):
        self.tree.copy()

    def peakmem_copy(self, case):
        self.tree.copy()
