import datetime
import inspect
import pydoc
import re
import os
import pathlib
import subprocess
import sys
from contextlib import suppress
from textwrap import dedent, indent
from typing import Any, ForwardRef, TypeVar, get_args, get_origin
import packaging.version
import sphinx_autosummary_accessors
import yaml
from docutils import nodes
from docutils.utils import get_source_line
from sphinx.addnodes import pending_xref
from sphinx.application import Sphinx
from sphinx.domains import Domain
from sphinx.environment import BuildEnvironment
from sphinx.ext import intersphinx
from sphinx.ext.autodoc import (
    AttributeDocumenter,
    ClassDocumenter,
    FunctionDocumenter,
    MethodDocumenter,
    PropertyDocumenter,
)
from sphinx.util import logging
from sphinx.util.docstrings import prepare_docstring

import xarray

LOGGER = logging.getLogger("conf")

allowed_failures = set()

print("python exec:", sys.executable)
print("sys.path:", sys.path)
print(f"xarray: {xarray.__version__}, {xarray.__file__}")

with suppress(ImportError):
    import matplotlib

    matplotlib.use("Agg")

try:
    import cartopy  # noqa: F401
except ImportError:
    allowed_failures.update(
        [
            "gallery/plot_cartopy_facetgrid.py",
        ]
    )

# -- General configuration ------------------------------------------------

# If your documentation needs a minimal Sphinx version, state it here.
# needs_sphinx = '1.0'

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.

extensions = [
    "sphinxcontrib.mermaid",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.extlinks",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx_autosummary_accessors",
    "sphinx.ext.linkcode",
    "sphinxext.opengraph",
    "sphinx_copybutton",
    "sphinxext.rediraffe",
    "sphinx_design",
    "sphinx_inline_tabs",
    "sphinx_remove_toctrees",
    "jupyterlite_sphinx",
    "sphinx_llm.txt",
    "myst_nb",
]


extlinks = {
    "issue": ("https://github.com/pydata/xarray/issues/%s", "GH%s"),
    "pull": ("https://github.com/pydata/xarray/pull/%s", "PR%s"),
    "discussion": ("https://github.com/pydata/xarray/discussions/%s", "D%s"),
}

# sphinx-copybutton configuration
copybutton_prompt_text = r">>> |\.\.\. |\$ |In \[\d*\]: | {2,5}\.{3,}: | {5,8}: "
copybutton_prompt_is_regexp = True

# myst-nb
# RTD does not publish the .err.log report, so print tracebacks in the build log
nb_execution_show_tb = True

# AutoDoc configuration
autosummary_generate = True

# Warn about all references that can't be resolved, see ``warn_missing_reference``
# for the ones that are ignored.
nitpicky = True
nitpick_ignore_regex = [
    # not in the API reference yet
    (r"py:.*", r"(xarray\.)?NamedArray(\..*)?"),
    (r"py:.*", r"xarray\.core\.accessor_dt\.CombinedDatetimelikeAccessor"),
    # not in the intersphinx inventories of these packages
    (r"py:.*", r"cubed\.(array_api|Array\.chunks|core\..*)"),
    (r"py:.*", r"dask\.array(\.cumreduction)?"),
    (r"py:.*", r"hypothesis\.extra\.array_api"),
    (r"py:.*", r"opt_einsum\.contract"),
    # the command line tool
    (r"py:.*", r"ncdump"),
]
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented"

# Napoleon configuration
napoleon_google_docstring = False
napoleon_numpy_docstring = True
# switched on for the typehint_modules by prepare_typehint_docstring
napoleon_use_param = False
napoleon_use_rtype = False
napoleon_preprocess_types = True
napoleon_type_aliases = {
    # general terms
    "sequence": ":term:`sequence`",
    "iterable": ":term:`iterable`",
    "callable": ":py:func:`callable`",
    "dict_like": ":term:`dict-like <mapping>`",
    "dict-like": ":term:`dict-like <mapping>`",
    "path-like": ":term:`path-like <path-like object>`",
    "mapping": ":term:`mapping`",
    "file-like": ":term:`file-like <file-like object>`",
    # special terms
    # "same type as caller": "*same type as caller*",  # does not work, yet
    # "same type as values": "*same type as values*",  # does not work, yet
    # stdlib type aliases
    "MutableMapping": "~collections.abc.MutableMapping",
    "sys.stdout": ":obj:`sys.stdout`",
    "timedelta": "~datetime.timedelta",
    "string": ":class:`string <str>`",
    # numpy terms
    "array_like": ":term:`array_like`",
    "array-like": ":term:`array-like <array_like>`",
    "scalar": ":term:`scalar`",
    "array": ":term:`array`",
    "hashable": ":term:`hashable <name>`",
    # matplotlib terms
    "color-like": ":py:func:`color-like <matplotlib.colors.is_color_like>`",
    "matplotlib colormap name": ":doc:`matplotlib colormap name <matplotlib:gallery/color/colormap_reference>`",
    "matplotlib axes object": ":py:class:`matplotlib axes object <matplotlib.axes.Axes>`",
    "colormap": ":py:class:`colormap <matplotlib.colors.Colormap>`",
    # xarray terms
    "dim name": ":term:`dimension name <name>`",
    "var name": ":term:`variable name <name>`",
    # objects without namespace: xarray
    "DataArray": "~xarray.DataArray",
    "Dataset": "~xarray.Dataset",
    "Variable": "~xarray.Variable",
    "DataTree": "~xarray.DataTree",
    "DatasetGroupBy": "~xarray.core.groupby.DatasetGroupBy",
    "DataArrayGroupBy": "~xarray.core.groupby.DataArrayGroupBy",
    "Grouper": "~xarray.groupers.Grouper",
    "Resampler": "~xarray.groupers.Resampler",
    # objects without namespace: numpy
    "ndarray": "~numpy.ndarray",
    "MaskedArray": "~numpy.ma.MaskedArray",
    "dtype": "~numpy.dtype",
    "ComplexWarning": "~numpy.ComplexWarning",
    # objects without namespace: pandas
    "Index": "~pandas.Index",
    "MultiIndex": "~pandas.MultiIndex",
    "CategoricalIndex": "~pandas.CategoricalIndex",
    "TimedeltaIndex": "~pandas.TimedeltaIndex",
    "DatetimeIndex": "~pandas.DatetimeIndex",
    "IntervalIndex": "~pandas.IntervalIndex",
    "Series": "~pandas.Series",
    "DataFrame": "~pandas.DataFrame",
    "Categorical": "~pandas.Categorical",
    "Path": "~~pathlib.Path",
    # objects with abbreviated namespace (from pandas)
    "pd.Index": "~pandas.Index",
    "pd.NaT": "~pandas.NaT",
}
autodoc_type_aliases = {
    **napoleon_type_aliases,
    # Show type aliases of annotations by their name instead of their value, and
    # link them. Only works for annotations that are strings, i.e. in modules with
    # ``from __future__ import annotations``.
    "ArrayLike": "~numpy.typing.ArrayLike",
    "Axes": "~matplotlib.axes.Axes",
    "Colormap": "~matplotlib.colors.Colormap",
    "Normalize": "~matplotlib.colors.Normalize",
    "Dims": "~xarray.typing.Dims",
}

# Modules whose docstrings don't repeat the types of the parameters and return
# values, which are taken from the type hints instead.
typehint_modules = (
    "xarray.computation.rolling",
    "xarray.computation.weighted",
)

# jupyterlite try_examples config
global_enable_try_examples = True
try_examples_global_button_text = "Try it in your browser!"
try_examples_global_warning_text = "Interactive examples are experimental and may not always work as expected."

try_examples_preamble = """
import numpy as np
import pandas as pd
import xarray as xr

np.random.seed(0)
""".strip()

jupyterlite_silence = True
jupyterlite_bind_ipynb_suffix = False

jupyterlite_content_dir = "_build/contents"

# mermaid config
mermaid_version = "11.6.0"

# sphinx-llm config
# the markdown builder used for llms.txt can't render these nodes; they are omitted
# from the generated markdown, so don't turn the warnings into build errors
llms_txt_suppress_unknown_node_warnings = [
    "abbreviation",
    "classifier",
    "desc_optional",
    "label",
    "mermaid",
    "PassthroughTextElement",
]
# build the markdown after the html: running both builds at the same time lets their
# notebook kernels race for the same ports ("ZMQError: Address already in use").
# See https://github.com/NVIDIA/sphinx-llm/issues/159
llms_txt_build_parallel = False

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates", sphinx_autosummary_accessors.templates_path]

# The starting document.
root_doc = "index"

remove_from_toctrees = ["generated/*"]
# The language for content autogenerated by Sphinx.
language = "en"

# General information about the project.
project = "xarray"
copyright = f"2014-{datetime.datetime.now().year}, xarray Developers"

version = xarray.__version__

# There are two options for replacing |today|: either, you set today to some
# non-false value, then it is used:
# today = ''
# Else, today_fmt is used as the format for a strftime call.
today_fmt = "%Y-%m-%d"

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
exclude_patterns = ["_build", "debug.ipynb", "**.ipynb_checkpoints", "README.md"]


# The name of the Pygments (syntax highlighting) style to use.
pygments_style = "sphinx"


# -- Options for HTML output ----------------------------------------------
# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
html_theme = "pydata_sphinx_theme"
html_title = ""

html_context = {
    "github_user": "pydata",
    "github_repo": "xarray",
    "github_version": "main",
    "doc_path": "doc",
}

# https://pydata-sphinx-theme.readthedocs.io/en/stable/user_guide/layout.html#references
html_theme_options = {
    #"announcement":"🍾 <a href='https://github.com/pydata/xarray/discussions/8462'>Xarray is now 10 years old!</a> 🎉",
    "logo": {"image_dark": "https://docs.xarray.dev/en/stable/_static/logos/Xarray_Logo_FullColor_InverseRGB_Final.svg"},
    "github_url":"https://github.com/pydata/xarray",
    "show_version_warning_banner":True,
    "use_edit_page_button":True,
    "header_links_before_dropdown": 8,
    "navbar_align": "left",
    "footer_center":["last-updated"],
    "announcement": "Xarray now has a home in the <a href='https://ossci.zulipchat.com/'>OSSci Zulip</a>! Chat here with other devs, users, and our friends at Zarr.", # TODO: Remove a couple months'ish after 21 March 2026
    # Instead of adding these to the header bar they are linked in 'getting help' and 'contributing'
    # "icon_links": [
    # {
    #     "name": "Discord",
    #     "url": "https://discord.com/invite/wEKPCt4PDu",
    #     "icon": "fa-brands fa-discord",
    # },
    # {
    #     "name": "X",
    #     "url": "https://x.com/xarray_dev",
    #     "icon": "fa-brands fa-x-twitter",
    # },
    # {
    #     "name": "Bluesky",
    #     "url": "https://bsky.app/profile/xarray.bsky.social",
    #     "icon": "fa-brands fa-bluesky",
    # },
    # ]
}
# pydata_sphinx_theme use_edit_page_button with github link seems better
html_show_sourcelink = False

# The name of an image file (relative to this directory) to place at the top
# of the sidebar.
html_logo = "_static/logos/Xarray_Logo_RGB_Final.svg"

# The name of an image file (within the static path) to use as favicon of the
# docs.  This file should be a Windows icon file (.ico) being 16x16 or 32x32
# pixels large.
html_favicon = "_static/logos/Xarray_Icon_Final.svg"

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]
html_css_files = ["style.css"]

linkcheck_exclude_documents = [
    r'whats-new.*', # Allow broken links in old release notes
]


# configuration for sphinxext.opengraph
ogp_site_url = "https://docs.xarray.dev/en/latest/"
ogp_image = "https://docs.xarray.dev/en/stable/_static/logos/Xarray_Logo_RGB_Final.png"
ogp_custom_meta_tags = (
    '<meta name="twitter:card" content="summary_large_image" />',
    '<meta property="twitter:site" content="@xarray_dev" />',
    '<meta name="image" property="og:image" content="https://docs.xarray.dev/en/stable/_static/logos/Xarray_Logo_RGB_Final.png" />',
)

# Redirects for pages that were moved to new locations
rediraffe_redirects = {
    "terminology.rst": "user-guide/terminology.rst",
    "data-structures.rst": "user-guide/data-structures.rst",
    "indexing.rst": "user-guide/indexing.rst",
    "interpolation.rst": "user-guide/interpolation.rst",
    "computation.rst": "user-guide/computation.rst",
    "groupby.rst": "user-guide/groupby.rst",
    "reshaping.rst": "user-guide/reshaping.rst",
    "combining.rst": "user-guide/combining.rst",
    "time-series.rst": "user-guide/time-series.rst",
    "weather-climate.rst": "user-guide/weather-climate.rst",
    "pandas.rst": "user-guide/pandas.rst",
    "io.rst": "user-guide/io.rst",
    "dask.rst": "user-guide/dask.rst",
    "plotting.rst": "user-guide/plotting.rst",
    "duckarrays.rst": "user-guide/duckarrays.rst",
    "related-projects.rst": "user-guide/ecosystem.rst",
    "faq.rst": "get-help/faq.rst",
    "getting-started-guide/faq.rst": "get-help/faq.rst",
    "help-diagram.rst": "get-help/help-diagram.rst",
    "howdoi.rst": "get-help/howdoi.rst",
    "ecosystem.rst": "user-guide/ecosystem.rst",
    "tutorials-and-videos.rst": "getting-started-guide/tutorials-and-videos.rst",
    "quickstart.rst": "getting-started-guide/quick-overview.rst",
    "examples/quick-overview.rst": "getting-started-guide/quick-overview.rst",
    "why-xray.rst": "getting-started-guide/why-xarray.rst",
    "whats_new.rst": "whats-new.rst",
    "examples.rst": "gallery.rst",
    "internals.rst": "internals/index.rst",
    "internals/variable-objects.rst": "internals/internal-design.rst",
    "why-xarray.rst": "getting-started-guide/why-xarray.rst",
    "installing.rst": "getting-started-guide/installing.rst",
    "quick-overview.rst": "getting-started-guide/quick-overview.rst",
    "contributing.rst": "contribute/contributing.rst",
    "developers-meeting.rst": "contribute/developers-meeting.rst",
    "examples/apply_ufunc_vectorize_1d.ipynb": "gallery.rst",
}

# If not '', a 'Last updated on:' timestamp is inserted at every page bottom,
# using the given strftime format.
html_last_updated_fmt = today_fmt

# Output file base name for HTML help builder.
htmlhelp_basename = "xarraydoc"


# Example configuration for intersphinx: refer to the Python standard library.
intersphinx_mapping = {
    "cftime": ("https://unidata.github.io/cftime", None),
    "cubed": ("https://cubed-dev.github.io/cubed/", None),
    "dask": ("https://docs.dask.org/en/latest", None),
    "flox": ("https://flox.readthedocs.io/en/latest/", None),
    "hypothesis": ("https://hypothesis.readthedocs.io/en/latest/", None),
    "iris": ("https://scitools-iris.readthedocs.io/en/latest", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "numba": ("https://numba.readthedocs.io/en/stable/", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "pandas": ("https://pandas.pydata.org/pandas-docs/stable", None),
    "python": (
        "https://docs.python.org/3/",
        (
            None,
            # fallback to the latest archived inventory if docs.python.org is down
            "https://web.archive.org/web/https://docs.python.org/3/objects.inv",
        ),
    ),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
    "sparse": ("https://sparse.pydata.org/en/latest/", None),
    "xarray-tutorial": ("https://tutorial.xarray.dev/", None),
    "zarr": ("https://zarr.readthedocs.io/en/stable/", None),
    "xarray-lmfit": ("https://xarray-lmfit.readthedocs.io/stable", None),
}

# Resolve the git ref once at import time, not per-object.
tag = subprocess.getoutput("git describe --tags --exact-match HEAD")
source_ref = tag if tag.startswith("v") else "main"


# based on numpy doc/source/conf.py
def linkcode_resolve(domain, info):
    """
    Determine the URL corresponding to Python object
    """
    if domain != "py":
        return None

    modname = info["module"]
    fullname = info["fullname"]

    submod = sys.modules.get(modname)
    if submod is None:
        return None

    obj = submod
    for part in fullname.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            return None

    try:
        fn = inspect.getsourcefile(inspect.unwrap(obj))
    except TypeError:
        fn = None
    if not fn:
        return None

    try:
        source, lineno = inspect.getsourcelines(obj)
    except OSError:
        lineno = None

    if lineno:
        linespec = f"#L{lineno}-L{lineno + len(source) - 1}"
    else:
        linespec = ""

    fn = os.path.relpath(fn, start=os.path.dirname(xarray.__file__))

    return f"https://github.com/pydata/xarray/blob/{source_ref}/xarray/{fn}{linespec}"


def html_page_context(app, pagename, templatename, context, doctree):
    # Disable edit button for docstring generated pages
    if "generated" in pagename:
        context["theme_use_edit_page_button"] = False


def update_gallery(app: Sphinx):
    """Update the gallery page."""

    LOGGER.info("Updating gallery page...")

    gallery = yaml.safe_load(pathlib.Path(app.srcdir, "gallery.yml").read_bytes())

    for key in gallery:
        items = [
            f"""
         .. grid-item-card::
            :text-align: center
            :link: {item['path']}

            .. image:: {item['thumbnail']}
                :alt: {item['title']}

            .. card-footer::

                {item['title']}
            """
            for item in gallery[key]
        ]

        items_md = indent(dedent("\n".join(items)), prefix="    ")
        markdown = f"""
.. grid:: 1 2 2 2
    :gutter: 2

    {items_md}
    """
        pathlib.Path(app.srcdir, f"{key}-gallery.txt").write_text(markdown)
        LOGGER.info(f"{key} gallery page updated.")
    LOGGER.info("Gallery page updated.")


def update_videos(app: Sphinx):
    """Update the videos page."""

    LOGGER.info("Updating videos page...")

    videos = yaml.safe_load(pathlib.Path(app.srcdir, "videos.yml").read_bytes())

    items = []
    for video in videos:
        authors = " | ".join(video["authors"])
        item = f"""
.. grid-item-card:: {" ".join(video["title"].split())}
    :text-align: center

    .. raw:: html

        {video['src']}

    .. card-footer::

        {authors}
        """
        items.append(item)

    items_md = indent(dedent("\n".join(items)), prefix="    ")
    markdown = f"""
.. grid:: 1 2 2 2
    :gutter: 2

    {items_md}
    """
    pathlib.Path(app.srcdir, "videos-gallery.txt").write_text(markdown)
    LOGGER.info("Videos page updated.")


def check_intersphinx_inventories(app: Sphinx) -> None:
    """Abort the build early if an intersphinx inventory could not be loaded.

    The missing references would otherwise only fail the build (warnings are
    errors) after it ran completely, which takes a long time.
    """
    loaded = app.env.intersphinx_named_inventory  # type: ignore[attr-defined]
    missing = sorted(set(app.config.intersphinx_mapping) - set(loaded))
    if missing:
        LOGGER.error(
            "Could not load the intersphinx inventories of %s, see the warnings "
            "above. Aborting the build, try again later if the server is unavailable.",
            ", ".join(missing),
        )
        sys.exit(1)


def _qualified_name(obj) -> str | None:
    module = getattr(obj, "__module__", None)
    qualname = getattr(obj, "__qualname__", None)
    if not module or not qualname or "<locals>" in qualname:
        return None
    return f"{module}.{qualname}"


class _CanonicalMemberMixin:
    """Add ``:canonical:`` to class members, like autodoc does for classes.

    This adds hidden inventory aliases at the definition path (e.g.
    ``xarray.core.dataarray.DataArray.sel``), which sphinx-codeautolink looks up.
    """

    def get_member_canonical(self) -> str | None:
        raise NotImplementedError

    def add_directive_header(self, sig: str) -> None:
        super().add_directive_header(sig)
        canonical = self.get_member_canonical()
        if (
            canonical
            and canonical != self.fullname
            # skip members inherited from other packages, e.g. pandas.Index
            and canonical.split(".")[0] == self.fullname.split(".")[0]
            # one alias per name: the same object can be documented on several classes
            and canonical not in self.env.domains["py"].objects
        ):
            self.add_line(f"   :canonical: {canonical}", self.get_sourcename())


class _NoOverloadsMixin:
    """Show only the signature of the implementation of overloaded functions.

    Sphinx shows the signatures of all overloads with their type hints, unless
    ``autodoc_typehints = "none"``. The type hints are in the description instead.
    """

    def format_signature(self, **kwargs: Any) -> str:
        if self.analyzer is not None:
            self.analyzer.overloads.pop(".".join(self.objpath), None)
        return super().format_signature(**kwargs)


class NoOverloadsFunctionDocumenter(_NoOverloadsMixin, FunctionDocumenter):
    pass


class NoOverloadsClassDocumenter(ClassDocumenter):
    """Show only the signature of the implementation of overloaded constructors."""

    def get_overloaded_signatures(self) -> list[Any]:
        return []


class CanonicalMethodDocumenter(
    _NoOverloadsMixin, _CanonicalMemberMixin, MethodDocumenter
):
    def get_member_canonical(self) -> str | None:
        return _qualified_name(self.object)


class _HeaderTypeMixin:
    """Type in the header of attributes and properties.

    It is only shown in ``typehint_modules``, as before for the others, with the
    type variables replaced, e.g. ``DataArray`` instead of ``T_Xarray``.
    """

    def add_directive_header(self, sig: str) -> None:
        start = len(self.directive.result)
        super().add_directive_header(sig)
        show = _in_typehint_module(self.fullname)
        result = self.directive.result
        for i in reversed(range(start, len(result))):
            prefix, sep, annotation = result[i].partition(":type: ")
            if not sep or prefix.strip():
                continue
            if show:
                annotation = _resolve_type_variables(annotation, self.parent)
                result[i] = f"{prefix}:type: {annotation}"
            else:
                result.pop(i)


class CanonicalPropertyDocumenter(
    _HeaderTypeMixin, _CanonicalMemberMixin, PropertyDocumenter
):
    def get_member_canonical(self) -> str | None:
        return _qualified_name(self._get_property_getter())


class CanonicalAttributeDocumenter(
    _HeaderTypeMixin, _CanonicalMemberMixin, AttributeDocumenter
):
    def get_member_canonical(self) -> str | None:
        # attributes have no __qualname__: use the class that defines them
        name = self.objpath[-1]
        for cls in inspect.getmro(self.parent) if inspect.isclass(self.parent) else ():
            if name in vars(cls) or name in getattr(cls, "__annotations__", {}):
                cls_name = _qualified_name(cls)
                return f"{cls_name}.{name}" if cls_name else None
        return None


_ALIAS_PREFIXES = {"xr.": "xarray.", "np.": "numpy.", "pd.": "pandas."}


def _reference_candidates(target: str) -> list[str]:
    """Alternative spellings of a reference target, in the order to try them.

    Names in docstrings are resolved relative to the module of the documented
    object, so e.g. ``DataArray.mean`` in the "See Also" section of
    ``xarray.core.groupby.DataArrayGroupBy.mean`` is not found.
    """
    for alias, module in _ALIAS_PREFIXES.items():
        if target.startswith(alias):
            target = module + target.removeprefix(alias)
    candidates = [target]
    if not target.startswith(("xarray.", "numpy.", "pandas.")):
        candidates.append(f"xarray.{target}")
    # private paths of public objects, e.g. xarray.core.dataarray.DataArray
    parts = target.split(".")
    if parts[0] == "xarray" and len(parts) > 2:
        public = f"xarray.{parts[-1]}"
        obj = pydoc.locate(target)
        if obj is not None and obj is pydoc.locate(public):
            candidates.append(public)
    return candidates


def resolve_relative_reference(
    app: Sphinx, env: BuildEnvironment, node: pending_xref, contnode: nodes.TextElement
) -> nodes.reference | None:
    """Resolve python references that sphinx can't find with their spelling."""
    if node.get("refdomain") != "py":
        return None
    target = node["reftarget"]
    candidates = _reference_candidates(target)
    if node["reftype"] == "obj":
        candidates.remove(target)
    py_domain = env.get_domain("py")
    for candidate in candidates:
        # also match e.g. numpy ufuncs, which are documented as data, with :func:
        resolved = py_domain.resolve_xref(
            env, node["refdoc"], app.builder, "obj", candidate, node, contnode
        )
        if resolved is not None:
            return resolved
        new_node = node.deepcopy()
        new_node["reftarget"] = candidate
        new_node["reftype"] = "obj"
        resolved = intersphinx.missing_reference(app, env, new_node, contnode)
        if resolved is not None:
            return resolved
    return None


def _is_external_accessor(target: str) -> bool:
    """Whether ``target`` is an accessor of another package.

    They are declared in ``xarray.accessors`` for type checkers, so the class
    pages list them, but they are documented by their packages.
    """
    owner_name, _, name = target.rpartition(".")
    owner = pydoc.locate(owner_name)
    return inspect.isclass(owner) and any(
        cls.__module__ == "xarray.accessors" and name in inspect.get_annotations(cls)
        for cls in inspect.getmro(owner)
    )


def _is_defined_outside_xarray(name: str) -> bool:
    """Whether the object documented as ``name`` comes from another package.

    E.g. the methods ``CFTimeIndex`` inherits from ``pandas.Index`` or the
    ufuncs that copy the numpy docstrings.
    """
    if not name.startswith("xarray.") or name.startswith("xarray.ufuncs."):
        return True
    obj = pydoc.locate(name)
    obj = getattr(obj, "fget", obj)
    module = getattr(obj, "__module__", None)
    return isinstance(module, str) and not module.startswith("xarray")


def warn_missing_reference(app: Sphinx, domain: Domain, node: pending_xref) -> bool | None:
    """Don't warn about some of the references that can't be resolved.

    Returns True to silence the warning and None to emit it.
    """
    source, _ = get_source_line(node)
    documented = None
    if source and "docstring of " in source:
        documented = source.split("docstring of ", 1)[1].split(":", 1)[0]
    elif source and "/generated/" in source:
        # the types in the description of autosummary pages
        documented = pathlib.Path(source.split(":", 1)[0]).stem
    if documented:
        if _is_defined_outside_xarray(documented):
            return True
        # types in docstrings, which are only checked in the modules that take
        # them from the type hints
        if node.get("reftype") == "class" and not _in_typehint_module(documented):
            return True
    target = node.get("reftarget", "")
    if _is_external_accessor(target):
        return True
    # members inherited from pandas, which the class pages list (e.g. the
    # CFTimeIndex members, which depend on the pandas version)
    if (
        target.startswith("xarray.")
        and not target.startswith("xarray.ufuncs.")
        and _is_defined_outside_xarray(target)
    ):
        return True
    return None


def use_docstring_of_generic_class(
    app: Sphinx,
    what: str,
    name: str,
    obj: Any,
    options: dict[str, Any],
    lines: list[str],
) -> None:
    """Document subscripted generics like ``StringAccessor["DataArray"]`` (which
    ``DataArray.str`` returns on the class) with the docstring of the class
    instead of the one of typing's generic alias."""
    origin = get_origin(obj)
    if isinstance(origin, type) and origin.__module__.startswith("xarray."):
        lines[:] = prepare_docstring(origin.__doc__ or "")


def _public_name(arg: Any) -> str:
    """Name to link a type argument of a generic base class with."""
    if isinstance(arg, ForwardRef):
        arg = arg.__forward_arg__
    name = arg if isinstance(arg, str) else getattr(arg, "__qualname__", repr(arg))
    return f"~xarray.{name}" if hasattr(xarray, name) else name


def _type_var_replacement(match: re.Match) -> str:
    """Show a type variable by its bound or constraints."""
    obj = pydoc.locate(match.group(1))
    if not isinstance(obj, TypeVar):
        return match.group(0)
    if obj.__bound__ is not None:
        return _public_name(obj.__bound__)
    if obj.__constraints__:
        return " | ".join(_public_name(c) for c in obj.__constraints__)
    return match.group(0)


def _resolve_type_variables(annotation: str, cls: Any) -> str:
    """Replace the type variables in the stringified ``annotation``.

    Type parameters of the generic base classes of ``cls`` become the types that
    ``cls`` fills in, e.g. ``T_Xarray`` becomes ``DataArray`` for
    ``DataArrayWeighted(Weighted["DataArray"])``. Other type variables are shown
    by their bound or constraints.
    """
    if isinstance(cls, type):
        for klass in cls.__mro__:
            for base in getattr(klass, "__orig_bases__", ()):
                params = getattr(get_origin(base), "__type_params__", ())
                for param, arg in zip(params, get_args(base), strict=False):
                    annotation = re.sub(
                        rf"~?[\w.]*\b{param.__name__}\b", _public_name(arg), annotation
                    )
    return re.sub(r"~?((?:\w+\.)+\w+)", _type_var_replacement, annotation)


def resolve_type_parameters(
    app: Sphinx,
    what: str,
    name: str,
    obj: Any,
    options: dict[str, Any],
    signature: str | None,
    return_annotation: str | None,
) -> None:
    """Prepare the type hints that sphinx adds to the description.

    Only the modules in ``typehint_modules`` use them, the others still have the
    types in their docstrings. Type variables are replaced by the types they stand
    for.
    """
    annotations = app.env.current_document.autodoc_annotations.get(name)
    if not annotations:
        return
    if not _in_typehint_module(name):
        annotations.clear()
        return
    cls = obj if isinstance(obj, type) else pydoc.locate(name.rpartition(".")[0])
    for key, value in annotations.items():
        annotations[key] = _resolve_type_variables(value, cls)


def _in_typehint_module(name: str) -> bool:
    """Whether the documented object ``name`` takes its types from the type hints."""
    obj = pydoc.locate(name)
    obj = getattr(obj, "fget", obj)
    module = getattr(obj, "__module__", None)
    if not isinstance(module, str) or isinstance(obj, (str, int, float)):
        module = name
    return any(
        module == mod or module.startswith(f"{mod}.") for mod in typehint_modules
    )


def prepare_typehint_docstring(
    app: Sphinx,
    what: str,
    name: str,
    obj: Any,
    options: dict[str, Any],
    lines: list[str],
) -> None:
    """Prepare the docstrings of the modules that take their types from type hints.

    Napoleon has to produce ``:param:`` and ``:returns:`` fields for them, which
    sphinx adds the type hints to. The other modules keep their formatting.

    Their return values are documented by name only. numpydoc reads a single word
    in the Returns section as the type, so replace it by ``:``, which napoleon reads
    as a value without type.
    """
    typehints = _in_typehint_module(name)
    app.config.napoleon_use_param = typehints
    app.config.napoleon_use_rtype = typehints
    if not typehints:
        return
    in_returns = False
    for i, line in enumerate(lines):
        is_header = i + 1 < len(lines) and set(lines[i + 1].strip()) == {"-"}
        if is_header:
            in_returns = line.strip() in ("Returns", "Yields")
        elif in_returns and re.fullmatch(r"\w+", line):
            lines[i] = ":"


def check_typehint_docstring(
    app: Sphinx,
    what: str,
    name: str,
    obj: Any,
    options: dict[str, Any],
    lines: list[str],
) -> None:
    """Check the docstrings of the modules that take their types from type hints.

    Parameters of the signature need a type hint and no type in the docstring.
    Only keyword arguments that are passed on via ``**kwargs`` have their type in
    the docstring, as there is no type hint for them.
    """
    if not _in_typehint_module(name) or not callable(obj):
        return
    try:
        parameters = inspect.signature(obj).parameters
    except (TypeError, ValueError):
        return
    for line in lines:
        if line.startswith(":rtype:"):
            LOGGER.warning("%s: return type in the docstring, use a type hint", name)
        elif match := re.match(r":type ([^:]+):", line):
            if match.group(1).lstrip("*") in parameters:
                LOGGER.warning(
                    "%s: type of %s in the docstring, use a type hint",
                    name,
                    match.group(1),
                )
        elif match := re.match(r":param ([^:]+):", line):
            for param_name in match.group(1).split(","):
                param = parameters.get(param_name.strip().lstrip("*"))
                if param is not None and param.annotation is param.empty:
                    LOGGER.warning(
                        "%s: parameter %s has no type hint", name, param_name.strip()
                    )


def exact_type_references(app: Sphinx, doctree: nodes.document) -> None:
    """Resolve unqualified types in the descriptions of parameters exactly.

    Sphinx searches them fuzzily, so ``tuple`` would also match attributes like
    ``OuterIndexer.tuple`` instead of the builtin.
    """
    for node in doctree.findall(pending_xref):
        if (
            node.get("refdomain") == "py"
            and node.get("reftype") == "class"
            and node.get("refspecific")
            and "." not in node.get("reftarget", "")
        ):
            node["refspecific"] = False


def setup(app: Sphinx) -> None:
    # before napoleon converts the docstring (priority 500)
    app.connect(
        "autodoc-process-docstring", use_docstring_of_generic_class, priority=100
    )
    app.connect("autodoc-process-docstring", prepare_typehint_docstring, priority=110)
    # after napoleon converted the docstring
    app.connect("autodoc-process-docstring", check_typehint_docstring, priority=600)
    app.connect("doctree-read", exact_type_references)
    # after autodoc records the annotations (priority 500)
    app.connect("autodoc-process-signature", resolve_type_parameters, priority=600)
    app.connect("missing-reference", resolve_relative_reference)
    app.connect("warn-missing-reference", warn_missing_reference)
    app.connect("html-page-context", html_page_context)
    # run after sphinx.ext.intersphinx loaded the inventories (priority 500)
    app.connect("builder-inited", check_intersphinx_inventories, priority=900)
    app.connect("builder-inited", update_gallery)
    app.connect("builder-inited", update_videos)
    for documenter in (
        NoOverloadsClassDocumenter,
        NoOverloadsFunctionDocumenter,
        CanonicalMethodDocumenter,
        CanonicalPropertyDocumenter,
        CanonicalAttributeDocumenter,
    ):
        app.add_autodocumenter(documenter, override=True)
