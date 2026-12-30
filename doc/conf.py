import datetime
import inspect
import pydoc
import os
import pathlib
import subprocess
import sys
from contextlib import suppress
from textwrap import dedent, indent
from typing import Any, get_origin
import packaging.version
import sphinx_autosummary_accessors
import yaml
from docutils import nodes
from docutils.utils import get_source_line
from myst_nb.core.render import MimeData, NbElementRenderer
from sphinx.addnodes import pending_xref
from sphinx.application import Sphinx
from sphinx.domains import Domain
from sphinx.environment import BuildEnvironment
from sphinx.ext import intersphinx
from sphinx.ext.autodoc import (
    AttributeDocumenter,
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
# show matplotlib figures with a dark mode version, see _dark_mode_figures.py
_dark_mode_figures = pathlib.Path(__file__).with_name("_dark_mode_figures.py")
os.environ["PYTHONSTARTUP"] = str(_dark_mode_figures)

_render_image = NbElementRenderer.render_image


def _render_image_with_classes(
    self: NbElementRenderer, data: MimeData
) -> list[nodes.Element]:
    """Also apply the ``classes`` of the output metadata, which myst-nb<=1.4.0 ignores.

    This can be removed once https://github.com/executablebooks/MyST-NB/pull/731 is
    released.
    """
    image_nodes = _render_image(self, data)
    classes = data.output_metadata.get(data.mime_type, {}).get("classes", "")
    for node in image_nodes:
        node["classes"] += classes.split()
    return image_nodes


NbElementRenderer.render_image = _render_image_with_classes  # type: ignore[method-assign]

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
autodoc_typehints = "none"

# Napoleon configuration
napoleon_google_docstring = False
napoleon_numpy_docstring = True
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
autodoc_type_aliases = napoleon_type_aliases  # Keep both in sync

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
    # show name-dark.ext instead of name.ext in dark mode, if it exists
    "dark_mode_image_suffix": "-dark",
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
    "scipy": (
        "https://docs.scipy.org/doc/scipy",
        # try again if the first request fails
        (None, "https://docs.scipy.org/doc/scipy/objects.inv"),
    ),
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


class CanonicalMethodDocumenter(_CanonicalMemberMixin, MethodDocumenter):
    def get_member_canonical(self) -> str | None:
        return _qualified_name(self.object)


class CanonicalPropertyDocumenter(_CanonicalMemberMixin, PropertyDocumenter):
    def get_member_canonical(self) -> str | None:
        return _qualified_name(self._get_property_getter())


class CanonicalAttributeDocumenter(_CanonicalMemberMixin, AttributeDocumenter):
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
    if source and "docstring of " in source:
        documented = source.split("docstring of ", 1)[1].split(":", 1)[0]
        if _is_defined_outside_xarray(documented):
            return True
        # types in the parameter and return sections, which are not checked yet
        if node.get("reftype") == "class":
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


def setup(app: Sphinx) -> None:
    # jupyterlite-sphinx clears its content directory on startup. Keep the
    # Markdown build from deleting the notebooks generated for HTML.
    if app.tags.has("sphinx_llm_markdown"):
        app.config.jupyterlite_content_dir = "_build/markdown-contents"

    # before napoleon converts the docstring (priority 500)
    app.connect(
        "autodoc-process-docstring", use_docstring_of_generic_class, priority=100
    )
    app.connect("missing-reference", resolve_relative_reference)
    app.connect("warn-missing-reference", warn_missing_reference)
    app.connect("html-page-context", html_page_context)
    # run after sphinx.ext.intersphinx loaded the inventories (priority 500)
    app.connect("builder-inited", check_intersphinx_inventories, priority=900)
    app.connect("builder-inited", update_gallery)
    app.connect("builder-inited", update_videos)
    for documenter in (
        CanonicalMethodDocumenter,
        CanonicalPropertyDocumenter,
        CanonicalAttributeDocumenter,
    ):
        app.add_autodocumenter(documenter, override=True)
