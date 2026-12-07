"""ll-ml-triggerkit: trainable low-level ML trigger chains for Cherenkov cameras.

Import the package name is ``triggerkit`` (the distribution is ``ll-ml-triggerkit``). The heavy pieces (TensorFlow, ctapipe, sst1mpipe) are pulled in only
when you import the submodules that need them; importing ``triggerkit`` itself loads only protozfits (and the numpy, ``astropy.io.fits`` and protobuf it imports).

Importing ``triggerkit`` loads ``protozfits`` (a dependency of sst1mpipe) with ``RTLD_DEEPBIND``, see :func:`_load_protozfits`.
"""
import importlib
import os
import sys
import warnings

__version__ = "0.3.0"

#: the modules with compiled extensions that ``import protozfits`` imports (protozfits 2.13: its ``__init__``, ``anyarray`` and ``*_pb2`` modules)
_PROTOZFITS_IMPORTS = ("numpy", "astropy.io.fits", "google.protobuf.message", "google.protobuf.descriptor_pool", "google.protobuf.symbol_database",
                       "google.protobuf.internal.builder")


def _load_protozfits():
    """Load ``protozfits`` so that its bundled protobuf and abseil libraries use their own symbols.

    The TensorFlow wheel loads ``libtensorflow_framework.so.2`` with ``RTLD_GLOBAL`` (``tensorflow/python/pywrap_dlopen_global_flags.py``); that library exports protobuf
    and abseil symbols. ``protozfits`` bundles its own protobuf 25.4 (``protozfits.libs/libprotobuf-*.so``, renamed files, not renamed symbols): loaded after TensorFlow,
    2 667 of its symbols bind to TensorFlow's copies (``DescriptorPool::generated_pool``, ``FeatureSet`` ...) and TensorFlow then segfaults in its graph passes
    (``ExtensionSet::MutableMessage``). sst1mpipe imports protozfits (``SST1MEventSource``, also loaded by any ``ctapipe.io.EventSource(path)`` as a plugin), so the
    two meet in every process that converts and trains. ``RTLD_DEEPBIND`` makes protozfits' libraries resolve their symbols in themselves first, whatever the import
    order; loading it here, first, covers every import that comes after ``import triggerkit``. Nothing is done if protozfits is already imported or not installed.

    The modules protozfits imports (numpy, ``astropy.io.fits``, ``google.protobuf``: :data:`_PROTOZFITS_IMPORTS`) are imported before, with the normal flags, so that
    ``RTLD_DEEPBIND`` applies to protozfits' own libraries only (``rawzfits``, ``libZFitsIO``, ``libADHCore`` and its bundled protobuf / abseil).
    """
    if "protozfits" in sys.modules or not hasattr(os, "RTLD_DEEPBIND"):
        return
    for name in _PROTOZFITS_IMPORTS:
        try:
            importlib.import_module(name)
        except Exception:                 # reported by the import of protozfits below if it needs the module
            pass
    flags = sys.getdlopenflags()
    sys.setdlopenflags(flags | os.RTLD_DEEPBIND)
    try:
        import protozfits  # noqa: F401
    except ImportError:
        pass                              # not installed: nothing to protect
    except Exception as error:            # installed but broken: triggerkit must still import, the real files will fail when read
        warnings.warn(f"protozfits could not be imported ({type(error).__name__}: {error}): the real files cannot be read, and a later import of protozfits "
                      "after TensorFlow is not protected against the segfault (see triggerkit._load_protozfits)", RuntimeWarning, stacklevel=2)
    finally:
        sys.setdlopenflags(flags)


_load_protozfits()
