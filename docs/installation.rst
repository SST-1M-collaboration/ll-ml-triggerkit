Installation
============

Python 3.12 or 3.13 is required: the hexagonal mapping of the camera comes from ``dl1-data-handler``, which needs it. The tests run on 3.12 in CI.
The environment is described by ``pyproject.toml`` (Poetry). ``poetry.lock`` pins the versions the quantized models and their hls4ml export were
validated with (TensorFlow 2.20, Keras 3.12, HGQ2 0.1.9, hls4ml 1.3.0).

.. code-block:: bash

   poetry install                    # core + tests (the exact locked versions)
   poetry install -E qat             # + keras-hexagdly, HGQ2 and hls4ml (fully quantized models and their export)
   poetry install -E hexcnn          # + hex CNN bodies only (keras-hexagdly)
   poetry install -E viewer          # + pyqtgraph, PyQt5: the simtel viewer (triggerkit-viewer)

``pip`` works too (it ignores the lock, so the versions may differ): ``pip install -e .`` or ``pip install -e '.[qat]'``.

The commands ``triggerkit-convert``, ``triggerkit-merge``, ``triggerkit-viewer`` and ``triggerkit-night-report`` are created when the package is installed. After an update
that adds one, install again (``pip install -e .``), or run the module: ``python -m triggerkit.tools.convert``,
``python -m triggerkit.tools.merge``, ``python -m triggerkit.viewer``, ``python -m triggerkit.realdata.report``.

sst1mpipe (git tag ``v0.32.0a2``, not on PyPI) is a core dependency: it reads the real files, and its camera matrices and trigger emulator are the numpy FADC, patch7 and TDSCAN of the package. It brings ctapipe 0.32 and protozfits; ``import triggerkit`` loads protozfits with ``RTLD_DEEPBIND``, otherwise TensorFlow imported before it segfaults.
The ``triggerkit-*`` commands of this documentation are those, typed with the package installed.

On a GPU machine, add the CUDA libraries of TensorFlow inside the environment: ``pip install "tensorflow[and-cuda]==2.20.0"``.

.. code-block:: python

   import triggerkit
   from triggerkit.TriggerChain import TriggerChain

Tests
-----

.. code-block:: bash

   poetry run pytest      # several hundred tests, CPU only, several minutes (some spawn reader processes)

Some tests need a data file and are skipped without it: ``TRIGGERKIT_TEST_SIMTEL=FILE.simtel.gz`` (a simulation),
``TRIGGERKIT_TEST_FITS=FILE.fits.fz`` (a real file), ``TRIGGERKIT_TEST_HDF5`` (a production HDF5 made from that simtel file).
The window tests of the viewer (``tests/test_viewer_app.py``) need PyQt5 and pyqtgraph. ``tests/test_hexcnn_mask.py`` needs ``keras_hexagdly`` (the hexagonal
convolutions) and is skipped without it. The CI installs only the package, eventio and pytest: it runs neither these tests nor the ones that need a data file
(the end-to-end conversions and merges), which have to be run by hand with the files.

Building this documentation
---------------------------

The API pages import triggerkit: install the package (``pip install -e .``) or give its sources with ``PYTHONPATH=src``, as the CI does, with the packages
the imported modules need.

.. code-block:: bash

   pip install -r docs/requirements.txt numpy h5py scipy matplotlib astropy hdf5plugin
   PYTHONPATH=src sphinx-build -b html docs docs/_build/html
