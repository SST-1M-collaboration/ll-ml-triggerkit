Installation
============

Python 3.12 or 3.13 is required: the hexagonal mapping of the camera comes from ``dl1-data-handler``, which needs it. The tests run on 3.12 in CI.
The environment is described by ``pyproject.toml`` (Poetry). ``poetry.lock`` pins the versions the quantized models and their hls4ml export were
validated with (TensorFlow 2.20, Keras 3.12, HGQ2 0.1.9, keras-hexagdly 0.7.3, hls4ml 1.4.0; in C simulation).

.. code-block:: bash

   poetry install                    # core + tests (the exact locked versions), WITHOUT a Keras backend
   poetry install -E tensorflow      # + the Keras backend (or -E jax, or -E torch): needed by the chains, the dataset and the trainings
   poetry install -E tensorflow -E qat      # + keras-hexagdly, HGQ2 and hls4ml (fully quantized models and their export)
   poetry install -E tensorflow -E hexcnn   # + hex CNN bodies only (keras-hexagdly)
   poetry install -E viewer          # + pyqtgraph, PyQt5: the simtel viewer (triggerkit-viewer)

``pip`` works too (it ignores the lock, so the versions may differ): ``pip install -e '.[tensorflow]'`` or ``pip install -e '.[tensorflow,qat]'``.

Keras backend
-------------

triggerkit is written with ``keras.ops`` (Keras 3) and imports neither TensorFlow, PyTorch nor JAX. **No backend is installed by default**: install the one you
train with (the extras ``tensorflow``, ``torch``, ``jax``) and choose it with the environment variable ``KERAS_BACKEND`` (``tensorflow``, the default of Keras,
``jax`` or ``torch``), set before the first ``import keras``:

.. code-block:: bash

   KERAS_BACKEND=jax python my_training.py

Without a backend, the conversion (``triggerkit-convert``), the merge, the night report and the reading of statistics files still work; the chains,
``TriggerDataset`` and the trainings fail at ``import keras``.

* **TensorFlow**: the backend of the reference trainings, of the statistics and of the validated hls4ml exports.
* **JAX**: as fast as TensorFlow or faster. It computes in 32 bits by default: the fixed-point arithmetic (a stage with ``quantize_step``) needs
  ``jax.config.update("jax_enable_x64", True)`` and raises without it. A value changed on a loss object during a training (for instance the ``alpha`` of
  ``RateConstrainedBCE``) is not seen by the compiled training step.
* **PyTorch**: Keras runs it without compiling the model, a training is several times slower (5 to 12 times on the models of this package). A model saved
  with its optimizer under PyTorch is reloaded under another backend with ``load_model(path, compile=False)``.

A model saved under one backend is reloaded under another (``.keras`` and weights files; checked on a TDSCAN chain between the three backends, 2026-12).
The batches are numpy arrays under every backend (a ``keras.utils.PyDataset``): the shuffles, the NSB rolls and the rotations are drawn by numpy, the same
whatever the backend.

Coming from a TensorFlow-only version (before 2026-12)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The names did not change: ``TriggerDataset.train_val_datasets()``, ``watch_datasets()``, ``reader.dataset()``, ``iterate_batches()``, the stages, the losses
and the chain. What they return did: numpy batches instead of a ``tf.data.Dataset``. To keep the scripts running, the loaders accept the calls that were
used on a ``tf.data.Dataset``: ``.map(function, num_parallel_calls=...)``, ``.take(n)``, ``.prefetch(...)``, ``.cache()``, and the arrays of a batch have
``.numpy()``.

* **Staying under TensorFlow**: install the ``tensorflow`` extra. A script whose ``pack`` function, layers and losses are written with ``tf.`` keeps running.
  What is gone: the other methods of ``tf.data`` on what the dataset returns (``unbatch``, ``repeat``, ``shuffle``, ``filter``, ``concatenate``,
  ``element_spec``, ...), and the index tables of the layers (``TDSCAN.neigh_idx``, ...) are numpy arrays, not tensors. The random draws of the data
  (shuffle, NSB roll, rotations) are numpy's: a training does not give the same numbers as before, the statistics do (they draw nothing).
* **Moving to JAX or PyTorch**: besides the above, what the script itself computes must not be TensorFlow: the ``pack`` functions in numpy (they receive
  numpy arrays), the script's own layers and losses with ``keras.ops`` (``tf.reduce_sum`` -> ``ops.sum``, ``tf.keras`` -> ``keras``), and a layer that
  changes the batch size needs a ``compute_output_shape``. The example scripts of ``examples/`` are written this way.

The commands ``triggerkit-convert``, ``triggerkit-merge``, ``triggerkit-viewer`` and ``triggerkit-night-report`` are created when the package is installed. After an update
that adds one, install again (``pip install -e .``), or run the module: ``python -m triggerkit.tools.convert``,
``python -m triggerkit.tools.merge``, ``python -m triggerkit.viewer``, ``python -m triggerkit.realdata.report``.

sst1mpipe (``0.32.0b1``, on PyPI) is a core dependency: it reads the real files, and its camera matrices and trigger emulator are the numpy FADC, patch7 and TDSCAN of the package. It brings ctapipe 0.32 and protozfits; ``import triggerkit`` loads protozfits with ``RTLD_DEEPBIND``, otherwise TensorFlow imported before it segfaults (the TensorFlow backend).
The ``triggerkit-*`` commands of this documentation are those, typed with the package installed.

On a GPU machine with the TensorFlow backend, add its CUDA libraries inside the environment: ``pip install "tensorflow[and-cuda]==2.20.0"``.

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
convolutions) and is skipped without it. The CI installs only the package with the TensorFlow backend, eventio and pytest: it runs neither these tests nor the ones that need a data file
(the end-to-end conversions and merges), which have to be run by hand with the files.

Building this documentation
---------------------------

The API pages import triggerkit: install the package (``pip install -e .``) or give its sources with ``PYTHONPATH=src``, as the CI does, with the packages
the imported modules need.

.. code-block:: bash

   pip install -r docs/requirements.txt numpy h5py scipy matplotlib astropy hdf5plugin
   PYTHONPATH=src sphinx-build -b html docs docs/_build/html
