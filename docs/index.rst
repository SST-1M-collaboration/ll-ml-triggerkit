Welcome to ll-ml-triggerkit's documentation!
============================================

``ll-ml-triggerkit`` (import name ``triggerkit``) trains, evaluates and exports **low-level trigger chains** for the SST-1M telescope
(DigiCam camera): the FADC, the patch7 sum, the TDSCAN, and trainable models (hexagonal CNNs, quantized for the FPGA) that replace or follow them.
It also converts sim_telarray simulations and real SST-1M data to HDF5, merges simulated gammas into real noise, shows the events in a viewer and reports on a real acquisition.

Where to start
--------------

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - You want to
     - Read
   * - install the package, run the tests, build this documentation
     - :doc:`installation`
   * - know what the trigger chain is and how the package is laid out
     - :doc:`concepts`
   * - turn simtel files or real ``*.fits.fz`` files into HDF5
     - :doc:`conversion`
   * - put simulated gammas on real noise, as a file or when the batches are read
     - :doc:`merge`, :doc:`real_noise` (``RealNoise``: not validated yet, do not use for now)
   * - feed a training: files, labels, windows, targets
     - :doc:`dataset`
   * - draw synthetic gammas, protons, muons and NSB without sim_telarray
     - :doc:`synthetic` (protons and muons: known gaps)
   * - weight the showers by their photoelectrons, reject or catch a type of particle, follow a training
     - :doc:`training`
   * - train per FPGA board: the split of the camera, the n_pe window and the particles per board
     - :doc:`boards`
   * - measure a trigger (efficiency, rate, AUC) and compare several
     - :doc:`statistics`, :doc:`statistics_examples`, :doc:`report`
   * - report on a night where patch7 and the TDSCAN ran together
     - :doc:`night_report`
   * - look at the events of a simtel file
     - :doc:`viewer`
   * - start from a script that runs
     - :doc:`examples`

.. toctree::
   :maxdepth: 2
   :caption: Contents

   installation
   concepts
   conversion
   merge
   night_report
   real_noise
   dataset
   synthetic
   training
   boards
   statistics
   statistics_examples
   report
   statistics_checks
   viewer
   examples
   api
