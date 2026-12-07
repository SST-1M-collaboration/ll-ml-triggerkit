"""Automatic analysis of a real SST-1M acquisition where patch7 and the TDSCAN were on together: trigger rates, NSB, noise + physics fits, ROC curves, patch7 against TDSCAN.

Usage::

    triggerkit-night-report FILES_OR_FOLDER --aux SLOW_CONTROL_FOLDER --output OUT_FOLDER

One module per stage: :mod:`.source` (the only one that opens the raw files, through sst1mpipe), :mod:`.reader` (one pass per file: the cache, the slow control, the camera log, the NSB with sst1mpipe), :mod:`.period` (event times, thresholds, which
algorithms were on), :mod:`.rates` (the fits), :mod:`.figures`, :mod:`.report` (the command and the PDF). Nothing here imports TensorFlow.
"""
