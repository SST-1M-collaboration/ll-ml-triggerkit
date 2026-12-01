"""Wiring layers of the fully quantized (HGQ2) per-board hexagonal CNN.

The quantized network of ``examples/train_hexcnn_boards_npe.py --model hgq2`` has 1D temporal convolutions (one time series per cell) and 2D hexagonal ones. These two layers
move between the two views; they have no weight, they are a reshape, and the export to hls4ml rewrites that part of the network (``examples/export_hls_boards.py``).

* :class:`FoldCells`: ``(B, T, P, C) -> (B * P, T, C)``, every cell of the grid becomes its own time series.
* :class:`UnfoldCells`: ``(B * P, C) -> (B, P, C)``, the inverse once the time axis is gone.

Needs ``tensorflow``; the quantized layers themselves (``hgq``, ``keras_hexagdly``) are in the example. Importing this module is what lets Keras load a saved quantized model.
"""
from __future__ import annotations

import keras
import tensorflow as tf


@keras.utils.register_keras_serializable(package="triggerkit")
class FoldCells(keras.layers.Layer):
    """Wiring: ``(B, T, P, C) -> (B * P, T, C)``, every cell becomes its own time series."""

    def call(self, x):
        return tf.reshape(tf.transpose(x, [0, 2, 1, 3]), [-1, x.shape[1], x.shape[3]])


@keras.utils.register_keras_serializable(package="triggerkit")
class UnfoldCells(keras.layers.Layer):
    """Wiring: ``(B * P, C) -> (B, P, C)``, the inverse of :class:`FoldCells` once the time axis is gone."""

    def __init__(self, cells, **kwargs):
        super().__init__(**kwargs)
        self.cells = int(cells)

    def call(self, x):
        return tf.reshape(x, [-1, self.cells, x.shape[-1]])

    def get_config(self):
        return {**super().get_config(), "cells": self.cells}
