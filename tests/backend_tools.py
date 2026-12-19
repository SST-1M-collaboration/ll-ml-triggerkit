"""What the tests need from the Keras backend in use, written once for the three of them (TensorFlow, PyTorch, JAX): a tensor, the gradient of a scalar, and
batches of arrays (what ``tf.data.Dataset.from_tensor_slices(...).batch(n)`` gave)."""
import keras
import numpy as np
from keras import ops


def tensor(value, dtype=None):
    """A tensor of the backend (Python floats give float32 and Python integers int32, as ``tf.constant``)."""
    return ops.convert_to_tensor(value, dtype=dtype)


def to_numpy(value):
    return np.asarray(ops.convert_to_numpy(value))


def gradient(function, value):
    """The gradient of the scalar ``function(x)`` at ``x = value`` (a numpy array), as a numpy array of the shape of ``value``. Keras has no backend-neutral
    gradient: each backend has its own."""
    backend = keras.backend.backend()
    value = np.asarray(value)
    if backend == "tensorflow":
        import tensorflow as tf

        x = tf.Variable(value)
        with tf.GradientTape() as tape:
            y = function(x)
        return np.asarray(tape.gradient(y, x))
    if backend == "torch":
        import torch

        x = torch.tensor(value, requires_grad=True, device=keras.src.backend.torch.core.get_device())
        function(x).backward()
        return x.grad.detach().cpu().numpy()
    if backend == "jax":
        import jax

        return np.asarray(jax.grad(lambda x: ops.sum(function(x)))(jax.numpy.asarray(value)))
    raise NotImplementedError(backend)


def weight_gradients(function, variables):
    """The gradients of the scalar ``function()`` with respect to the Keras ``variables`` it reads, as numpy arrays (``None`` for a variable it does not
    depend on)."""
    backend = keras.backend.backend()
    variables = list(variables)
    if backend == "tensorflow":
        import tensorflow as tf

        with tf.GradientTape() as tape:
            y = function()
        return [None if g is None else np.asarray(g) for g in tape.gradient(y, [v.value for v in variables])]
    if backend == "torch":
        for v in variables:
            if v.value.grad is not None:
                v.value.grad = None
        function().backward()
        out = [None if v.value.grad is None else v.value.grad.detach().cpu().numpy().copy() for v in variables]
        for v in variables:
            v.value.grad = None
        return out
    if backend == "jax":
        import jax

        def of(values):
            with keras.StatelessScope(state_mapping=list(zip(variables, values))):
                return ops.sum(function())

        return [np.asarray(g) for g in jax.grad(of)([v.value for v in variables])]
    raise NotImplementedError(backend)


def batches_of(arrays, size):
    """``arrays`` (an array, or a tuple / dict of arrays, nested) cut in batches of ``size`` along the first axis: a list of numpy batches."""
    def length(a):
        if isinstance(a, dict):
            return length(next(iter(a.values())))
        if isinstance(a, (tuple, list)):
            return length(a[0])
        return len(a)

    def cut(a, rows):
        if isinstance(a, dict):
            return {key: cut(value, rows) for key, value in a.items()}
        if isinstance(a, (tuple, list)):
            return tuple(cut(value, rows) for value in a)
        return np.asarray(a)[rows]

    n = length(arrays)
    return [cut(arrays, slice(start, start + size)) for start in range(0, n, size)]
