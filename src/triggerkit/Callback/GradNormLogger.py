import keras
import numpy as np
from keras import ops


def _gradients(model, x_batch, y_batch):
    """The gradients of the model's loss on one batch with respect to its trainable variables, under the backend in use (``None`` for a variable the loss does
    not depend on). Keras has no backend-neutral gradient: each backend has its own way."""
    backend = keras.backend.backend()
    variables = model.trainable_variables

    def loss_of(x, y):
        y_pred = model(x, training=True)
        return model.compute_loss(x=x, y=y, y_pred=y_pred, training=True)

    if backend == "tensorflow":
        import tensorflow as tf

        with tf.GradientTape() as tape:
            loss = loss_of(x_batch, y_batch)
        return tape.gradient(loss, variables)
    if backend == "torch":
        model.zero_grad()
        loss_of(x_batch, y_batch).backward()
        gradients = [None if v.value.grad is None else v.value.grad.detach().clone() for v in variables]
        model.zero_grad()
        return gradients
    if backend == "jax":
        import jax

        others = [(v, v.value) for v in model.non_trainable_variables]

        def loss_for(values):
            with keras.StatelessScope(state_mapping=list(zip(variables, values)) + others):
                return loss_of(x_batch, y_batch)

        return jax.grad(loss_for)([v.value for v in variables])
    raise NotImplementedError(f"GradNormLogger has no gradient for the {backend} backend")


class GradNormLogger(keras.callbacks.Callback):
    """Print gradient-norm statistics on a few batches at the end of each epoch.

    ``sample_ds`` is any iterable of ``(inputs, targets)`` batches. Its iterator is created lazily at the first epoch end (and released in ``on_train_end``):
    building it in ``__init__`` started the dataset's background readers before training even began, in parallel with the training pipeline, and never
    stopped them. When ``sample_ds`` is exhausted it is simply restarted at the next epoch. The gradients are computed under the backend in use
    (TensorFlow, PyTorch or JAX).
    """

    def __init__(self, sample_ds, steps=2, verbose=1):
        super().__init__()
        self.verbose = int(verbose)   # 0 -> silent (like Keras' fit(verbose=0))
        self.sample_ds = sample_ds
        self.steps = steps  # small number to keep it cheap
        self._it = None

    def on_train_end(self, logs=None):
        self._it = None  # drop the iterator (and its prefetch/reader threads)

    def on_epoch_end(self, epoch, logs=None):
        if self._it is None:
            self._it = iter(self.sample_ds)
        norms = []
        for _ in range(self.steps):
            try:
                x_batch, y_batch = next(self._it)
            except StopIteration:
                self._it = None   # restart from the beginning next epoch
                break
            for gradient in _gradients(self.model, x_batch, y_batch):
                if gradient is not None:
                    norms.append(float(np.asarray(ops.convert_to_numpy(ops.sqrt(ops.sum(ops.square(gradient)))))))
        if norms and self.verbose:
            print(f"[grad] mean={np.mean(norms):.3f} std={np.std(norms):.3f} max={np.max(norms):.3f}")
