import numpy as np
import keras
from keras import ops
from ctapipe.instrument import CameraGeometry
import astropy.units as u


@keras.utils.register_keras_serializable(package="Trigger")
class TemporalMovingAverage(keras.layers.Layer):
    """
    Temporal moving-average over the waveform axis.

    - Operates independently on each pixel (and channel).
    - Keeps the spatial layout intact; only smooths along time.
    - Output geometry is identical to the input geometry.
    """

    def __init__(self, input_geometry: CameraGeometry, window_size: int = 3, **kwargs):
        super().__init__(**kwargs)
        if window_size <= 0:
            raise ValueError("window_size must be a positive integer")
        self.window_size = int(window_size)
        self.input_geometry = input_geometry
        self.output_geometry = input_geometry
        # Kernel is built once input channel count is known.
        self._kernel = None

    def stage_name(self):
        return f"moving_average{self.window_size}"

    def stage_type(self):
        return "moving_average"

    def get_params(self):
        return {"window_size": self.window_size}

    def get_stages(self):
        return (self.stage_type(), self.get_params())

    def build(self, input_shape):
        # input_shape: (B, N, T) or (B, N, T, C)
        if len(input_shape) not in (3, 4):
            raise ValueError("TemporalMovingAverage expects rank 3 or 4 inputs")

        self._dtype_name = keras.backend.standardize_dtype(self.compute_dtype or keras.backend.floatx())
        # Channels are folded into the batch in call(), so one shared
        # [time, 1, 1] kernel averages every channel independently.
        kernel = np.ones((self.window_size, 1, 1), dtype=self._dtype_name)
        kernel /= float(self.window_size)
        self._kernel = kernel                                  # numpy: turned into a tensor of the backend in call (keras.ops only)
        super().build(input_shape)

    def call(self, inputs):
        x = inputs
        rank = len(x.shape)
        if rank == 3:
            x = ops.expand_dims(x, -1)  # (B, N, T, 1)
        elif rank != 4:
            raise ValueError("TemporalMovingAverage expects rank 3 or 4 inputs")

        x = ops.cast(x, self._dtype_name)

        # Collapse pixel axis into batch so we convolve only along time. The sizes that are known when the model is built are used as they are; the batch is "-1".
        n, t, c = (x.shape[i] if x.shape[i] is not None else ops.shape(x)[i] for i in (1, 2, 3))
        # (B,N,T,C) -> (B,N,C,T) -> (B*N*C, T, 1): each channel is smoothed on
        # its own (a [w, C, 1] kernel would SUM the channels into one).
        x_flat = ops.reshape(ops.transpose(x, (0, 1, 3, 2)), (-1, t, 1))

        y_flat = ops.conv(x_flat, ops.convert_to_tensor(self._kernel), strides=1, padding="same", data_format="channels_last")  # (B*N*C, T, 1)

        y = ops.transpose(ops.reshape(y_flat, (-1, n, c, t)), (0, 1, 3, 2))  # (B, N, T, C)

        if rank == 3:
            return ops.squeeze(y, axis=-1)
        return y

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "window_size": self.window_size,
        })

        # Serialize geometry explicitly for reloads
        pix_x = self.input_geometry.pix_x.to_value(u.m).tolist()
        pix_y = self.input_geometry.pix_y.to_value(u.m).tolist()
        pix_area = self.input_geometry.pix_area.to_value(u.m**2).tolist()
        pix_id = self.input_geometry.pix_id.tolist()
        camera_name = self.input_geometry.name
        pix_type = self.input_geometry.pix_type.value
        cfg.update({
            "input_geometry": {
                "name": camera_name,
                "pix_id": pix_id,
                "pix_x": pix_x,
                "pix_y": pix_y,
                "pix_area": pix_area,
                "pix_type": pix_type,
            }
        })
        return cfg

    @classmethod
    def from_config(cls, config):
        input_geometry_dict = config.pop("input_geometry")
        input_geometry = CameraGeometry(
            name=input_geometry_dict["name"],
            pix_id=input_geometry_dict["pix_id"],
            pix_x=input_geometry_dict["pix_x"] * u.m,
            pix_y=input_geometry_dict["pix_y"] * u.m,
            pix_area=input_geometry_dict["pix_area"] * u.m**2,
            pix_type=input_geometry_dict["pix_type"],
        )
        return cls(input_geometry=input_geometry, **config)
