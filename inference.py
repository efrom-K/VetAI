"""Inference-only Keras runner for the VetAI API."""
import os
import platform

import tensorflow as tf


def inference_mode():
    mode = os.environ.get("VETAI_INFERENCE", "auto").strip().lower()
    if mode == "auto":
        return "graph" if platform.system() == "Darwin" and platform.machine() == "arm64" else "legacy"
    if mode not in ("graph", "legacy"):
        raise ValueError("VETAI_INFERENCE must be auto, graph, or legacy")
    return mode


class InferenceRunner:
    """Reuse a single forward graph, without creating a Keras Dataset per request."""

    def __init__(self, model, mode=None):
        self.model = model
        self.mode = inference_mode() if mode is None else mode
        if self.mode not in ("graph", "legacy"):
            raise ValueError("inference runner mode must be graph or legacy")
        if self.mode == "graph":
            signature = [tf.TensorSpec([None, int(model.inputs[0].shape[-1])], model.inputs[0].dtype)]

            @tf.function(input_signature=signature, autograph=False)
            def forward(values):
                return model(values, training=False)

            self.forward = forward
            self.dtype = signature[0].dtype

    def scores(self, values, batch_size=None):
        if self.mode == "legacy":
            return self.model.predict(values, batch_size=batch_size, verbose=0)
        if hasattr(values, "tocsr"):
            # Preserve the existing Keras sparse-input path.
            return self.model.predict(values, batch_size=batch_size, verbose=0)
        inputs = tf.cast(tf.convert_to_tensor(values), self.dtype)
        if batch_size is not None and inputs.shape[0] > batch_size:
            return self.model.predict(values, batch_size=batch_size, verbose=0)
        return self.forward(inputs).numpy()
