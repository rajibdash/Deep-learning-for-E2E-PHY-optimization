"""End-to-end learned physical layer: low-complexity autoencoder simulation, agents and MLOps.

Implements "Low Complexity Autoencoder based End-to-End Learning of Coded
Communications Systems" (Rajapaksha, Rajatheva, Latva-aho, arXiv:1911.08009).

Only NumPy is imported eagerly. TensorFlow/Keras is loaded on first use of
``e2e_phy.models.keras_model`` and ``e2e_phy.training``, so evaluation,
baselines, serving and monitoring run without it.
"""

__version__ = "0.1.0"
