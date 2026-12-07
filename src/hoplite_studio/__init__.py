"""Perch Hoplite Studio: a GUI and annotation layer for Perch Hoplite agile modelling."""

import os as _os

# TensorFlow normally reserves almost ALL GPU memory the first time it uses
# the GPU. The server only needs a little for searches/training, and must
# leave room for embedding jobs (and other users on a shared VM). Must be set
# before TensorFlow is imported; an explicit setting by the user wins.
_os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH', 'true')

__version__ = '0.1.0'
