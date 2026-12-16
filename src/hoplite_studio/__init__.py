"""Perch Hoplite Studio: a GUI and annotation layer for Perch Hoplite agile modelling."""

import os as _os

# TensorFlow normally reserves almost ALL GPU memory the first time it uses
# the GPU. The server only needs a little for searches/training, and must
# leave room for embedding jobs (and other users on a shared VM). Must be set
# before TensorFlow is imported; an explicit setting by the user wins.
_os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH', 'true')

# Forbid TF32 (reduced-precision maths) in NVIDIA's libraries. Asking ONNX
# Runtime for full precision is not enough: on an RTX 3060 (cuDNN 9.29),
# BirdNET 3.0 batches of 24+ segments still ran in TF32 and gave wrong
# embeddings (cosine 0.61-0.93 vs the CPU on noise); with this, every batch
# size is exact. Databases embedded on a GPU must match searches run on a
# CPU. Read when the CUDA libraries load, so it is set here; a value set by
# the user wins.
_os.environ.setdefault('NVIDIA_TF32_OVERRIDE', '0')

__version__ = '0.1.0'
