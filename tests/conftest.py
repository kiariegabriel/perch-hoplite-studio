"""Loaded by pytest before any test file.

Load Studio first: its start-up loads ml_dtypes before usearch/NumKong,
an order that matters on some CPUs (see hoplite_studio/__init__.py). Test
files that import Hoplite directly would otherwise load NumKong first.
"""

import hoplite_studio  # noqa: F401  pylint: disable=unused-import
