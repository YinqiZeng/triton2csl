"""TB-14 embedding lookup: plain NumPy reference."""
import numpy as np


def reference(table, indices):
    return {"z": table[indices]}
