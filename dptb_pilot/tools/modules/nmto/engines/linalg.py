"""Dense reference algebra and a macOS Accelerate/NumPy-2.0 workaround.

On this host even ones(162,162) @ ones(162,162) sets overflow, divide and
invalid status while returning exactly 162 everywhere. Suppress only those
matmul status reports after reproducing that false flag with finite data.
Physical outputs are checked at stage boundaries. No global seterr change.
"""
import sys,warnings
import numpy as np

def _false_accelerate_flags():
    if sys.platform!='darwin':return False
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter('always',RuntimeWarning)
        a=np.ones((162,162),complex);b=a@a
    return bool(records) and np.isfinite(b).all() and np.all(b==162)

FALSE_MATMUL_FLAGS=_false_accelerate_flags()

def matmul(a,b):
    if FALSE_MATMUL_FLAGS:
        with np.errstate(divide='ignore',over='ignore',invalid='ignore'):return np.matmul(a,b)
    return np.matmul(a,b)
