"""Map the twelve model drive angles to two Revo2 SDK position arrays, without device I/O."""
import numpy as np


MODEL_ORDER=("thumb_metacarpal","thumb_proximal","index","middle","ring","pinky")
SDK_ORDER=("thumb_proximal","thumb_metacarpal","index","middle","ring","pinky")
SDK_INDICES=tuple(MODEL_ORDER.index(axis) for axis in SDK_ORDER)
# Left and right positive model axes already include the URDF mirror.
MODEL_LO=np.zeros((2,6))
MODEL_HI=np.tile([1.57,1.03,1.41,1.41,1.41,1.41],(2,1))


def finger_positions(angles,*,q_at_0=None,q_at_1000=None):
    """Input (...,12) radians, left then right. Calibration endpoints are (2,6) in model order.

    Return (...,2,6) integer SDK positions in motor-ID order. The defaults are simulation endpoints.
    """
    q=np.asarray(angles,dtype=float)
    if q.ndim==0 or q.shape[-1]!=12 or not np.isfinite(q).all():
        raise ValueError("Expected twelve finite Revo2 drive angles")
    if (q_at_0 is None)!=(q_at_1000 is None):
        raise ValueError("Supply both measured endpoint arrays together")
    low=MODEL_LO if q_at_0 is None else np.asarray(q_at_0,dtype=float)
    high=MODEL_HI if q_at_1000 is None else np.asarray(q_at_1000,dtype=float)
    if low.shape!=(2,6) or high.shape!=(2,6) or not np.isfinite([low,high]).all() or np.any(low==high):
        raise ValueError("Expected two distinct finite endpoints per drive on each hand")
    q=np.clip(q.reshape(*q.shape[:-1],2,6),MODEL_LO,MODEL_HI)
    normalized=np.clip((q-low)/(high-low),0.,1.)
    return np.rint(1000*normalized[...,SDK_INDICES]).astype(np.int32)
