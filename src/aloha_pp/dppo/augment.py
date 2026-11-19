"""One random shift per camera, shared by that camera's history frames.

The window is the one ``RandomShiftsAug`` builds: replicate-pad by ``pad``,
then take a crop whose top-left is an integer in ``0 .. 2*pad`` on both
axes. ``RandomShiftsAug`` reaches that window with ``grid_sample``. On
float32 the sample points miss pixel centers by less than 1e-3, so the
bilinear result is not an exact source pixel. Rounding it recovers the
integer crop, and the crop is made of original pixels (or the replicated
edge). The augmented image therefore stays ``uint8``.

Camera 0 is drawn first, then camera 1, which is the order
``DPPOAgent.augment_rgb`` uses. This module does not import that class.
"""

from __future__ import annotations

import numpy as np
import torch


def sample_shifts(batch: int, pad: int, generator: torch.Generator | None = None) -> np.ndarray:
    """Integer ``(batch, 2)`` shifts ordered ``(x, y)``, each in ``0 .. 2*pad``."""
    high = 2 * int(pad) + 1
    if high <= 0:
        raise ValueError(f"pad must be non-negative, got {pad}")
    drawn = torch.randint(0, high, (int(batch), 2), generator=generator)
    return drawn.to(dtype=torch.int64).numpy()


def apply_shift_nhwc(images: np.ndarray, shifts_xy: np.ndarray, pad: int) -> np.ndarray:
    """Shift every frame of ``images`` by the same per-row ``(x, y)`` crop.

    ``images`` is ``uint8`` ``(N, T, H, W, C)`` with ``H == W``. ``shifts_xy``
    is ``(N, 2)``. A shift of ``pad`` on both axes returns the original image.
    """
    array = np.asarray(images)
    if array.dtype != np.uint8:
        raise TypeError(f"shift input must be uint8, got {array.dtype}")
    if array.ndim != 5:
        raise ValueError(f"expected (N, T, H, W, C), got {array.shape}")
    n, _t, h, w, _c = array.shape
    if h != w:
        raise ValueError(f"RandomShiftsAug expects a square image, got {h}x{w}")
    shifts = np.asarray(shifts_xy, dtype=np.int64)
    if shifts.shape != (n, 2):
        raise ValueError(f"shifts shape {shifts.shape} != {(n, 2)}")
    limit = 2 * int(pad)
    if np.any(shifts < 0) or np.any(shifts > limit):
        raise ValueError(f"shifts must lie in 0..{limit}")
    pad = int(pad)
    padded = np.pad(array, ((0, 0), (0, 0), (pad, pad), (pad, pad), (0, 0)), mode="edge")
    out = np.empty_like(array)
    for index in range(n):
        x = int(shifts[index, 0])
        y = int(shifts[index, 1])
        out[index] = padded[index, :, y : y + h, x : x + w]
    return out


def augment_rgb_uint8(
    agentview: np.ndarray,
    wrist: np.ndarray,
    *,
    pad: int = 4,
    generator: torch.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shift both cameras. History frames of one camera share its shift.

    Returns ``(agent, wrist, agent_shift, wrist_shift)``. The two shift
    arrays have shape ``(N, 2)`` and order ``(x, y)``.
    """
    if agentview.shape[0] != wrist.shape[0]:
        raise ValueError("agent and wrist batch sizes differ")
    agent_shift = sample_shifts(agentview.shape[0], pad, generator)
    wrist_shift = sample_shifts(wrist.shape[0], pad, generator)
    return (
        apply_shift_nhwc(agentview, agent_shift, pad),
        apply_shift_nhwc(wrist, wrist_shift, pad),
        agent_shift,
        wrist_shift,
    )
