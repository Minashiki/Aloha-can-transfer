"""DPPO fine-tuning of the M6 diffusion policy.

The denoising Gaussian is adapted from DPPO. See ``THIRD_PARTY_LICENSES``.
Nothing in this package imports ``third_party/dppo``.
"""

from aloha_pp.dppo.actor import DPPOActor, Eta0Policy

__all__ = ["DPPOActor", "Eta0Policy"]
