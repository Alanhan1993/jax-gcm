"""Side-car physics terms for ResCu experiments (kept OUTSIDE the jax-gcm trees so queued chains are untouched).

SundqvistCoverOverride: the ECHAM Sundqvist RH cloud-fraction term without its own ``clouds`` carry slot, so it can
run AFTER rescu_convection (which owns the ``clouds`` carry) and overwrite ``clouds.cloud_fraction`` same-step for
radiation. Everything else (condensate, radii, numbers, precipitation) stays the NN-cloud's.
"""
from typing import ClassVar
from jcm.physics.clouds.sundqvist import SundqvistCloudFraction


class SundqvistCoverOverride(SundqvistCloudFraction):
    name: ClassVar[str] = "sundqvist_cloud_fraction"
    carry_slots: ClassVar[dict] = {}

    def initial_carry_state(self, coords):
        return {}
