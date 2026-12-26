"""Pinned IQ stdio protocol adapter (offline fake CPU profile only by default/offline).

The production service never accepts an executable, command, argument list or
filesystem path from a caller.  Only an immutable reviewed offline fake profile
can be enabled explicitly with a test-only server launcher flag.  Any real
worker profile is denied before spawn unless a future reviewed local profile
and external approval capability exist; this slice deliberately has no real
launch path.
"""
from .profile import (
    FAKE_PROFILE_ID,
    IQ_ADAPTER_VERSION,
    IQ_PROTOCOL_SOURCE,
    IqStdioProfile,
    offline_fake_iq_profile,
    validate_iq_profile,
)

__all__ = [
    "FAKE_PROFILE_ID",
    "IQ_ADAPTER_VERSION",
    "IQ_PROTOCOL_SOURCE",
    "IqStdioProfile",
    "offline_fake_iq_profile",
    "validate_iq_profile",
]
