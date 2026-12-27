"""Immutable local IQ profile and fail-closed launch guard.

No caller-provided executable, shell, argv, cwd, path or profile is ever
accepted.  The only profile constructible here is the fixed offline CPU fake
child.  A future real IQ worker would require a separately reviewed immutable
local profile and an external approval capability; this offline slice has no
real launch path and denies any non-fake profile before any spawn call.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ...errors import ServiceError
from ...jsonutil import canonical_json_bytes

IQ_PROTOCOL_SOURCE = "csrc/engine_iq.cu:10749-10901"
IQ_ADAPTER_VERSION = "1.0.0"
FAKE_PROFILE_ID = "offline_fake_iq_cpu_v1"
FAKE_WORKER_MODULE = "diagnostics.tests.fake_iq.fake_worker"
FAKE_WORKER_ARGV: tuple[str, ...] = ("-B", "-m", FAKE_WORKER_MODULE)
FAKE_TEST_MODES: tuple[str, ...] = (
    "normal",
    "barrier",
    "barrier_pre",
    "grouped",
    "split",
    "ready_stall",
    "err",
    "crash",
    "malformed",
    "count_mismatch",
    "stderr_pressure",
    "drain_stall",
    "no_cancel",
)
REAL_APPROVAL_ENV = "Q4SM_IQ_REAL_APPROVAL_SHA256"


def _fake_worker_path() -> Path:
    # diagnostics/adapters/iq_stdio/profile.py -> diagnostics/tests/fake_iq/fake_worker.py
    return Path(__file__).resolve().parents[2] / "tests" / "fake_iq" / "fake_worker.py"


def _fake_worker_sha256() -> str:
    return hashlib.sha256(_fake_worker_path().read_bytes()).hexdigest()


@dataclass(frozen=True)
class IqStdioProfile:
    profile_id: str
    adapter_version: str
    transport_kind: Literal["offline_fake_cpu", "real_iq_stdio"]
    protocol_source: str
    fixed_module: str | None
    fixed_argv: tuple[str, ...]
    test_mode: str | None
    fixed_worker_sha256: str | None
    profile_sha256: str


def _profile_fields(profile: IqStdioProfile) -> dict[str, object]:
    return {
        "profile_id": profile.profile_id,
        "adapter_version": profile.adapter_version,
        "transport_kind": profile.transport_kind,
        "protocol_source": profile.protocol_source,
        "fixed_module": profile.fixed_module,
        "fixed_argv": list(profile.fixed_argv),
        "test_mode": profile.test_mode,
        "fixed_worker_sha256": profile.fixed_worker_sha256,
    }


def _profile_digest(profile: IqStdioProfile) -> str:
    return hashlib.sha256(canonical_json_bytes(_profile_fields(profile))).hexdigest()


def offline_fake_iq_profile(*, mode: str = "normal") -> IqStdioProfile:
    """Return the single fixed offline CPU fake child profile (test-only)."""
    if mode not in FAKE_TEST_MODES:
        raise ValueError(f"unsupported offline fake IQ mode: {mode}")
    fields = IqStdioProfile(
        profile_id=FAKE_PROFILE_ID,
        adapter_version=IQ_ADAPTER_VERSION,
        transport_kind="offline_fake_cpu",
        protocol_source=IQ_PROTOCOL_SOURCE,
        fixed_module=FAKE_WORKER_MODULE,
        fixed_argv=FAKE_WORKER_ARGV,
        test_mode=mode,
        fixed_worker_sha256=_fake_worker_sha256(),
        profile_sha256="",
    )
    return IqStdioProfile(**{**fields.__dict__, "profile_sha256": _profile_digest(fields)})


def validate_iq_profile(profile: object) -> IqStdioProfile:
    """Validate immutable profile digest and fail closed for any real profile.

    Called by the transport before any spawn call, so default disabled and
    real/fabricated profile requests cannot launch a child.
    """
    if not isinstance(profile, IqStdioProfile):
        raise ServiceError(
            403,
            "engine_start_denied",
            "immutable local IQ stdio profile is required before any worker spawn",
            details={"reason": "immutable_profile_required"},
        )
    if profile.profile_sha256 != _profile_digest(profile):
        raise ServiceError(
            403,
            "engine_start_denied",
            "IQ stdio profile digest does not match the immutable local profile",
            details={"reason": "profile_integrity_failed"},
        )
    if profile.transport_kind == "real_iq_stdio":
        # External approval capability is deliberately not provisioned here.
        raise ServiceError(
            403,
            "engine_start_denied",
            "real IQ stdio launch requires a reviewed immutable local profile and an external approval capability; offline slice has no real launch path",
            details={"reason": "real_worker_requires_external_approval"},
        )
    if (
        profile.transport_kind != "offline_fake_cpu"
        or profile.profile_id != FAKE_PROFILE_ID
        or profile.protocol_source != IQ_PROTOCOL_SOURCE
        or profile.fixed_module != FAKE_WORKER_MODULE
        or profile.fixed_argv != FAKE_WORKER_ARGV
        or profile.test_mode not in FAKE_TEST_MODES
        or profile.fixed_worker_sha256 != _fake_worker_sha256()
    ):
        raise ServiceError(
            403,
            "engine_start_denied",
            "only the fixed reviewed offline CPU fake IQ profile is permitted",
            details={"reason": "profile_not_allowed"},
        )
    return profile
