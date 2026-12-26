"""Loopback operator capability and one-use browser bootstrap sessions.

- Operator CLI/MCP reads a 0600 capability file from the private runtime dir
  and sends it in X-Q4SM-Diag-Capability.
- The browser opens GET /lab; the response sets an HttpOnly SameSite=Strict
  one-use bootstrap cookie scoped to the session exchange route.  POST
  /diag/v1/session consumes it and sets an HttpOnly SameSite=Strict session
  cookie; the per-session CSRF token is returned in JSON and kept only in
  React memory.
- All requests require the exact loopback Host and reject foreign/null Origin.
"""
from __future__ import annotations

import hmac
import secrets
import threading
import time
from dataclasses import dataclass

SESSION_TTL_SECONDS = 3600
BOOTSTRAP_TTL_SECONDS = 60


@dataclass
class Session:
    token: str
    csrf: str
    expires_at: float


class AuthState:
    def __init__(self, capability: str, expected_host: str, expected_origin: str):
        self.capability = capability
        self.expected_host = expected_host
        self.expected_origin = expected_origin
        self._lock = threading.Lock()
        self._bootstraps: dict[str, float] = {}
        self._sessions: dict[str, Session] = {}

    def issue_bootstrap(self) -> str:
        token = secrets.token_urlsafe(32)
        with self._lock:
            now = time.time()
            # Drop expired bootstraps opportunistically.
            self._bootstraps = {k: v for k, v in self._bootstraps.items() if v > now}
            self._bootstraps[token] = now + BOOTSTRAP_TTL_SECONDS
        return token

    def consume_bootstrap(self, token: str | None) -> Session | None:
        if not token:
            return None
        with self._lock:
            now = time.time()
            expires = self._bootstraps.pop(token, None)
            if expires is None or expires <= now:
                return None
            self._sessions = {k: v for k, v in self._sessions.items() if v.expires_at > now}
            session = Session(
                token=secrets.token_urlsafe(32),
                csrf=secrets.token_urlsafe(32),
                expires_at=now + SESSION_TTL_SECONDS,
            )
            self._sessions[session.token] = session
            return session

    def get_session(self, token: str | None) -> Session | None:
        if not token:
            return None
        with self._lock:
            session = self._sessions.get(token)
            if session is None:
                return None
            if session.expires_at <= time.time():
                self._sessions.pop(token, None)
                return None
            return session

    def capability_matches(self, candidate: str | None) -> bool:
        if not candidate:
            return False
        return hmac.compare_digest(candidate.encode("utf-8"), self.capability.encode("utf-8"))
