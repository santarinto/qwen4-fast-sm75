"""Temporary loopback backend for the shared gateway's two-rank acceptance check."""
import argparse
import fcntl
import hashlib
import hmac
from http.server import HTTPServer
import os
from pathlib import Path
import select
import stat
import subprocess
import time
from contextlib import closing

import s24_api
from serve import ServerContext, make_handler


ELF_MAGIC = b"\x7fELF"
_HASH_CHUNK = 1 << 20
MAX_EXECUTABLE_BYTES = 256 * 1024 * 1024
# Defaults preserve the acceptance adapter's existing bounds. Tests may lower
# them before constructing a worker to exercise timeout/reap paths quickly.
RESPONSE_TIMEOUT_S = 420.0
SHUTDOWN_WINDOW_S = 480.0
CLOSE_WAIT_S = 10.0
TERMINATE_WAIT_S = 2.0
LAUNCHER_TRANSITION_WAIT_S = 1.0


def _mode_allows_exec(info):
    """Check execute permission for this process from fstat metadata."""
    euid = os.geteuid()
    if euid == 0:
        return bool(info.st_mode & 0o111)
    if euid == info.st_uid:
        return bool(info.st_mode & stat.S_IXUSR)
    if info.st_gid == os.getegid() or info.st_gid in os.getgroups():
        return bool(info.st_mode & stat.S_IXGRP)
    return bool(info.st_mode & stat.S_IXOTH)


def _open_regular_executable(path):
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise RuntimeError(f"cannot open worker executable: {exc}") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise RuntimeError("worker executable is not a regular file")
        if not _mode_allows_exec(info):
            raise RuntimeError("worker executable lacks execute permission for this process")
        size = info.st_size
        if size < len(ELF_MAGIC) or size > int(MAX_EXECUTABLE_BYTES):
            raise RuntimeError(f"worker executable size out of bounds: {size}")
        return fd, stat.S_IMODE(info.st_mode), size
    except Exception:
        os.close(fd)
        raise


def _validate_regular_size(info):
    if not stat.S_ISREG(info.st_mode):
        raise RuntimeError("worker executable is not a regular file")
    size = info.st_size
    if size < len(ELF_MAGIC) or size > int(MAX_EXECUTABLE_BYTES):
        raise RuntimeError(f"worker executable size out of bounds: {size}")
    return size


def hash_executable_fd(fd):
    """SHA-256 of an open bounded regular native ELF descriptor; leaves it open."""
    try:
        size = _validate_regular_size(os.fstat(fd))
        digest = hashlib.sha256()
        offset = 0
        magic = b""
        while offset < size:
            chunk = os.pread(fd, min(_HASH_CHUNK, size - offset), offset)
            if not chunk:
                raise RuntimeError("worker executable short read")
            if len(magic) < len(ELF_MAGIC):
                magic += chunk[:len(ELF_MAGIC) - len(magic)]
            digest.update(chunk)
            offset += len(chunk)
        if os.pread(fd, 1, size):
            raise RuntimeError("worker executable grew while reading")
        after = os.fstat(fd)
        if not stat.S_ISREG(after.st_mode) or after.st_size != size:
            raise RuntimeError("worker executable changed size while reading")
    except RuntimeError:
        raise
    except OSError as exc:
        raise RuntimeError(f"cannot read worker executable identity: {exc}") from exc
    if magic != ELF_MAGIC:
        raise RuntimeError("worker executable is not a native ELF image")
    return digest.hexdigest()


def expected_executable_sha256(path):
    """Read the startup/configured identity from a path once, before serving."""
    fd, _mode, _size = _open_regular_executable(path)
    try:
        return hash_executable_fd(fd)
    finally:
        os.close(fd)


def process_image_identity(pid):
    """Return the pinned executable identity (device, inode) backing a live PID."""
    try:
        info = os.stat(f"/proc/{pid}/exe")
        return (info.st_dev, info.st_ino)
    except OSError as exc:
        raise RuntimeError(f"cannot read running worker executable identity: {exc}") from exc


def _process_image_target(pid):
    try:
        return os.readlink(f"/proc/{pid}/exe")
    except OSError:
        return "<unavailable>"


def hash_process_executable(pid):
    """Hash the bounded regular executable backing a live child via /proc/<pid>/exe."""
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(f"/proc/{pid}/exe", flags)
    except OSError as exc:
        raise RuntimeError(f"cannot read running worker executable identity: {exc}") from exc
    try:
        size = _validate_regular_size(os.fstat(fd))
        digest = hashlib.sha256()
        offset = 0
        magic = b""
        while offset < size:
            chunk = os.read(fd, min(_HASH_CHUNK, size - offset))
            if not chunk:
                raise RuntimeError("running worker executable short read")
            if len(magic) < len(ELF_MAGIC):
                magic += chunk[:len(ELF_MAGIC) - len(magic)]
            digest.update(chunk)
            offset += len(chunk)
        if os.read(fd, 1):
            raise RuntimeError("running worker executable grew while reading")
        after = os.fstat(fd)
        if not stat.S_ISREG(after.st_mode) or after.st_size != size:
            raise RuntimeError("running worker executable changed size while reading")
    except RuntimeError:
        raise
    except OSError as exc:
        raise RuntimeError(f"cannot read running worker executable identity: {exc}") from exc
    finally:
        os.close(fd)
    if magic != ELF_MAGIC:
        raise RuntimeError("running worker executable is not a native ELF image")
    return digest.hexdigest()


def _sealed_executable_image(path, expected_sha256):
    """Copy a bounded regular executable into a sealed Linux memfd and verify it."""
    if not hasattr(os, "memfd_create"):
        raise RuntimeError("sealed executable image unsupported: memfd_create unavailable")
    allow_sealing = getattr(os, "MFD_ALLOW_SEALING", 0)
    if not allow_sealing:
        raise RuntimeError("sealed executable image unsupported: MFD_ALLOW_SEALING unavailable")
    seal_names = ("F_SEAL_WRITE", "F_SEAL_GROW", "F_SEAL_SHRINK", "F_SEAL_SEAL")
    if not hasattr(fcntl, "F_ADD_SEALS") or not hasattr(fcntl, "F_GET_SEALS"):
        raise RuntimeError("sealed executable image unsupported: fcntl seals unavailable")
    seals = 0
    for name in seal_names:
        value = getattr(fcntl, name, None)
        if value is None:
            raise RuntimeError(f"sealed executable image unsupported: {name} unavailable")
        seals |= value

    src_fd, mode, size = _open_regular_executable(path)
    memfd = None
    try:
        flags = getattr(os, "MFD_CLOEXEC", 0) | allow_sealing
        try:
            memfd = os.memfd_create("pp2-gateway-executable", flags)
        except OSError as exc:
            raise RuntimeError(f"cannot create sealed worker image: {exc}") from exc
        offset = 0
        magic = b""
        try:
            while offset < size:
                chunk = os.pread(src_fd, min(_HASH_CHUNK, size - offset), offset)
                if not chunk:
                    raise RuntimeError("worker executable short read")
                if len(magic) < len(ELF_MAGIC):
                    magic += chunk[:len(ELF_MAGIC) - len(magic)]
                view = memoryview(chunk)
                written = 0
                while written < len(view):
                    n = os.pwrite(memfd, view[written:], offset + written)
                    if n <= 0:
                        raise RuntimeError("cannot write sealed worker image")
                    written += n
                offset += len(chunk)
            if os.pread(src_fd, 1, size):
                raise RuntimeError("worker executable grew during copy")
            after = os.fstat(src_fd)
            if (not stat.S_ISREG(after.st_mode) or after.st_size != size or
                    stat.S_IMODE(after.st_mode) != mode or not _mode_allows_exec(after)):
                raise RuntimeError("worker executable changed during copy")
        except RuntimeError:
            raise
        except OSError as exc:
            raise RuntimeError(f"cannot copy worker executable image: {exc}") from exc
        if magic != ELF_MAGIC:
            raise RuntimeError("worker executable is not a native ELF image")
        try:
            os.fchmod(memfd, mode)
            pinned_info = os.fstat(memfd)
            if (not stat.S_ISREG(pinned_info.st_mode) or
                    pinned_info.st_size != size):
                raise RuntimeError("sealed worker image size changed")
            if not _mode_allows_exec(pinned_info):
                raise RuntimeError("worker executable permissions cannot be preserved on sealed image")
            fcntl.fcntl(memfd, fcntl.F_ADD_SEALS, seals)
            got = fcntl.fcntl(memfd, fcntl.F_GET_SEALS)
        except OSError as exc:
            raise RuntimeError(f"cannot seal worker executable image: {exc}") from exc
        if (got & seals) != seals:
            raise RuntimeError("worker executable image seals incomplete")
        actual = hash_executable_fd(memfd)
        if not hmac.compare_digest(actual, str(expected_sha256)):
            raise RuntimeError("worker executable SHA-256 mismatch")
        return memfd, (pinned_info.st_dev, pinned_info.st_ino)
    except Exception:
        if memfd is not None:
            os.close(memfd)
        raise
    finally:
        os.close(src_fd)


def _close_stream(stream):
    if stream is None:
        return
    try:
        stream.close()
    except Exception:
        pass


def _reap_process(proc, *, graceful=False):
    """Terminate/kill and reap exactly this owned Popen handle; return success."""
    if proc is None:
        return True
    _close_stream(proc.stdin)
    if graceful:
        try:
            proc.wait(timeout=max(0.0, float(CLOSE_WAIT_S)))
        except subprocess.TimeoutExpired:
            pass
        except OSError:
            pass
    if proc.poll() is None:
        try:
            proc.terminate()
        except OSError:
            pass
        deadline = time.monotonic() + max(0.0, float(TERMINATE_WAIT_S))
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=max(0.0, float(CLOSE_WAIT_S)))
            except (subprocess.TimeoutExpired, OSError):
                pass
    else:
        try:
            proc.wait(timeout=0)
        except (subprocess.TimeoutExpired, OSError):
            pass
    reaped = proc.poll() is not None
    _close_stream(proc.stdout)
    return reaped


def _pending_output(proc):
    """Return None if idle, bytes for pending data, or b'' for EOF."""
    try:
        readable, _, _ = select.select([proc.stdout], [], [], 0)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"cannot poll worker output: {exc}") from exc
    if not readable:
        return None
    try:
        return os.read(proc.stdout.fileno(), 1)
    except OSError as exc:
        raise RuntimeError(f"cannot read worker output: {exc}") from exc


def _parse_response_frame(frame, max_tokens):
    if not frame.endswith(b"\n"):
        raise RuntimeError("invalid S24 token sequence")
    body = frame[:-1]
    if not body:
        raise RuntimeError("invalid S24 token sequence")
    parts = body.split(b" ")
    if len(parts) != max_tokens:
        raise RuntimeError("invalid S24 token sequence")
    tokens = []
    for part in parts:
        if (not part or any(c < 48 or c > 57 for c in part) or
                (len(part) > 1 and part[0] == 48)):
            raise RuntimeError("invalid S24 token sequence")
        token = int(part)
        if token >= 154880:
            raise RuntimeError("invalid S24 token sequence")
        tokens.append(token)
    return tokens


class NativeElfLauncher:
    """Production strict launcher: sealed verified image -> same-fd exec -> live identity."""

    def __init__(self, engine_path, expected_sha256):
        self.engine_path = str(engine_path)
        self.expected_sha256 = str(expected_sha256)
        self._pinned_identity = None
        self._owned_pid = None
        self._transition_complete = False
        self._transition_deadline = 0.0
        self._launcher_identity = process_image_identity(os.getpid())

    def launch(self, command_tail):
        memfd, pinned = _sealed_executable_image(self.engine_path, self.expected_sha256)
        try:
            argv = [f"/proc/self/fd/{memfd}", *[str(item) for item in command_tail]]
            try:
                proc = subprocess.Popen(
                    argv,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    bufsize=0,
                    pass_fds=(memfd,),
                    close_fds=True,
                )
            except Exception as exc:
                raise RuntimeError(f"cannot launch verified worker: {exc}") from exc
        finally:
            os.close(memfd)
        self._pinned_identity = pinned
        self._owned_pid = proc.pid
        self._transition_complete = False
        self._transition_deadline = (
            time.monotonic() + max(0.0, float(LAUNCHER_TRANSITION_WAIT_S))
        )
        return proc, self.expected_sha256

    def verify(self, proc):
        if proc.poll() is not None:
            raise RuntimeError("worker exited before executable verification")
        if self._pinned_identity is None or self._owned_pid != proc.pid:
            raise RuntimeError("worker executable image was not pinned")
        while True:
            if proc.poll() is not None:
                raise RuntimeError("worker exited before executable verification")
            try:
                ident = process_image_identity(proc.pid)
            except RuntimeError:
                if self._transition_complete or time.monotonic() >= self._transition_deadline:
                    raise
                time.sleep(0.001)
                continue
            if ident == self._pinned_identity:
                if not self._transition_complete:
                    if time.monotonic() >= self._transition_deadline:
                        raise RuntimeError("worker executable transition expired")
                    self._transition_complete = True
                break
            if not self._transition_complete and ident == self._launcher_identity:
                if time.monotonic() >= self._transition_deadline:
                    raise RuntimeError("worker executable transition timed out")
                time.sleep(0.001)
                continue
            target = _process_image_target(proc.pid)
            raise RuntimeError(
                "unexpected running worker executable image: "
                f"dev={ident[0]} ino={ident[1]} target={target}"
            )
        live = hash_process_executable(proc.pid)
        if proc.poll() is not None:
            raise RuntimeError("worker exited during executable verification")
        try:
            after = process_image_identity(proc.pid)
        except RuntimeError as exc:
            if proc.poll() is not None:
                raise RuntimeError("worker exited during executable verification") from exc
            raise
        if after != self._pinned_identity:
            target = _process_image_target(proc.pid)
            raise RuntimeError(
                "worker executable identity changed during verification: "
                f"dev={after[0]} ino={after[1]} target={target}"
            )
        if not hmac.compare_digest(live, self.expected_sha256):
            raise RuntimeError("live worker executable SHA-256 mismatch")
        return live


class ProtocolFixtureLauncher:
    """Compatibility double for the legacy script-based protocol tests.

    It is selected only when PP2Worker is constructed directly with a `#!`
    fixture. `main()` always supplies NativeElfLauncher and requires ELF.
    """

    def __init__(self, command):
        self.command = list(command)

    def launch(self, command_tail):
        try:
            proc = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                bufsize=0,
            )
        except Exception as exc:
            raise RuntimeError(f"cannot launch protocol fixture worker: {exc}") from exc
        return proc, None

    def verify(self, proc):
        if proc.poll() is not None:
            raise RuntimeError("worker exited before response")
        return None


def _is_legacy_script_fixture(path):
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return False
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size < 2:
            return False
        return os.read(fd, 2) == b"#!"
    except OSError:
        return False
    finally:
        os.close(fd)


class PP2Worker(s24_api.GreedyWorker):
    token_limit = 17
    position_limit = 144
    command_flag = "--glm-s24-pp2"

    def __init__(self, engine, shards, *, expected_sha256=None, launcher=None,
                 native_revision=None):
        super().__init__(engine, shards)
        self.command[-1] = "--serve"
        self.engine_path = Path(engine)
        self.native_revision = native_revision
        if launcher is None:
            if expected_sha256 is None and _is_legacy_script_fixture(self.engine_path):
                launcher = ProtocolFixtureLauncher(self.command)
            else:
                if expected_sha256 is None:
                    expected_sha256 = expected_executable_sha256(self.engine_path)
                launcher = NativeElfLauncher(self.engine_path, expected_sha256)
        self.expected_sha256 = expected_sha256
        self.launcher = launcher
        self.proc = None
        self._generation = 0
        self._verified_sha256 = None
        self._child_verified = False
        self._loaded_generation = None
        self._quarantined = False
        self.last_completion = None

    def _clear_live_state(self):
        self._verified_sha256 = None
        self._child_verified = False
        self._loaded_generation = None

    def _drop_current(self, *, failure):
        proc, self.proc = self.proc, None
        self._clear_live_state()
        if proc is None:
            self._quarantined = False
            return True
        try:
            reaped = _reap_process(proc, graceful=not failure)
        except Exception:
            reaped = False
        if not reaped:
            self.proc = proc
            self._quarantined = True
            return False
        self._quarantined = False
        return True

    def close(self):
        if self.proc is None:
            return
        if not self._drop_current(failure=self._quarantined):
            raise RuntimeError(
                "worker cleanup failure: owned child was not reaped; admission quarantined"
            )

    def health_status(self):
        if self._quarantined:
            if self.proc is not None:
                try:
                    exited = self.proc.poll() is not None
                except Exception:
                    exited = False
                if exited:
                    try:
                        reaped = _reap_process(self.proc, graceful=False)
                    except Exception:
                        reaped = False
                    if reaped:
                        self.proc = None
                        self._quarantined = False
                        self._clear_live_state()
            return {"loaded": False, "running_binary_sha256": None}
        if self.proc is not None:
            try:
                polled = self.proc.poll()
            except Exception:
                self._drop_current(failure=True)
                polled = None
                poll_failed = True
            else:
                poll_failed = False
            if not poll_failed:
                if polled is not None:
                    self._drop_current(failure=False)
                else:
                    try:
                        pending = _pending_output(self.proc)
                        if pending is not None:
                            raise RuntimeError(
                                "worker stdout has pending output or closed")
                        live = self.launcher.verify(self.proc)
                    except Exception:
                        self._drop_current(failure=True)
                    else:
                        if self._verified_sha256 is not None and (
                                live is None or
                                not hmac.compare_digest(live, self._verified_sha256)):
                            self._drop_current(failure=True)
        alive = self.proc is not None and self._child_verified and not self._quarantined
        return {
            "loaded": bool(alive and self._loaded_generation == self._generation),
            "running_binary_sha256": self._verified_sha256 if alive else None,
        }

    def _verify_live_child(self):
        proc = self.proc
        if proc is None:
            return False
        if proc.poll() is not None:
            self._drop_current(failure=False)
            return False
        try:
            live = self.launcher.verify(proc)
        except Exception as exc:
            if proc.poll() is not None:
                self._drop_current(failure=False)
                return False
            if not self._drop_current(failure=True):
                raise RuntimeError(
                    "worker cleanup failure: owned child was not reaped; admission quarantined"
                ) from exc
            raise RuntimeError(f"worker executable identity unavailable: {exc}") from exc
        if self._verified_sha256 is not None and (
                live is None or not hmac.compare_digest(live, self._verified_sha256)):
            if not self._drop_current(failure=True):
                raise RuntimeError(
                    "worker cleanup failure: owned child was not reaped; admission quarantined"
                )
            raise RuntimeError("worker executable identity changed")
        return True

    def _ensure_child(self):
        if self._quarantined:
            if self.proc is not None and self.proc.poll() is not None:
                if _reap_process(self.proc, graceful=False):
                    self.proc = None
                    self._quarantined = False
                    self._clear_live_state()
            if self._quarantined:
                raise RuntimeError(
                    "worker cleanup failure: owned child was not reaped; admission quarantined"
                )
        if self.proc is not None:
            if not self._verify_live_child() and self._quarantined:
                raise RuntimeError(
                    "worker cleanup failure: owned child was not reaped; admission quarantined"
                )
        if self.proc is None:
            proc, live_sha = self.launcher.launch(self.command[1:])
            self.proc = proc
            self._generation += 1
            self._verified_sha256 = live_sha
            self._child_verified = True
            self._loaded_generation = None
            self._quarantined = False
            if not self._verify_live_child():
                raise RuntimeError("worker exited before executable verification")

    def _drop_failed_request(self, cause):
        if not self._drop_current(failure=True):
            raise RuntimeError(
                "worker cleanup failure: owned child was not reaped; admission quarantined"
            ) from cause

    def stream_tokens(self, prompt_ids, max_tokens, stop_ids, *, temperature=0,
                      **kwargs):
        self.last_tokens = []
        self.last_completion = None
        if type(max_tokens) is not int or not 1 <= max_tokens <= self.token_limit or temperature != 0:
            raise ValueError(f"expected 1 to {self.token_limit} greedy tokens")
        if not 1 <= len(prompt_ids) or len(prompt_ids) + max_tokens - 1 > self.position_limit:
            raise ValueError(f"S24 requires a nonempty prompt within {self.position_limit} positions")
        csv = ",".join(str(int(i)) for i in prompt_ids)
        self._ensure_child()
        proc = self.proc
        if proc is None or proc.stdin is None or proc.stdout is None:
            raise RuntimeError("S24 worker process unavailable")
        try:
            pending = _pending_output(proc)
            if pending is not None:
                if pending == b"":
                    raise RuntimeError("worker stdout closed before prompt")
                raise RuntimeError("unsolicited worker output before prompt")
            proc.stdin.write(f"GEN {int(max_tokens)} {csv}\n".encode())
            proc.stdin.flush()
        except Exception as exc:
            self._drop_failed_request(exc)
            if isinstance(exc, RuntimeError):
                raise
            raise RuntimeError(f"S24 worker request failed: {exc}") from exc
        deadline = time.monotonic() + float(RESPONSE_TIMEOUT_S)
        # Each token is at most six digits, plus one separator/newline byte.
        max_line = max_tokens * 7
        buf = bytearray()
        try:
            while True:
                if time.monotonic() >= deadline:
                    raise RuntimeError("S24 worker response timeout")
                newline = buf.find(b"\n")
                if newline != -1:
                    frame = bytes(buf[:newline + 1])
                    if len(buf) != newline + 1:
                        raise RuntimeError("trailing bytes after S24 response")
                    break
                if len(buf) >= max_line:
                    raise RuntimeError("invalid S24 token sequence")
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([proc.stdout], [], [], remaining)[0]:
                    raise RuntimeError("S24 worker response timeout")
                if time.monotonic() >= deadline:
                    raise RuntimeError("S24 worker response timeout")
                try:
                    part = os.read(proc.stdout.fileno(), max_line - len(buf))
                except OSError as exc:
                    raise RuntimeError(f"cannot read worker response: {exc}") from exc
                if not part:
                    raise RuntimeError("invalid S24 token sequence")
                buf.extend(part)
                if time.monotonic() >= deadline:
                    raise RuntimeError("S24 worker response timeout")
            if time.monotonic() >= deadline:
                raise RuntimeError("S24 worker response timeout")
            tokens = _parse_response_frame(frame, max_tokens)
            pending = _pending_output(proc)
            if pending is not None and pending != b"":
                raise RuntimeError("unsolicited output after S24 response")
            if time.monotonic() >= deadline:
                raise RuntimeError("S24 worker response timeout")
        except Exception as exc:
            self._drop_failed_request(exc)
            if isinstance(exc, RuntimeError):
                raise
            raise RuntimeError(f"S24 worker response failed: {exc}") from exc
        for token in tokens:
            self.last_tokens.append(token)
            if token in stop_ids:
                break
        completion = {
            "generation": self._generation,
            "native_revision": self.native_revision,
            "binary_sha256": self._verified_sha256,
            "token_ids": list(self.last_tokens),
        }
        # A complete reply is preserved even if the child exits right after it;
        # loaded becomes true only if the same verified child is still alive
        # with its stdout open for a later request.
        if proc.poll() is not None:
            self._drop_current(failure=False)
        elif pending == b"":
            self._drop_current(failure=True)
        else:
            self._loaded_generation = self._generation
        self.last_completion = completion
        yield "tokens", self.last_tokens
        yield "done", {"completion_tokens": len(self.last_tokens)}


class PP2Context(s24_api.S24Context):
    worker_type = PP2Worker
    backend = "GLM S24 SM75 PP2"
    position_limit = PP2Worker.position_limit
    paragraph_input = True

    def __init__(self, engine, shards, *, expected_sha256=None, launcher=None,
                 native_revision=None):
        if len(shards) != 3:
            raise ValueError("three ordered S24 shards required")
        tokenizer = s24_api.S24ChatTokenizer(shards[0])
        worker = self.worker_type(
            engine, shards,
            expected_sha256=expected_sha256,
            launcher=launcher,
            native_revision=native_revision,
        )
        ServerContext.__init__(
            self, worker, tokenizer, "glm-5.3-flash", "low", 1, self.backend,
            max_seq=self.position_limit + 16 + 1, thinking_loop_note="",
        )
        self.stop_ids = [tokenizer.convert_tokens_to_ids(name)
                         for name in ("<|endoftext|>", "<|user|>", "<|observation|>")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", type=Path)
    parser.add_argument("shards", type=Path, nargs=3)
    parser.add_argument("--port", type=int, default=18092)
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], check=True)
    binary = expected_executable_sha256(args.engine)
    launcher = NativeElfLauncher(args.engine, binary)
    ctx = PP2Context(
        args.engine, args.shards,
        expected_sha256=binary, launcher=launcher, native_revision=revision,
    )
    configured = dict(
        native_revision=revision,
        expected_binary_sha256=binary,
        backend=ctx.backend,
    )

    class Handler(make_handler(ctx)):
        def do_GET(self):
            if self.path in ("/health", "/v1/health"):
                state = ctx.worker.health_status()
                self._send_json(200, dict(
                    status="ok",
                    loaded=state["loaded"],
                    model=ctx.model_id,
                    running_binary_sha256=state["running_binary_sha256"],
                    **configured,
                ))
            elif self.path == "/v1/models":
                state = ctx.worker.health_status()
                self._send_json(200, dict(object="list", data=[
                    dict(
                        id=ctx.model_id,
                        object="model",
                        owned_by="qwen4_fast",
                        loaded=state["loaded"],
                        running_binary_sha256=state["running_binary_sha256"],
                        **configured,
                    )
                ]))
            else:
                self._send_json(404, {"error": "unsupported route"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.close_connection = True
                self._send_json(404, {"error": "unsupported route"})
                return
            super().do_POST()

        def _send_json(self, code, payload):
            if code == 200 and payload.get("object") == "chat.completion":
                payload.pop("timings", None)
                snapshot = ctx.worker.last_completion
                if snapshot is None:
                    self.close_connection = True
                    super()._send_json(500, {
                        "error": {
                            "message": "missing worker completion identity",
                            "type": "server_error",
                        }
                    })
                    return
                payload.update(
                    native_revision=snapshot["native_revision"],
                    binary_sha256=snapshot["binary_sha256"],
                    backend=ctx.backend,
                    token_ids=list(snapshot["token_ids"]),
                )
                print("completed", payload["id"], payload["token_ids"],
                      snapshot, flush=True)
            self.close_connection = True
            super()._send_json(code, payload)

    with closing(ctx.worker), HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.timeout = 1
        print("ready", ctx.model_id, configured, flush=True)
        deadline = time.monotonic() + float(SHUTDOWN_WINDOW_S)
        while time.monotonic() < deadline and not Path("stop.request").exists():
            server.handle_request()


if __name__ == "__main__":
    main()
