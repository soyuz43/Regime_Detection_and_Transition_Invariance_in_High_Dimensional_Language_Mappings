"""Single-writer, run-scoped checkpoints. Atomic visibility is not remote durability."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .schema import LABELS


class CheckpointError(RuntimeError):
    pass


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sync_directory(path: Path) -> None:
    if os.name == "nt":
        return
    import errno

    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            os.fsync(fd)
        except OSError as exc:
            if exc.errno not in {errno.EINVAL, errno.ENOTSUP, errno.ENOSYS}:
                raise
    finally:
        os.close(fd)


def atomic_write(path: Path, data: bytes) -> None:
    """Sync bytes before publishing with a same-directory atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        _sync_directory(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def _long_path(path: Path) -> Path:
    # Preserve full hash components on Windows even when the checkout or temp
    # root is longer than the legacy Win32 MAX_PATH limit.
    if os.name != "nt":
        return path
    absolute = os.path.abspath(path)
    if absolute.startswith("\\\\?\\"):
        return Path(absolute)
    if absolute.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + absolute[2:])
    return Path("\\\\?\\" + absolute)


def _component(text: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._") or "item"
    return f"{safe[:64]}_{digest(text.encode())[:16]}"


def run_id_for(identity: dict[str, Any]) -> str:
    return digest(json_bytes(identity))


# GPU-instance fields are recorded per generation/report but are not part of the
# pilot run identity or resume gate: an A100 <-> L4 Colab reconnect must resume.
GPU_INSTANCE_ENV_KEYS = frozenset({"gpu", "gpu_types", "gpu_driver", "fingerprint_sha256"})


def environment_core(env: dict[str, Any] | None) -> dict[str, Any]:
    """Software/settings portion of an environment fingerprint (GPU excluded)."""
    return {k: v for k, v in (env or {}).items() if k not in GPU_INSTANCE_ENV_KEYS}


class CheckpointRun:
    """One writer across all cells, judging events and derived reports in a run."""

    def __init__(self, checkpoint_root: Path, identity: dict[str, Any], env: dict[str, Any], *, environment_probe=None):
        if not env.get("fingerprint_sha256"):
            raise CheckpointError("environment fingerprint is required")
        self.identity = json.loads(json_bytes(identity))
        self.env = json.loads(json_bytes(env))
        self.run_id = run_id_for(self.identity)
        self.root = _long_path(Path(checkpoint_root) / "runs" / self.run_id)
        self._locked = False
        self._environment_probe = environment_probe
        self._active_env: dict[str, Any] | None = None

    def current_env(self) -> dict[str, Any]:
        """Environment fingerprint of the currently open writer (or preflight)."""
        return self._active_env if self._active_env is not None else self.env

    @contextmanager
    def writer(self):
        if run_id_for(self.identity) != self.run_id:
            raise CheckpointError("run identity changed after preflight")
        live = self._environment_probe() if self._environment_probe is not None else self.env
        if environment_core(live) != environment_core(self.env):
            raise CheckpointError("current environment mismatch with preflight")
        self.root.mkdir(parents=True, exist_ok=True)
        lock = self.root / ".writer.lock"
        try:
            fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            raise CheckpointError("run already has a writer (or an unrecovered stale lock)") from None
        self._locked = True
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(json_bytes({"pid": os.getpid(), "run_id": self.run_id}))
            expected = {"run_id": self.run_id, "identity": self.identity, "environment": self.env}
            path = self.root / "run.json"
            if path.exists():
                existing = json.loads(path.read_bytes())
                if (existing.get("run_id") != self.run_id or existing.get("identity") != self.identity
                        or environment_core(existing.get("environment")) != environment_core(live)):
                    raise CheckpointError("run identity or environment mismatch; do not reuse these checkpoints")
            else:
                if any(p != lock and not p.name.startswith(".pending-") for p in self.root.iterdir()):
                    raise CheckpointError("run identity missing from a nonempty checkpoint namespace")
                atomic_write(path, json_bytes(expected))
            self._active_env = live
            yield self
        finally:
            self._active_env = None
            self._locked = False
            lock.unlink()

    def require_writer(self):
        if not self._locked:
            raise CheckpointError("checkpoint access requires the run writer lock")


class GenerationStore:
    """Immutable JSONL artifacts referenced by one atomic per-cell commit manifest."""

    def __init__(self, run: CheckpointRun, arm: str, condition_id: str):
        self.run = run
        self.arm = arm
        self.condition_id = condition_id
        self.base = run.root / "generations" / _component(arm) / _component(condition_id)
        self.manifest = self.base / "commits.json"

    def _manifest(self) -> dict[str, Any]:
        self.run.require_writer()
        identity = {"run_id": self.run.run_id, "arm": self.arm, "condition_id": self.condition_id}
        if not self.manifest.exists():
            return {**identity, "batches": {}}
        try:
            meta = json.loads(self.manifest.read_bytes())
            if any(meta.get(k) != v for k, v in identity.items()) or not isinstance(meta["batches"], dict):
                raise ValueError
            return meta
        except (ValueError, TypeError, KeyError, AttributeError):
            raise CheckpointError("invalid cell commit manifest; recovery is required") from None

    def _validate(self, batch: int, kind: str, keys: list[tuple[int, int]], rows: list[dict]):
        if len(set(keys)) != len(keys):
            raise CheckpointError("duplicate expected keys")
        try:
            actual = [(r["seed"], r["sample_index"]) for r in rows]
            if actual != keys or any(
                type(r["seed"]) is not int or type(r["sample_index"]) is not int
                or type(r["batch_index"]) is not int
                or r["run_id"] != self.run.run_id or r["arm"] != self.arm
                or r["condition_id"] != self.condition_id or r["batch_index"] != batch
                or not isinstance(r.get("env_fingerprint"), dict)
                or environment_core(r["env_fingerprint"]) != environment_core(self.run.env)
                for r in rows
            ):
                raise ValueError
            if kind == "judgments" and any(r["label"] not in LABELS for r in rows):
                raise ValueError
        except (ValueError, TypeError, KeyError):
            raise CheckpointError("invalid batch keys, scope, environment, or labels") from None

    def _path(self, batch: int, kind: str, sha: str) -> Path:
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise CheckpointError("invalid commit digest")
        return self.base / f"batch_{batch:06d}.{kind}.{sha}.jsonl"

    def read(self, batch: int, kind: str, keys: list[tuple[int, int]], *, repair: bool = False):
        meta = self._manifest()
        entry = meta["batches"].get(str(batch), {})
        ref = entry.get(kind)
        if ref is None:
            return None
        try:
            data = self._path(batch, kind, ref["sha256"]).read_bytes()
            if digest(data) != ref["sha256"] or not data.endswith(b"\n"):
                raise CheckpointError("torn or altered batch artifact")
            if kind == "judgments" and ref.get("generation_sha256") != entry["generation"]["sha256"]:
                raise CheckpointError("judgments are not bound to the committed generation")
            rows = [json.loads(line) for line in data.split(b"\n")[:-1]]
            self._validate(batch, kind, keys, rows)
            return rows
        except (FileNotFoundError, UnicodeError, ValueError, TypeError, KeyError, CheckpointError):
            if not repair:
                raise CheckpointError("committed batch failed validation") from None
        # Invalidate only the damaged stage (and any dependent judgments). Never
        # append to, or trust, a torn file or an unreferenced temporary artifact.
        if kind == "generation":
            del meta["batches"][str(batch)]
        else:
            entry.pop(kind)
        atomic_write(self.manifest, json_bytes(meta))
        return None

    def write(self, batch: int, kind: str, keys: list[tuple[int, int]], rows: list[dict]):
        self._validate(batch, kind, keys, rows)
        meta = self._manifest()
        entry = meta["batches"].setdefault(str(batch), {})
        data = b"".join(json_bytes(row) for row in rows)
        sha = digest(data)
        ref = {"sha256": sha}
        if kind == "judgments":
            if "generation" not in entry:
                raise CheckpointError("cannot commit judgments without generation")
            ref["generation_sha256"] = entry["generation"]["sha256"]
        if kind in entry:
            if entry[kind] != ref or self.read(batch, kind, keys) != rows:
                raise CheckpointError("cannot replace an existing committed batch")
            return
        path = self._path(batch, kind, sha)
        if not path.exists() or path.read_bytes() != data:
            atomic_write(path, data)
        entry[kind] = ref
        atomic_write(self.manifest, json_bytes(meta))

    def require_batches(self, expected: set[int]) -> None:
        if set(self._manifest()["batches"]) != {str(i) for i in expected}:
            raise CheckpointError("committed batch set does not match the expected cell shape")
