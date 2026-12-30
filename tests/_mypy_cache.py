"""Shared session mypy seed caches and xdist-once sharded batching for tests.

Mypy 2.4.1 stores incremental caches as sharded SQLite databases (``cache.*.db``)
that are modified in place, so seed caches are always *copied* (never hardlinked)
before use. Within one pytest (or pytest-xdist) session, each seed cache and
each fixture batch is built exactly once across all workers via ``fcntl.flock``.
"""
from __future__ import annotations

import atexit
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CONFIG = "[mypy]\nplugins = numty_plugin\n"
INFER_CONFIG = "[mypy]\nplugins = numty_plugin\nallow_redefinition = True\ncheck_untyped_defs = True\n"
DEFAULT_IMPORTS: tuple[str, ...] = ("import numpy as np", "from numty import F64")

_STATIC_BATCH_ENABLED = False
_CLEANUP_REGISTERED = False


def _run_id() -> str:
    uid = os.environ.get("PYTEST_XDIST_TESTRUNUID")
    if uid:
        return uid
    return f"pid-{os.getpid()}"


def session_dir() -> Path:
    """Return the temp directory shared by all xdist workers in this session."""
    base = Path(tempfile.gettempdir()) / f"numty-mypy-session-{_run_id()}"
    base.mkdir(parents=True, exist_ok=True)
    global _CLEANUP_REGISTERED
    if not _CLEANUP_REGISTERED and not os.environ.get("PYTEST_XDIST_WORKER"):
        _CLEANUP_REGISTERED = True
        atexit.register(cleanup_session_dir)
    return base


def cleanup_session_dir() -> None:
    """Remove the shared temp directory for the current session."""
    base = Path(tempfile.gettempdir()) / f"numty-mypy-session-{_run_id()}"
    shutil.rmtree(base, ignore_errors=True)


def worker_id() -> str:
    return os.environ.get("PYTEST_XDIST_WORKER", "main")


def set_static_batch_enabled(enabled: bool) -> None:
    global _STATIC_BATCH_ENABLED
    _STATIC_BATCH_ENABLED = enabled
    # Persist across xdist workers in case a worker imports test_static late.
    marker = session_dir() / "static-batch-enabled"
    if enabled:
        marker.write_text("1", encoding="utf-8")
    elif marker.exists():
        marker.unlink(missing_ok=True)


def is_static_batch_enabled() -> bool:
    if _STATIC_BATCH_ENABLED:
        return True
    return (session_dir() / "static-batch-enabled").exists()


def _sanitize_key(key: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in key)


def flags_digest(flags: Sequence[str]) -> str:
    return hashlib.md5(" ".join(flags).encode("utf-8")).hexdigest()[:12]


def get_seed_cache(
    key: str,
    *,
    imports: Iterable[str] = DEFAULT_IMPORTS,
    config_text: str = DEFAULT_CONFIG,
    flags: Sequence[str] = (),
    env_extra: Mapping[str, str] | None = None,
) -> Path:
    """Build (once per session across all workers) and return a base mypy cache."""
    base = session_dir()
    safe_key = _sanitize_key(key)
    seed_dir = base / f"seed-{safe_key}"
    ready = base / f"seed-{safe_key}.ready"
    if ready.exists() and seed_dir.is_dir():
        return seed_dir

    lock_path = base / f"seed-{safe_key}.lock"
    with lock_path.open("a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        if ready.exists() and seed_dir.is_dir():
            return seed_dir

        shutil.rmtree(seed_dir, ignore_errors=True)
        src_dir = base / f"seed-{safe_key}-src"
        shutil.rmtree(src_dir, ignore_errors=True)
        src_dir.mkdir(parents=True, exist_ok=True)

        warmup_py = src_dir / "_numty_seed_warmup.py"
        warmup_py.write_text("\n".join(imports) + "\n", encoding="utf-8")
        cfg_file = src_dir / "mypy.ini"
        cfg_file.write_text(config_text, encoding="utf-8")

        env = {**os.environ, "PYTHONPATH": str(ROOT)}
        env.pop("NUMTY_INFER_EXPORT", None)
        if env_extra:
            for k, v in env_extra.items():
                if v == "":
                    env.pop(k, None)
                else:
                    env[k] = v

        tmp_cache = base / f"seed-{safe_key}.tmp"
        shutil.rmtree(tmp_cache, ignore_errors=True)
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "mypy",
                "--config-file",
                str(cfg_file),
                "--cache-dir",
                str(tmp_cache),
                *flags,
                str(warmup_py),
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert proc.returncode in (0, 1), (
            f"seed cache {key!r} failed (rc={proc.returncode}):\n"
            f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
        )
        if tmp_cache.exists():
            os.replace(tmp_cache, seed_dir)
        else:
            seed_dir.mkdir(parents=True, exist_ok=True)
        ready_tmp = base / f"seed-{safe_key}.ready.tmp"
        ready_tmp.write_text("1", encoding="utf-8")
        os.replace(ready_tmp, ready)
        return seed_dir


def default_numpy_seed() -> Path:
    return get_seed_cache("default-numpy", imports=DEFAULT_IMPORTS, config_text=DEFAULT_CONFIG)


def seed_cache_dir(dest: Path, seed: Path) -> Path:
    """Copy a seed cache into ``dest`` (never hardlinks: SQLite writes in place)."""
    if seed.is_dir():
        shutil.copytree(seed, dest, dirs_exist_ok=True)
    return dest


def ensure_seeded_dir(dest: Path, seed: Path) -> Path:
    """Seed ``dest`` from ``seed`` only if ``dest`` does not already hold a cache."""
    if not (dest / "CACHEDIR.TAG").exists() and not any(dest.glob("3.*/*.db")):
        seed_cache_dir(dest, seed)
    return dest


def worker_cache(name: str, seed: Path) -> Path:
    """Return a per-worker writable cache dir, seeded once from ``seed``."""
    cache = session_dir() / f"worker-{worker_id()}" / _sanitize_key(name)
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        seed_cache_dir(cache, seed)
    return cache


def _parse_batch_output(
    stdout: str,
    shard_files: Sequence[Path],
    cwd: Path,
) -> dict[str, tuple[int, str]]:
    by_prefix: dict[str, str] = {}
    for f in shard_files:
        by_prefix[str(f)] = f.name
        by_prefix[str(f.resolve())] = f.name
        try:
            by_prefix[f.relative_to(cwd).as_posix()] = f.name
        except ValueError:
            pass

    per_file: dict[str, list[str]] = {f.name: [] for f in shard_files}
    for line in stdout.splitlines():
        prefix = line.split(":", 1)[0]
        fname = by_prefix.get(prefix)
        if fname is not None:
            per_file[fname].append(line)

    out: dict[str, tuple[int, str]] = {}
    for f in shard_files:
        lines = per_file[f.name]
        n_errors = sum(1 for line in lines if ": error:" in line)
        if n_errors == 0:
            body = "".join(line + "\n" for line in lines) + "Success: no issues found in 1 source file\n"
            out[f.name] = (0, body)
        else:
            plural = "s" if n_errors != 1 else ""
            body = (
                "".join(line + "\n" for line in lines)
                + f"Found {n_errors} error{plural} in 1 file (checked 1 source file)\n"
            )
            out[f.name] = (1, body)
    return out


def run_sharded_batch(
    batch_id: str,
    files: Sequence[Path],
    *,
    seed: Path,
    flags: Sequence[str] = (),
    env_extra: Mapping[str, str] | None = None,
    cwd: Path = ROOT,
    max_shards: int = 4,
    hide_error_context: bool = False,
) -> dict[str, tuple[int, str]]:
    """Run mypy once per session across all workers on ``files`` in parallel shards."""
    if not files:
        return {}

    base = session_dir()
    safe_id = _sanitize_key(batch_id)
    json_path = base / f"batch-{safe_id}.json"
    if json_path.exists():
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        return {k: (int(v[0]), str(v[1])) for k, v in raw.items()}

    lock_path = base / f"batch-{safe_id}.lock"
    with lock_path.open("a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        if json_path.exists():
            raw = json.loads(json_path.read_text(encoding="utf-8"))
            return {k: (int(v[0]), str(v[1])) for k, v in raw.items()}

        if len(files) <= 8:
            n_shards = 1
        else:
            n_shards = min(max_shards, max(1, os.cpu_count() or 2), max(1, len(files) // 4))
        shards: list[list[Path]] = [list(files[i::n_shards]) for i in range(n_shards)]

        env = {**os.environ, "PYTHONPATH": str(ROOT)}
        env.pop("NUMTY_INFER_EXPORT", None)
        if env_extra:
            for k, v in env_extra.items():
                if v == "":
                    env.pop(k, None)
                else:
                    env[k] = v

        extra_flags = list(flags)
        if hide_error_context:
            extra_flags.append("--hide-error-context")

        def _run_shard(idx_files: tuple[int, list[Path]]) -> dict[str, tuple[int, str]]:
            idx, shard_files = idx_files
            shard_cache = base / f"batch-{safe_id}-shard-{idx}"
            shutil.rmtree(shard_cache, ignore_errors=True)
            try:
                seed_cache_dir(shard_cache, seed)
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "mypy",
                        "--cache-dir",
                        str(shard_cache),
                        *extra_flags,
                        *map(str, shard_files),
                    ],
                    cwd=cwd,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=600,
                )
                assert proc.returncode in (0, 1), (
                    f"batched mypy shard {batch_id}[{idx}] exited with {proc.returncode}\n"
                    f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
                )
                return _parse_batch_output(proc.stdout, shard_files, cwd)
            finally:
                shutil.rmtree(shard_cache, ignore_errors=True)

        results: dict[str, tuple[int, str]] = {}
        if n_shards == 1:
            results.update(_run_shard((0, shards[0])))
        else:
            with ThreadPoolExecutor(max_workers=n_shards) as pool:
                for shard_res in pool.map(_run_shard, enumerate(shards)):
                    results.update(shard_res)

        tmp_json = base / f"batch-{safe_id}.json.tmp"
        tmp_json.write_text(
            json.dumps({k: [v[0], v[1]] for k, v in results.items()}),
            encoding="utf-8",
        )
        os.replace(tmp_json, json_path)
        return results
