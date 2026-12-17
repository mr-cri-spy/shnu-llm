"""Copy checkpoints to persistent storage *while training runs*, optionally uploading them.

Free GPU sessions (Kaggle, Colab) lose their local disk when they end. :class:`CheckpointMirror`
watches a run's checkpoint directory (``<out_dir>/checkpoints``) and copies every complete
``checkpoint_*.pt`` into ``persist_dir`` as soon as it appears or changes:

* :func:`shnu_llm.training.save_checkpoint` writes ``*.tmp`` then renames, so any
  ``checkpoint_*.pt`` the mirror opens is complete; ``*.tmp`` files are ignored;
* each copy is staged, hashed, fsynced and renamed into place, then listed in ``MANIFEST.json``
  and ``SHA256SUMS`` with its SHA-256;
* numbered step checkpoints are **never overwritten or deleted**, even after the training loop
  prunes them from the run directory. ``checkpoint_latest.pt`` and ``checkpoint_best.pt`` are
  replaced only by a newer, fully copied version;
* an optional :class:`KaggleDatasetUploader` pushes ``persist_dir`` as a new version of a
  **private** Kaggle dataset after each update;
* the mirror never touches the run directory and never raises into the training loop; every
  action is appended to ``PERSIST_LOG.jsonl``.

``persist_dir`` must be durable storage (a mounted Drive folder, or a directory that the uploader
pushes to Kaggle). The mirror cannot tell a durable folder from session disk.

Usage around :func:`shnu_llm.training.train`::

    mirror = CheckpointMirror(f"{cfg.out_dir}/checkpoints", persist_dir, uploader).open()
    mirror.start()
    try:
        train(model, datasets, cfg, device)
    finally:
        mirror.stop()          # final copy + upload
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Optional

LOG_FILE = "PERSIST_LOG.jsonl"
MANIFEST_FILE = "MANIFEST.json"
SUMS_FILE = "SHA256SUMS"
KAGGLE_METADATA = "dataset-metadata.json"
_REPLACEABLE = {"checkpoint_latest.pt", "checkpoint_best.pt"}
_CKPT = re.compile(r"^checkpoint_[A-Za-z0-9_]+\.pt$")
_STEP = re.compile(r"step_(\d+)")
_DATASET_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}/[a-z0-9][a-z0-9-]{2,49}$")
_FAILURE = re.compile(r"\b(error|unauthorized|forbidden|not found|denied|invalid)\b", re.I)
_EXISTS = re.compile(r"already exists|already in use", re.I)


class PersistError(RuntimeError):
    pass


def _utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _fsync_dir(directory: Path) -> None:
    try:
        fd = os.open(str(directory), os.O_RDONLY)
    except OSError:  # pragma: no cover
        return
    try:
        os.fsync(fd)
    except OSError:  # pragma: no cover
        pass
    finally:
        os.close(fd)


def _copy_and_hash(src: Path, dst: Path) -> str:
    digest = hashlib.sha256()
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        for chunk in iter(lambda: fin.read(1 << 22), b""):
            digest.update(chunk)
            fout.write(chunk)
        fout.flush()
        os.fsync(fout.fileno())
    return digest.hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_atomic(dst: Path, text: str) -> None:
    tmp = dst.with_name(dst.name + ".partial")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, dst)
    _fsync_dir(dst.parent)


class KaggleDatasetUploader:
    """Upload a flat directory as a **private** Kaggle dataset, one version per call.

    Needs the ``kaggle`` CLI and credentials (``KAGGLE_USERNAME``/``KAGGLE_KEY`` from notebook
    secrets, ``~/.kaggle/kaggle.json`` or ``KAGGLE_API_TOKEN``). ``--public`` is never passed.

    The first upload creates the dataset. If the slug already exists, the uploader **refuses** to
    add versions to it unless ``allow_existing=True``: an existing dataset may be public, and the
    uploader cannot check its visibility. Kaggle returns no file hashes, so an upload is recorded
    as *accepted*, not verified; verify downloads against ``SHA256SUMS``.
    """

    kind = "kaggle_dataset"

    def __init__(self, dataset_id: str, title: str = "SHNU-LLM checkpoints",
                 license_name: str = "other", allow_existing: bool = False,
                 cli: str = "kaggle", timeout_seconds: float = 3600.0):
        if not _DATASET_ID.match(dataset_id):
            raise PersistError(f"invalid Kaggle dataset id {dataset_id!r}: expected 'owner/slug'")
        if not 6 <= len(title) <= 50:
            raise PersistError("Kaggle dataset titles must be 6-50 characters")
        self.dataset_id, self.title, self.license_name = dataset_id, title, license_name
        self.allow_existing, self.cli, self.timeout = allow_existing, cli, timeout_seconds
        self.created = False

    def describe(self) -> dict:
        return {"kind": self.kind, "dataset_id": self.dataset_id, "visibility": "private",
                "allow_existing": self.allow_existing}

    def preflight(self) -> Optional[str]:
        """A problem description, or None when uploading looks possible. Never prints secrets."""
        if shutil.which(self.cli) is None:
            return f"'{self.cli}' command not found (pip install kaggle)"
        has_env = os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")
        has_file = (Path.home() / ".kaggle" / "kaggle.json").is_file()
        if not (has_env or has_file or os.environ.get("KAGGLE_API_TOKEN")):
            return "no Kaggle credentials (add KAGGLE_USERNAME and KAGGLE_KEY as notebook secrets)"
        return None

    def prepare(self, persist_dir: Path) -> None:
        meta = {"title": self.title, "id": self.dataset_id, "licenses": [{"name": self.license_name}]}
        _write_atomic(persist_dir / KAGGLE_METADATA, json.dumps(meta, indent=2) + "\n")

    def _run(self, args: list) -> dict:
        started = time.perf_counter()
        try:
            proc = subprocess.run([self.cli, *args], capture_output=True, text=True, timeout=self.timeout)
            output = (proc.stdout + proc.stderr).strip()
            ok, code = proc.returncode == 0 and not _FAILURE.search(output), proc.returncode
        except (OSError, subprocess.SubprocessError) as exc:
            output, ok, code = f"{type(exc).__name__}: {exc}", False, None
        # log only the first command words and a short tail; credentials are never in argv
        return {"ok": ok, "returncode": code, "command": [self.cli, *args[:2]],
                "seconds": round(time.perf_counter() - started, 1), "output_tail": output[-400:]}

    def upload(self, persist_dir: Path, message: str) -> dict:
        if self.created:
            return self._run(["datasets", "version", "-p", str(persist_dir), "-m", message, "-q"])
        result = self._run(["datasets", "create", "-p", str(persist_dir), "-q"])
        if not result["ok"] and _EXISTS.search(result["output_tail"]):
            if not self.allow_existing:
                result["refused"] = ("dataset already exists and its visibility cannot be checked; "
                                     "use a new slug, or pass allow_existing=True after confirming it is private")
                return result
            result = self._run(["datasets", "version", "-p", str(persist_dir), "-m", message, "-q"])
        self.created = self.created or result["ok"]
        return result


class CheckpointMirror:
    """Mirror ``checkpoint_*.pt`` files from ``ckpt_dir`` into ``persist_dir`` (see module doc)."""

    def __init__(self, ckpt_dir, persist_dir, uploader: Optional[KaggleDatasetUploader] = None,
                 poll_seconds: float = 15.0, retry_after_seconds: float = 120.0,
                 max_consecutive_failures: int = 5,
                 validator: Optional[Callable[[Path], bool]] = None):
        self.ckpt_dir, self.persist_dir = Path(ckpt_dir), Path(persist_dir)
        self.uploader, self.poll_seconds = uploader, poll_seconds
        self.retry_after_seconds, self.max_consecutive_failures = retry_after_seconds, max_consecutive_failures
        self.validator = validator          # optional extra check on the staged copy (e.g. torch.load)
        self.manifest: dict = {}            # file -> {sha256, bytes, step, copied_utc}
        self._source_stat: dict = {}        # file -> (size, mtime_ns) of the source last copied
        self.uploads: list = []
        self.errors: list = []
        self._pending_upload = False
        self._index_dirty = False          # manifest/SHA256SUMS need rewriting
        self._failures, self._last_failure = 0, 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ---------------------------------------------------------------- lifecycle
    def open(self) -> "CheckpointMirror":
        """Create ``persist_dir``; a non-empty one is refused so earlier copies are never overwritten."""
        if self.persist_dir.exists() and any(self.persist_dir.iterdir()):
            raise PersistError(f"{self.persist_dir} is not empty; use a new persist directory")
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        if self.uploader is not None:
            self.uploader.prepare(self.persist_dir)
        self._log("open", ckpt_dir=str(self.ckpt_dir), persist_dir=str(self.persist_dir),
                  uploader=self.uploader.describe() if self.uploader else None)
        return self

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="shnu-checkpoint-mirror", daemon=True)
            self._thread.start()

    def stop(self, final_sync: bool = True) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(30.0, self.poll_seconds * 3))
        if final_sync:
            self._safe(lambda: self.sync_once(force_upload=True))
        self._safe(lambda: self._log("stop"))
        return self.status()

    def _loop(self) -> None:
        while not self._stop.wait(self.poll_seconds):
            self._safe(self.sync_once)

    def _safe(self, fn):
        try:
            return fn()
        except Exception as exc:  # never let the mirror break training
            self.errors.append(f"{type(exc).__name__}: {exc}"[:300])
            try:
                self._log("error", error=self.errors[-1])
            except OSError:
                pass
            return None

    # ---------------------------------------------------------------- sync
    def sync_once(self, force_upload: bool = False) -> dict:
        with self._lock:
            copied = []
            names = sorted(p.name for p in self.ckpt_dir.glob("checkpoint_*.pt")) if self.ckpt_dir.is_dir() else []
            for name in names:
                if not _CKPT.match(name):
                    continue
                outcome = self._copy(name)
                if outcome == "copied":
                    copied.append(name)
            if self._index_dirty:
                self._write_manifest()        # retried on the next poll if this raises
                self._index_dirty = False
            upload = self._maybe_upload(force_upload, f"{len(self.manifest)} checkpoints; "
                                        f"latest copy {copied[-1] if copied else '-'}")
            return {"utc": _utc(), "copied": copied, "upload": upload, "persisted": sorted(self.manifest)}

    def _copy(self, name: str) -> str:
        src = self.ckpt_dir / name
        try:
            st = src.stat()
        except FileNotFoundError:
            return "missing"
        stat_key = (st.st_size, st.st_mtime_ns)
        if self._source_stat.get(name) == stat_key:
            return "unchanged"
        dst = self.persist_dir / name
        if name not in _REPLACEABLE and name in self.manifest:   # only a verified copy is kept
            self._source_stat[name] = stat_key
            self._log("kept_existing", file=name, reason="step checkpoints are never overwritten")
            return "kept"
        started = time.perf_counter()
        stage = dst.with_name(name + ".incoming")
        try:
            digest = _copy_and_hash(src, stage)
            if self.validator is not None and not self.validator(stage):
                self._source_stat[name] = stat_key  # don't recopy the same bad file every poll
                self._log("rejected", file=name, sha256=digest, reason="validator failed")
                return "rejected"
            os.replace(stage, dst)
            _fsync_dir(self.persist_dir)
        finally:
            if stage.exists():  # only the mirror's own staging file
                stage.unlink()
        if _sha256(dst) != digest:
            raise PersistError(f"persisted copy of {name} does not match the bytes copied")
        step = _STEP.search(name)
        self.manifest[name] = {"sha256": digest, "bytes": dst.stat().st_size,
                               "step": int(step.group(1)) if step else None, "copied_utc": _utc()}
        self._source_stat[name] = stat_key
        self._index_dirty = self._pending_upload = True   # before the log write, which can fail
        self._log("copied", file=name, sha256=digest, bytes=self.manifest[name]["bytes"],
                  seconds=round(time.perf_counter() - started, 2))
        return "copied"

    def _write_manifest(self) -> None:
        _write_atomic(self.persist_dir / MANIFEST_FILE,
                      json.dumps({"updated_utc": _utc(), "files": self.manifest}, indent=2) + "\n")
        _write_atomic(self.persist_dir / SUMS_FILE,
                      "".join(f"{m['sha256']}  {n}\n" for n, m in sorted(self.manifest.items())))

    def _maybe_upload(self, forced: bool, message: str) -> Optional[dict]:
        if self.uploader is None or not (self._pending_upload or (forced and self.manifest and not self.uploads)):
            return None
        if not forced and self._failures:
            if self._failures >= self.max_consecutive_failures:
                return None
            if time.monotonic() - self._last_failure < self.retry_after_seconds:
                return None
        result = self.uploader.upload(self.persist_dir, message)
        result["utc"] = _utc()
        self.uploads.append(result)
        if result["ok"]:
            self._pending_upload, self._failures = False, 0
        else:
            self._failures += 1
            self._last_failure = time.monotonic()
        self._log("upload", **result)
        return result

    # ---------------------------------------------------------------- reporting
    def verify(self) -> dict:
        """Re-hash every persisted copy against the manifest."""
        with self._lock:
            bad = [n for n, m in self.manifest.items()
                   if not (self.persist_dir / n).is_file() or _sha256(self.persist_dir / n) != m["sha256"]]
            return {"checked": len(self.manifest), "mismatched": bad, "ok": not bad}

    def status(self) -> dict:
        last = self.uploads[-1] if self.uploads else None
        return {"persist_dir": str(self.persist_dir), "persisted": dict(self.manifest),
                "uploads": len(self.uploads), "last_upload_ok": last["ok"] if last else None,
                "errors": self.errors[-5:]}

    def _log(self, event: str, **fields) -> None:
        line = json.dumps({"utc": _utc(), "event": event, **fields}, default=str)
        with open(self.persist_dir / LOG_FILE, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def mirror_for_training(ckpt_dir, persist_dir=None, kaggle_dataset: Optional[str] = None,
                        allow_existing: bool = False, poll_seconds: float = 15.0) -> Optional[CheckpointMirror]:
    """Build and open a started mirror for a training launcher, or None when persistence is off.

    Fails fast, before any training step, if the arguments are inconsistent or the Kaggle upload
    cannot work (missing CLI or credentials), so a long run never starts without the storage the
    operator asked for.
    """
    if persist_dir is None:
        if kaggle_dataset:
            raise PersistError("a Kaggle dataset needs a persist directory to upload from")
        return None
    if Path(persist_dir).resolve() == Path(ckpt_dir).resolve():
        raise PersistError("the persist directory must differ from the run's checkpoint directory")
    uploader = None
    if kaggle_dataset:
        uploader = KaggleDatasetUploader(kaggle_dataset, allow_existing=allow_existing)
        problem = uploader.preflight()
        if problem:
            raise PersistError(f"Kaggle upload not possible: {problem}")
    mirror = CheckpointMirror(ckpt_dir, persist_dir, uploader, poll_seconds=poll_seconds).open()
    mirror.start()
    return mirror
