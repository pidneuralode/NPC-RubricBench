"""Durably retain finished batches and seal a portable JSONL file."""

import fcntl
import json
import os
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from itertools import islice
from pathlib import Path

from .records import canonical, checksum, digest, read_object


@contextmanager
def atomic_text(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as temporary:
        scratch = Path(temporary.name)
        try:
            yield temporary
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary.close()
            scratch.replace(path)
        finally:
            scratch.unlink(missing_ok=True)


def write_json(path, payload):
    with atomic_text(path) as target:
        json.dump(payload, target, ensure_ascii=False, indent=2, allow_nan=False)
        target.write("\n")


def batches(records, size):
    if size < 1:
        raise ValueError("batch size must be positive")
    iterator = iter(records)
    while chunk := list(islice(iterator, size)):
        yield chunk


def run_batches(directory, name, binding, jobs, process, batch_size, verify_inputs):
    """Resume only the same input/configuration and commit a batch as one transaction."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    output, manifest = directory / f"{name}.jsonl", directory / "manifest.json"
    runtime = directory / ".progress.sqlite3"
    signature = digest(canonical(binding))
    with (directory / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("a run is already writing this directory") from error
        if manifest.exists():
            prior = read_object(manifest.read_text(encoding="utf-8"))
            if (
                prior.get("binding_sha256") != signature
                or prior.get("file") != output.name
                or not output.is_file()
                or prior.get("file_sha256") != checksum(output)
            ):
                raise ValueError("completed run or input binding differs")
            runtime.unlink(missing_ok=True)
            return prior
        if output.exists() and not runtime.exists():
            raise ValueError("output exists without a run manifest or resume state")
        with closing(sqlite3.connect(runtime)) as db:
            with db:
                db.execute("CREATE TABLE IF NOT EXISTS binding (signature TEXT PRIMARY KEY)")
                db.execute(
                    "CREATE TABLE IF NOT EXISTS results (position INTEGER PRIMARY KEY, payload TEXT)"
                )
                db.execute("INSERT OR IGNORE INTO binding VALUES (?)", (signature,))
                if db.execute("SELECT signature FROM binding").fetchall() != [(signature,)]:
                    raise ValueError("resume input binding differs")
            count = db.execute("SELECT COUNT(*) FROM results").fetchone()[0]
            remaining = islice(iter(jobs), count, None)
            for chunk in batches(remaining, batch_size):
                records = list(process(chunk))
                if len(chunk) != len(records):
                    raise ValueError("inference returned the wrong number of results")
                with db:
                    db.executemany(
                        "INSERT INTO results VALUES (?, ?)",
                        ((offset, canonical(row)) for offset, row in enumerate(records, count)),
                    )
                count += len(records)
                print(f"{name}: persisted {count:,} rows", flush=True)
            if not count:
                raise ValueError("run has no applicable rows")
            verify_inputs()
            with atomic_text(output) as target:
                for (payload,) in db.execute("SELECT payload FROM results ORDER BY position"):
                    target.write(payload + "\n")
            receipt = {
                "binding": binding,
                "binding_sha256": signature,
                "file": output.name,
                "rows": count,
                "file_sha256": checksum(output),
            }
            write_json(manifest, receipt)
        runtime.unlink(missing_ok=True)
        return receipt
