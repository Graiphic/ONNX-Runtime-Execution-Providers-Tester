"""Identity and recovery for the incremental typed coverage journal."""

from contextlib import contextmanager
import hashlib
import json
import os
import time


RESTART_AFTER_DEVICE_ERROR = 75


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def read_manifest(fixtures):
    inventory = json.loads((fixtures / "inventory.json").read_bytes())
    records = [json.loads(line) for line in (fixtures / "fixtures.jsonl").read_bytes().splitlines() if line.strip()]
    identities = {record["id"]: digest_bytes(canonical_json(record)) for record in records}
    if len(identities) != len(records) or len(records) != inventory["fixture_count"]:
        raise ValueError("Fixture inventory count or unique IDs differ from the manifest")
    return inventory, records, identities


def write_atomic(path, value):
    temporary = path.with_suffix(path.suffix + ".new")
    temporary.write_bytes(canonical_json(value) + b"\n")
    for attempt in range(10):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 9:
                raise
            # A Windows reader can briefly block replacement of the current-phase marker.
            time.sleep(0.02)


@contextmanager
def lock_output(output, wait_seconds=0):
    output.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + wait_seconds
    with (output / "run.lock").open("a+b") as lock:
        while True:
            lock.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except (PermissionError, BlockingIOError) as error:
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Another process is using the output directory: {output}") from error
                time.sleep(0.10)
        yield


def completed_rows(path, identities, run_id):
    if not path.exists():
        return []
    data = path.read_bytes()
    end = data.rfind(b"\n") + 1
    rows = [json.loads(line) for line in data[:end].splitlines()]
    seen = set()
    for row in rows:
        key = row["id"]
        if (key in seen or key not in identities or row.get("fixture_sha256") != identities[key]
                or row.get("run_sha256") != run_id):
            raise ValueError(f"Result journal does not match this run or contains a duplicate case: {key}")
        seen.add(key)
    if end != len(data):
        # A terminated writer can leave one uncommitted line. A complete row always ends in LF.
        with path.open("r+b") as journal:
            journal.truncate(end)
    return rows


def prepare_output(output, configuration, identities):
    metadata = output / "environment.json"
    results = output / "results.jsonl"
    manifest = {**configuration, "run_sha256": digest_bytes(canonical_json(configuration))}
    if metadata.exists():
        if json.loads(metadata.read_bytes()) != manifest:
            raise ValueError("The fixture manifest or runtime configuration changed. Choose a new output directory.")
    elif results.exists() and results.stat().st_size:
        raise ValueError("Previous results have no matching run identity. Choose a new output directory.")
    else:
        write_atomic(metadata, manifest)
    rows = completed_rows(results, identities, manifest["run_sha256"])
    return manifest["run_sha256"], {row["id"] for row in rows}


def record_interruption(fixtures, output, status, exit_code, detail):
    # Windows can retain byte-range locks briefly after a worker is terminated.
    with lock_output(output, wait_seconds=30):
        _, _, identities = read_manifest(fixtures)
        manifest = json.loads((output / "environment.json").read_bytes())
        if manifest["fixture_manifest_sha256"] != digest_bytes(canonical_json(identities)):
            raise ValueError("The fixture manifest changed while the worker was running")
        journal = output / "results.jsonl"
        marker = output / "current.json"
        case = json.loads(marker.read_bytes())
        rows = completed_rows(journal, identities, manifest["run_sha256"])
        key = case["id"]
        if case["run_sha256"] != manifest["run_sha256"] or case["fixture_sha256"] != identities.get(key):
            raise ValueError("The interrupted fixture does not match the current run")
        if not any(row["id"] == key for row in rows):
            case.pop("started_monotonic_ns", None)
            case.update(status=status, executed=False, worker_exit_code=exit_code & 0xFFFFFFFF, detail=detail)
            with journal.open("ab") as file:
                file.write(canonical_json(case) + b"\n")
        marker.unlink()
        return key
