"""Run one manifest in a restartable ONNX Runtime worker on Windows."""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


CUDA = "CUDAExecutionProvider"
TRT = "TensorrtExecutionProvider"
NATIVE_EXIT_CODES = {0xC0000005, 0xC0000409, 0xC0000374, 0xC000001D, 0xC00000FD, 0x40000015}
TIMEOUT_SECONDS = 120


def runtime_context(args):
    context = {"worker_timeout_seconds": TIMEOUT_SECONDS, "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if args.provider in {CUDA, TRT}:
        directories = [args.cuda_dlls, args.cudnn_dlls, args.tensorrt_dlls]
        libraries = [(path.name, stat.st_size, stat.st_mtime_ns) for directory in directories if directory
                     for path in sorted(directory.glob("*.dll")) if (stat := path.stat())]
        context["dll_inventory_sha256"] = hashlib.sha256(json.dumps(libraries).encode()).hexdigest()
        try:
            gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"], timeout=15)
        except (OSError, subprocess.SubprocessError):
            gpu = b""
        context["gpu_identity_sha256"] = hashlib.sha256(gpu).hexdigest() if gpu else None
    return context


def load_libraries(args):
    if args.provider == "OpenVINOExecutionProvider":
        from onnxruntime.tools.add_openvino_win_libs import add_openvino_libs_to_path

        add_openvino_libs_to_path()
    if args.provider not in {CUDA, TRT}:
        return []

    import onnxruntime as ort

    directories = [args.cuda_dlls, args.cudnn_dlls]
    if args.provider == TRT:
        directories.append(args.tensorrt_dlls)
    if any(directory is None or not directory.is_dir() for directory in directories):
        raise ValueError("Every required GPU DLL directory must be supplied and exist")
    handles = [os.add_dll_directory(str(directory)) for directory in directories]
    os.environ["PATH"] = os.pathsep.join(map(str, (*directories, os.environ["PATH"])))
    ort.preload_dlls(cuda=True, cudnn=False, directory=str(args.cuda_dlls))
    ort.preload_dlls(cuda=False, cudnn=True, directory=str(args.cudnn_dlls))
    if args.provider == TRT:
        plugins = ctypes.WinDLL(str(args.tensorrt_dlls / "nvinfer_plugin_10.dll"))
        plugins.initLibNvInferPlugins.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        plugins.initLibNvInferPlugins.restype = ctypes.c_bool
        if not plugins.initLibNvInferPlugins(None, b""):
            raise RuntimeError("TensorRT standard plugin registration failed")
        handles.append(plugins)
    return handles


def run_worker(args):
    handles = load_libraries(args)
    sys.path.insert(0, str(args.source))
    from typed_coverage import run
    from typed_state import RESTART_AFTER_DEVICE_ERROR

    try:
        if run(args.fixtures, args.output, args.provider, runtime_context=runtime_context(args),
               restart_on_device_error=args.provider == "DmlExecutionProvider"):
            return RESTART_AFTER_DEVICE_ERROR
    finally:
        for handle in handles:
            if hasattr(handle, "close"):
                handle.close()


def follow_worker(child, marker, log, launched):
    while child.poll() is None:
        try:
            child.wait(3)
        except subprocess.TimeoutExpired:
            try:
                started = json.loads(marker.read_bytes())["started_monotonic_ns"]
            except FileNotFoundError:
                continue
            except PermissionError:
                # The worker may be replacing the marker while Windows opens it.
                # Python's file open can report EACCES without a Windows error code.
                if os.name != "nt":
                    raise
                continue
            if started < launched or time.monotonic_ns() - started <= TIMEOUT_SECONDS * 1_000_000_000:
                continue
            stopped = subprocess.run(["taskkill", "/F", "/T", "/PID", str(child.pid)], stdout=log, stderr=subprocess.STDOUT)
            if stopped.returncode and child.poll() is not None:
                return False
            stopped.check_returncode()
            child.wait(10)
            return True
    return False


def run_manifest(args):
    sys.path.insert(0, str(args.source))
    from typed_state import RESTART_AFTER_DEVICE_ERROR, record_interruption

    args.output.mkdir(parents=True, exist_ok=True)
    marker = args.output / "current.json"
    results = args.output / "results.jsonl"
    log_path = args.output / "run.log"
    command = [sys.executable, "-u", __file__, *sys.argv[1:], "--worker"]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    total = json.loads((args.fixtures / "inventory.json").read_bytes())["fixture_count"]
    last_progress = -1
    with log_path.open("ab") as log:
        for _ in range(total + 1):
            launched = time.monotonic_ns()
            with subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT) as child:
                timed_out = follow_worker(child, marker, log, launched)
            if child.returncode == 0:
                rows = [json.loads(row) for row in results.read_text(encoding="utf-8").splitlines()] if results.exists() else []
                if len({row["id"] for row in rows}) != total or len(rows) != total:
                    raise ValueError("Outcome count differs from the fixture manifest")
                print(f"Completed {total} fixtures in {results}")
                return
            if child.returncode == RESTART_AFTER_DEVICE_ERROR and not timed_out:
                rows = [json.loads(row) for row in results.read_bytes().splitlines()]
                if len(rows) <= last_progress or not rows[-1].get("provider_device_error"):
                    raise RuntimeError("Device recovery made no progress")
                last_progress = len(rows)
                print(f"{rows[-1]['id']}: {rows[-1]['provider_device_error']}, restarting the worker", flush=True)
                continue
            if not (timed_out or (child.returncode & 0xFFFFFFFF) in NATIVE_EXIT_CODES) or not marker.is_file():
                raise RuntimeError(f"Worker exited with code {child.returncode}. See {log_path}.")
            status = "FIXTURE_TIMEOUT" if timed_out else "PROCESS_TERMINATED"
            detail = (f"Worker did not finish the fixture within {TIMEOUT_SECONDS} seconds" if timed_out else
                      f"Worker exited with native status 0x{child.returncode & 0xFFFFFFFF:08X}")
            identifier = record_interruption(args.fixtures, args.output, status, child.returncode, detail)
            print(f"{identifier}: {status}, continuing with the next fixture", flush=True)
    raise RuntimeError(f"Restart limit reached. See {log_path}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", required=True, choices=["CPUExecutionProvider", CUDA, TRT, "DmlExecutionProvider", "OpenVINOExecutionProvider"])
    for name in ("source", "fixtures", "output", "cuda-dlls", "cudnn-dlls", "tensorrt-dlls"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve(), required=name in {"source", "fixtures", "output"})
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        raise SystemExit(run_worker(args))
    else:
        run_manifest(args)


if __name__ == "__main__":
    main()
