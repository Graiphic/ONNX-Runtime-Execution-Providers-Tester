# main.py
import argparse
import os

import onnx
import onnxruntime as ort

from inference import check_model_opset
from utils import (
    run_all_providers_and_generate_reports,
    run_selected_providers_and_generate_reports,
    configure_opset,
)
from report import generate_full_readme, generate_root_readme

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--eps", nargs="+", help="EP list (exact ORT names), e.g. CUDAExecutionProvider DnnlExecutionProvider")
    p.add_argument("--opsets", nargs="+", type=int, help="Opset versions to run, e.g. 20 22")
    p.add_argument("--test_file", default="test.txt")
    p.add_argument("--profiling_dir", default="profiling")
    p.add_argument("--models_dir", default="models")
    p.add_argument("--training", action="store_true", help="Also run the legacy training check on CPU/CUDA")
    return p.parse_args()

def main():
    args = parse_args()
    if args.eps and not set(args.eps).intersection(ort.get_available_providers()):
        print(f"[blocked] No requested provider is available in ORT {ort.__version__}: {', '.join(args.eps)}")
        return 1

    opsets = list(dict.fromkeys(args.opsets or [20]))
    supported = []
    for opset in opsets:
        try:
            check_model_opset(opset, ort)
        except Exception as error:
            print(f"[blocked] Model opset {opset}: ORT {ort.__version__} failed to load the compatibility probe: {error}")
            continue
        if opset > onnx.defs.onnx_opset_version():
            print(f"[blocked] Model opset {opset}: ONNX {onnx.__version__} has no schemas for this opset.")
            continue
        supported.append(opset)

    if not supported:
        return 1

    if args.eps:
        # Ne lance que les EP demandés (si dispos dans l'env)
        run_selected_providers_and_generate_reports(
            providers_to_run=args.eps,
            test_file=args.test_file,
            base_profiling_dir=args.profiling_dir,
            base_models_dir=args.models_dir,
            opsets=supported,
            enable_training=args.training,
        )
    else:
        for opset in supported:
            configure_opset(opset)
            run_all_providers_and_generate_reports(
                test_file=args.test_file,
                base_profiling_dir=os.path.join(args.profiling_dir, f"opset_{opset}"),
                base_models_dir=os.path.join(args.models_dir, f"opset_{opset}"),
                enable_training=args.training,
            )

    generate_full_readme(supported)
    generate_root_readme()
    return int(len(supported) != len(opsets))

if __name__ == "__main__":
    raise SystemExit(main())
