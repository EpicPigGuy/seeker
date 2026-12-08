"""Export best.pt to an RKNN folder for the Orange Pi.

Run this on an x86-64 Linux PC (Ultralytics does not support exporting on the
Pi / ARM). Then copy the whole output folder to the Pi next to webgui.py:

    python export_rknn.py --model best.pt --target rk3588
    scp -r best_rknn_model orangepi@<pi-ip>:~/camera/

webgui.py picks up ./best_rknn_model automatically on a Rockchip board.

The export size is baked into the model. Smaller = faster:  --imgsz 640 (default),
480 or 416 are good tradeoffs once the 640 model is working.
"""
import argparse
import platform
import sys
from pathlib import Path

from ultralytics import YOLO

SUPPORTED_TARGETS = [
    "rk3588", "rk3576", "rk3566", "rk3568", "rk3562", "rk2118", "rv1126b",
    "rv1103", "rv1106", "rv1103b", "rv1106b",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="best.pt", help="Path to the trained .pt weights.")
    parser.add_argument("--target", default="rk3588", choices=SUPPORTED_TARGETS)
    parser.add_argument(
        "--quantize", type=int, default=None, choices=[8, 16],
        help="16 (default for FP16-capable targets) or 8 for INT8 (needs --data). "
             "rv1103/rv1106 variants are INT8-only.",
    )
    parser.add_argument(
        "--data", default=None,
        help="Dataset YAML used to calibrate INT8. Required with --quantize 8: "
             "without it Ultralytics silently calibrates on coco8 and accuracy suffers.",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Multiple of 32. Baked into the model.")
    return parser.parse_args()


def verify_export(out_dir: Path) -> list[str]:
    """Return a list of problems with the exported folder (empty = looks good)."""
    problems = []
    if not out_dir.is_dir():
        return [f"{out_dir} is not a folder"]
    if not out_dir.name.endswith("_rknn_model"):
        problems.append(f"folder name '{out_dir.name}' must end in '_rknn_model' or webgui.py won't treat it as RKNN")
    if not list(out_dir.glob("*.rknn")):
        problems.append("no .rknn file inside the folder")
    if not (out_dir / "metadata.yaml").exists():
        problems.append("metadata.yaml is missing (class names / image size are read from it)")
    return problems


def main():
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if args.imgsz % 32:
        sys.exit(f"--imgsz must be a multiple of 32 (got {args.imgsz}).")
    if args.quantize == 8 and not args.data:
        sys.exit("--quantize 8 needs --data <dataset.yaml> for calibration (otherwise it calibrates on coco8).")
    if platform.machine().lower() not in ("x86_64", "amd64") or platform.system() != "Linux":
        print(f"WARNING: this is {platform.system()} {platform.machine()}, not x86-64 Linux. "
              "Ultralytics RKNN export is only supported on x86-64 Linux and will likely fail here.")

    model = YOLO(str(model_path))
    export_kwargs = {"format": "rknn", "name": args.target, "imgsz": args.imgsz}
    if args.quantize is not None:
        export_kwargs["quantize"] = args.quantize
    if args.data is not None:
        export_kwargs["data"] = args.data

    out_path = Path(model.export(**export_kwargs))
    problems = verify_export(out_path)
    if problems:
        print("\nExport finished but the output looks wrong:")
        for problem in problems:
            print(f"  - {problem}")
        sys.exit(1)

    print(f"\nExported RKNN model to: {out_path}  (target {args.target}, imgsz {args.imgsz})")
    print("Copy that whole folder to the Orange Pi next to webgui.py, then just run:")
    print("    python webgui.py")
    print(f"(or explicitly: python webgui.py --model {out_path.name})")
    print("The rknn runtime on the Pi must match the toolkit version used here; if you see")
    print("'Invalid RKNN model version', replace /usr/lib/librknnrt.so on the Pi with the matching file.")


if __name__ == "__main__":
    main()
