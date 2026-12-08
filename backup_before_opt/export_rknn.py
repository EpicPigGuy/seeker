import argparse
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
        help="16 (default for FP16-capable targets) or 8 for INT8. "
             "rv1103/rv1106 variants are INT8-only.",
    )
    parser.add_argument(
        "--data", default=None,
        help="Dataset YAML for INT8 calibration (required in practice for good "
             "INT8 accuracy; omit for FP16).",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    return parser.parse_args()


def main():
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = YOLO(str(model_path))
    export_kwargs = {"format": "rknn", "name": args.target, "imgsz": args.imgsz}
    if args.quantize is not None:
        export_kwargs["quantize"] = args.quantize
    if args.data is not None:
        export_kwargs["data"] = args.data

    out_path = model.export(**export_kwargs)
    print(f"\nExported RKNN model to: {out_path}")
    print("Copy that whole folder to the Orange Pi, then run:")
    print(f"    python main_optimized.py --model {Path(out_path).name} --v4l2 --no-chart")


if __name__ == "__main__":
    main()
