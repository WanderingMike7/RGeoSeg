from __future__ import annotations

import argparse
from pathlib import Path

from dataset_cui import CUIVolumeDataset, read_case_list
from evaluate import evaluate_dataset, write_evaluation
from runtime import build_models, config_path, get_device, load_config, load_inference_checkpoint, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description="Validate or test CRLN 3D U-Net on a teeth HDF5 dataset")
    parser.add_argument("--config", required=True, help="Path to a JSON configuration")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint; defaults to output_dir/checkpoints/best.pt")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--no-save-nifti", action="store_true", help="Do not write image/GT/prediction NIfTI files")
    parser.add_argument("--student", action="store_true", help="Evaluate student weights instead of EMA teacher weights")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    seed_everything(int(config["seed"]), True)
    device = get_device(config)
    output_dir = config_path(config, "output_dir")
    checkpoint_path = (
        Path(args.checkpoint).expanduser().resolve()
        if args.checkpoint
        else output_dir / "checkpoints" / "best.pt"
    )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    data_root = config_path(config, "data_root")
    list_name = config.get("val_list", "val.txt") if args.split == "val" else config.get("test_list", "test.txt")
    case_ids = read_case_list(data_root / list_name)
    dataset = CUIVolumeDataset(data_root / "data", case_ids)
    model, rectifier = build_models(config, device)
    checkpoint = load_inference_checkpoint(checkpoint_path, model, rectifier, use_teacher=not args.student)
    model.to(device).eval()
    rectifier.to(device).eval()

    result_dir = output_dir / "evaluation" / args.split
    nifti_dir = None if args.no_save_nifti else result_dir / "nifti"
    summary, cases = evaluate_dataset(model, rectifier, dataset, device, config, nifti_dir)
    metadata = {
        "checkpoint": str(checkpoint_path),
        "weights": "student" if args.student else "teacher",
        "epoch": checkpoint.get("epoch"),
        "global_step": checkpoint.get("global_step"),
        "split": args.split,
    }
    write_evaluation(result_dir / "metrics.json", summary, cases, metadata)
    print("Evaluation summary:")
    for key, value in summary.items():
        print(f"  {key}: {value:.6f}")


if __name__ == "__main__":
    main()
