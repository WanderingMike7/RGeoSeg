from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
from medpy import metric
from scipy import ndimage
from tqdm import tqdm


def _starts(length: int, patch: int, stride: int):
    if length <= patch:
        return [0]
    count = int(math.ceil((length - patch) / float(stride))) + 1
    return [min(index * stride, length - patch) for index in range(count)]


def _largest_component(mask: np.ndarray) -> np.ndarray:
    components, count = ndimage.label(mask)
    if count == 0:
        return mask
    sizes = ndimage.sum(mask, components, range(1, count + 1))
    return components == (int(np.argmax(sizes)) + 1)


@torch.no_grad()
def sliding_window_predict(
    model: torch.nn.Module,
    rectifier: torch.nn.Module,
    image: np.ndarray,
    device: torch.device,
    patch_size: Sequence[int],
    stride: Sequence[int],
    inference_batch_size: int,
    amp: bool,
    use_rectifier: bool = True,
    keep_largest_component: bool = False,
) -> np.ndarray:
    original_shape = image.shape
    padding = []
    for dimension, patch in zip(original_shape, patch_size):
        amount = max(int(patch) - int(dimension), 0)
        padding.append((amount // 2, amount - amount // 2))
    if any(left or right for left, right in padding):
        image = np.pad(image, padding, mode="constant")

    x_starts = _starts(image.shape[0], int(patch_size[0]), int(stride[0]))
    y_starts = _starts(image.shape[1], int(patch_size[1]), int(stride[1]))
    z_starts = _starts(image.shape[2], int(patch_size[2]), int(stride[2]))
    coordinates = [(x, y, z) for x in x_starts for y in y_starts for z in z_starts]
    probability_sum = np.zeros(image.shape, dtype=np.float32)
    count_map = np.zeros(image.shape, dtype=np.uint16)

    model.eval()
    rectifier.eval()
    for offset in range(0, len(coordinates), inference_batch_size):
        batch_coordinates = coordinates[offset : offset + inference_batch_size]
        patches = [
            image[
                x : x + patch_size[0],
                y : y + patch_size[1],
                z : z + patch_size[2],
            ]
            for x, y, z in batch_coordinates
        ]
        tensor = torch.from_numpy(np.stack(patches)[:, None].astype(np.float32)).to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=amp):
            logits, _, rectification_map, _, _ = model(tensor, mm=True)
            if use_rectifier:
                logits = rectifier(logits, rectification_map)
            foreground = F.softmax(logits, dim=1)[:, 1].float().cpu().numpy()

        for probability, (x, y, z) in zip(foreground, batch_coordinates):
            target = np.s_[
                x : x + patch_size[0],
                y : y + patch_size[1],
                z : z + patch_size[2],
            ]
            probability_sum[target] += probability
            count_map[target] += 1

    prediction = probability_sum / np.maximum(count_map, 1)
    prediction = prediction >= 0.5
    if any(left or right for left, right in padding):
        prediction = prediction[
            padding[0][0] : padding[0][0] + original_shape[0],
            padding[1][0] : padding[1][0] + original_shape[1],
            padding[2][0] : padding[2][0] + original_shape[2],
        ]
    if keep_largest_component:
        prediction = _largest_component(prediction)
    return prediction.astype(np.uint8)


def case_metrics(
    prediction: np.ndarray, label: np.ndarray, spacing: Optional[Sequence[float]] = None
) -> Dict[str, float]:
    prediction = prediction.astype(bool)
    label = label.astype(bool)
    if not prediction.any() and not label.any():
        return {"dice": 1.0, "iou": 1.0, "ravd": 0.0, "hd95": 0.0, "asd": 0.0}
    if not prediction.any() or not label.any():
        ravd = float("nan") if not label.any() else 100.0
        return {"dice": 0.0, "iou": 0.0, "ravd": ravd, "hd95": float("nan"), "asd": float("nan")}
    spacing_arg = tuple(spacing) if spacing is not None else None
    ravd = abs(float(prediction.sum()) - float(label.sum())) / float(label.sum()) * 100.0
    return {
        "dice": float(metric.binary.dc(prediction, label)),
        "iou": float(metric.binary.jc(prediction, label)),
        "ravd": ravd,
        "hd95": float(metric.binary.hd95(prediction, label, voxelspacing=spacing_arg)),
        "asd": float(metric.binary.asd(prediction, label, voxelspacing=spacing_arg)),
    }


def save_nifti_case(
    output_dir: Path,
    case_id: str,
    image: np.ndarray,
    label: np.ndarray,
    prediction: np.ndarray,
    spacing: Optional[Sequence[float]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    voxel_spacing = tuple(float(value) for value in spacing) if spacing is not None else (1.0, 1.0, 1.0)
    if len(voxel_spacing) != 3:
        raise ValueError("evaluation.voxel_spacing must contain three values")
    affine = np.eye(4, dtype=np.float32)
    affine[0, 0], affine[1, 1], affine[2, 2] = voxel_spacing
    volumes = {
        "image": image.astype(np.float32, copy=False),
        "gt": label.astype(np.uint8, copy=False),
        "pred": prediction.astype(np.uint8, copy=False),
    }
    for suffix, volume in volumes.items():
        nifti = nib.Nifti1Image(volume, affine)
        nifti.header.set_zooms(voxel_spacing)
        nifti.header.set_xyzt_units("mm")
        nib.save(nifti, output_dir / f"{case_id}_{suffix}.nii.gz")


def evaluate_dataset(
    model: torch.nn.Module,
    rectifier: torch.nn.Module,
    dataset,
    device: torch.device,
    config: Dict,
    nifti_dir: Optional[Path] = None,
) -> Tuple[Dict[str, float], list]:
    evaluation = config["evaluation"]
    results = []
    if nifti_dir is not None:
        nifti_dir.mkdir(parents=True, exist_ok=True)

    for index in tqdm(range(len(dataset)), desc="Volumes", ncols=100):
        image, label, case_id = dataset[index]
        prediction = sliding_window_predict(
            model=model,
            rectifier=rectifier,
            image=image,
            device=device,
            patch_size=config["patch_size"],
            stride=evaluation["stride"],
            inference_batch_size=int(evaluation["inference_batch_size"]),
            amp=bool(config.get("amp", True)),
            use_rectifier=bool(evaluation.get("use_rectifier", True)),
            keep_largest_component=bool(evaluation.get("keep_largest_component", False)),
        )
        metrics = case_metrics(prediction, label, evaluation.get("voxel_spacing"))
        result = {"case_id": case_id, **metrics}
        results.append(result)
        tqdm.write(
            f"{case_id}: Dice={metrics['dice']:.4f}, IoU={metrics['iou']:.4f}, RAVD={metrics['ravd']:.2f}%, "
            f"HD95={metrics['hd95']:.4f}, ASD={metrics['asd']:.4f}"
        )
        if nifti_dir is not None:
            save_nifti_case(
                nifti_dir,
                case_id,
                image,
                label,
                prediction,
                evaluation.get("voxel_spacing"),
            )

    summary = {
        key: float(np.nanmean([result[key] for result in results]))
        for key in ("dice", "iou", "ravd", "hd95", "asd")
    }
    return summary, results


def write_evaluation(path: Path, summary: Dict[str, float], cases: list, metadata: Optional[Dict] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"summary": summary, "cases": cases}
    if metadata:
        payload["metadata"] = metadata
    path.write_text(json.dumps(payload, indent=2, allow_nan=True), encoding="utf-8")
