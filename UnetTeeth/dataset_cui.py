from __future__ import annotations

import random
from pathlib import Path
from typing import Optional, Sequence, Union

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def read_case_list(path: Union[str, Path]) -> list[str]:
    path = Path(path)
    case_ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not case_ids:
        raise ValueError(f"No cases found in {path}")
    if len(case_ids) != len(set(case_ids)):
        raise ValueError(f"Duplicate case IDs found in {path}")
    return case_ids


def split_training_cases(case_ids: Sequence[str], num_labels: int) -> tuple[list[str], list[str]]:
    if not 0 < num_labels < len(case_ids):
        raise ValueError(f"num_labels must be between 1 and {len(case_ids) - 1}, got {num_labels}")
    ordered = list(case_ids)
    return ordered[:num_labels], ordered[num_labels:]


def _normalise(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32, copy=False)
    low = float(image.min())
    high = float(image.max())
    if low >= 0.0 and high <= 1.0:
        return np.clip(image, 0.0, 1.0)
    if high <= low:
        return np.zeros_like(image, dtype=np.float32)
    return (image - low) / (high - low)


def _random_start(shape: Sequence[int], patch_size: Sequence[int]) -> tuple[int, int, int]:
    return tuple(random.randint(0, max(int(dim) - int(size), 0)) for dim, size in zip(shape, patch_size))


def _slices(start: Sequence[int], patch_size: Sequence[int]) -> tuple[slice, slice, slice]:
    return tuple(slice(int(pos), int(pos) + int(size)) for pos, size in zip(start, patch_size))


def _augment(
    image: np.ndarray, label: Optional[np.ndarray]
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    k = random.randrange(4)
    image = np.rot90(image, k, axes=(0, 1))
    if label is not None:
        label = np.rot90(label, k, axes=(0, 1))

    for axis in range(3):
        if random.random() < 0.5:
            image = np.flip(image, axis=axis)
            if label is not None:
                label = np.flip(label, axis=axis)

    if random.random() < 0.8:
        image = np.clip(image * random.uniform(0.75, 1.25), 0.0, 1.0)
    if random.random() < 0.5:
        noise = np.random.normal(0.0, 0.05, image.shape).astype(np.float32)
        image = np.clip(image + noise, 0.0, 1.0)

    image = np.ascontiguousarray(image, dtype=np.float32)
    if label is not None:
        label = np.ascontiguousarray(label, dtype=np.int64)
    return image, label


class CUITrainDataset(Dataset):
    """Reads one HDF5 patch per access without loading the complete CBCT volume."""

    def __init__(
        self,
        data_dir: Union[str, Path],
        case_ids: Sequence[str],
        patch_size: Sequence[int] = (96, 96, 96),
        labeled: bool = True,
        foreground_probability: float = 0.7,
        min_foreground_voxels: int = 128,
        crop_attempts: int = 12,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.case_ids = list(case_ids)
        self.patch_size = tuple(int(v) for v in patch_size)
        self.labeled = labeled
        self.foreground_probability = foreground_probability
        self.min_foreground_voxels = min_foreground_voxels
        self.crop_attempts = crop_attempts

        if self.patch_size != (96, 96, 96):
            raise ValueError("The reused CRLN 3D U-Net requires patch_size=[96, 96, 96].")
        missing = [case for case in self.case_ids if not (self.data_dir / f"{case}.h5").is_file()]
        if missing:
            raise FileNotFoundError(f"Missing HDF5 cases, first entries: {missing[:5]}")

    def __len__(self) -> int:
        return len(self.case_ids)

    def _choose_labeled_patch(self, h5_file: h5py.File) -> tuple[tuple[slice, slice, slice], np.ndarray]:
        label_ds = h5_file["label"]
        selected_slice = _slices(_random_start(label_ds.shape, self.patch_size), self.patch_size)
        selected_label = np.asarray(label_ds[selected_slice], dtype=np.uint8)
        if random.random() >= self.foreground_probability:
            return selected_slice, selected_label

        for _ in range(self.crop_attempts):
            candidate_slice = _slices(_random_start(label_ds.shape, self.patch_size), self.patch_size)
            candidate_label = np.asarray(label_ds[candidate_slice], dtype=np.uint8)
            selected_slice, selected_label = candidate_slice, candidate_label
            if int(candidate_label.sum()) >= self.min_foreground_voxels:
                break
        return selected_slice, selected_label

    def __getitem__(self, index: int):
        case_id = self.case_ids[index]
        with h5py.File(self.data_dir / f"{case_id}.h5", "r") as h5_file:
            if set(("image", "label")) - set(h5_file.keys()):
                raise KeyError(f"{case_id}.h5 must contain image and label datasets")
            if self.labeled:
                patch_slice, label = self._choose_labeled_patch(h5_file)
            else:
                patch_slice = _slices(_random_start(h5_file["image"].shape, self.patch_size), self.patch_size)
                label = None
            image = np.asarray(h5_file["image"][patch_slice], dtype=np.float32)

        image = _normalise(image)
        image, label = _augment(image, label)
        image_tensor = torch.from_numpy(image[None])
        if self.labeled:
            return image_tensor, torch.from_numpy(label), case_id
        return image_tensor, case_id


class CUIVolumeDataset(Dataset):
    def __init__(self, data_dir: Union[str, Path], case_ids: Sequence[str]) -> None:
        self.data_dir = Path(data_dir)
        self.case_ids = list(case_ids)
        missing = [case for case in self.case_ids if not (self.data_dir / f"{case}.h5").is_file()]
        if missing:
            raise FileNotFoundError(f"Missing HDF5 cases, first entries: {missing[:5]}")

    def __len__(self) -> int:
        return len(self.case_ids)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray, str]:
        case_id = self.case_ids[index]
        with h5py.File(self.data_dir / f"{case_id}.h5", "r") as h5_file:
            image = _normalise(np.asarray(h5_file["image"], dtype=np.float32))
            label = np.asarray(h5_file["label"], dtype=np.uint8)
        return image, label, case_id
