from __future__ import annotations

import copy
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch


PROJECT_DIR = Path(__file__).resolve().parent
REPOSITORY_DIR = PROJECT_DIR.parent
if str(REPOSITORY_DIR) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_DIR))


def load_config(path: str) -> Dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)
    config["_config_path"] = str(config_path)
    config["_config_dir"] = str(config_path.parent)
    return config


def config_path(config: Dict[str, Any], key: str) -> Path:
    path = Path(config[key]).expanduser()
    if not path.is_absolute():
        path = Path(config["_config_dir"]) / path
    return path.resolve()


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device(config: Dict[str, Any]) -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for CRLN 3D training and inference.")
    gpu = int(config.get("gpu", 0))
    torch.cuda.set_device(gpu)
    return torch.device("cuda", gpu)


def build_models(config: Dict[str, Any], device: torch.device):
    from UnetBRATS.Model.Unet import UNet, opmoudle

    model = UNet(
        in_channels=1,
        is_batchnorm=True,
        n_classes=2,
        mun_pro=int(config["model"]["num_prototypes"]),
        use_boundary_fusion=bool(config["model"].get("use_boundary_fusion", False)),
    ).to(device)
    rectifier = opmoudle().to(device)
    return model, rectifier


class MeanTeacher:
    def __init__(self, student: torch.nn.Module, decay: float) -> None:
        self.model = copy.deepcopy(student)
        self.decay = decay
        self.steps = 0
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, student: torch.nn.Module) -> None:
        decay = min(1.0 - 1.0 / float(self.steps + 1), self.decay)
        for teacher_parameter, student_parameter in zip(self.model.parameters(), student.parameters()):
            teacher_parameter.mul_(decay).add_(student_parameter, alpha=1.0 - decay)
        for teacher_buffer, student_buffer in zip(self.model.buffers(), student.buffers()):
            teacher_buffer.copy_(student_buffer)
        self.steps += 1


def polynomial_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, power: float = 0.9):
    def multiplier(step: int) -> float:
        progress = min(float(step) / max(total_steps, 1), 1.0)
        return max((1.0 - progress) ** power, 1e-4)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=multiplier)


def strong_augment(
    image: torch.Tensor,
    pseudo_label: torch.Tensor,
    confidence: torch.Tensor,
    mix_mode: str,
    auxiliary: Optional[Tuple[torch.Tensor, ...]] = None,
):
    image = image.clone()
    pseudo_label = pseudo_label.clone()
    confidence = confidence.clone()
    auxiliary = tuple(value.clone() for value in auxiliary) if auxiliary is not None else None

    if random.random() < 0.8:
        scale = torch.empty(image.shape[0], 1, 1, 1, 1, device=image.device).uniform_(0.75, 1.25)
        image = (image * scale).clamp_(0.0, 1.0)
    if random.random() < 0.5:
        image = (image + torch.randn_like(image).clamp_(-2.0, 2.0) * 0.05).clamp_(0.0, 1.0)

    k = random.randrange(4)
    image = torch.rot90(image, k, dims=(2, 3))
    pseudo_label = torch.rot90(pseudo_label, k, dims=(1, 2))
    confidence = torch.rot90(confidence, k, dims=(1, 2))
    if auxiliary is not None:
        auxiliary = tuple(torch.rot90(value, k, dims=(1, 2)) for value in auxiliary)
    for image_dim, label_dim in ((2, 1), (3, 2), (4, 3)):
        if random.random() < 0.5:
            image = torch.flip(image, dims=(image_dim,))
            pseudo_label = torch.flip(pseudo_label, dims=(label_dim,))
            confidence = torch.flip(confidence, dims=(label_dim,))
            if auxiliary is not None:
                auxiliary = tuple(torch.flip(value, dims=(label_dim,)) for value in auxiliary)

    permutation = torch.randperm(image.shape[0], device=image.device)
    if mix_mode == "classmix":
        mask = pseudo_label[permutation].eq(1)
    elif mix_mode == "cutmix":
        mask = torch.zeros_like(pseudo_label, dtype=torch.bool)
        spatial_shape = pseudo_label.shape[1:]
        ratios = [random.uniform(0.3, 0.7) for _ in spatial_shape]
        sizes = [max(1, int(dim * ratio)) for dim, ratio in zip(spatial_shape, ratios)]
        starts = [random.randint(0, dim - size) for dim, size in zip(spatial_shape, sizes)]
        mask[
            :,
            starts[0] : starts[0] + sizes[0],
            starts[1] : starts[1] + sizes[1],
            starts[2] : starts[2] + sizes[2],
        ] = True
    elif mix_mode == "none":
        result = (image.contiguous(), pseudo_label.contiguous(), confidence.contiguous())
        return result if auxiliary is None else result + tuple(value.contiguous() for value in auxiliary)
    else:
        raise ValueError(f"Unsupported mix_mode: {mix_mode}")

    image = torch.where(mask.unsqueeze(1), image[permutation], image)
    pseudo_label = torch.where(mask, pseudo_label[permutation], pseudo_label)
    confidence = torch.where(mask, confidence[permutation], confidence)
    if auxiliary is not None:
        auxiliary = tuple(torch.where(mask, value[permutation], value) for value in auxiliary)
    result = (image.contiguous(), pseudo_label.contiguous(), confidence.contiguous())
    return result if auxiliary is None else result + tuple(value.contiguous() for value in auxiliary)


def save_checkpoint(
    path: Path,
    student: torch.nn.Module,
    teacher: MeanTeacher,
    rectifier: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    rectifier_optimizer: torch.optim.Optimizer,
    scheduler,
    rectifier_scheduler,
    scaler,
    epoch: int,
    global_step: int,
    best_dice: float,
    config: Dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "student": student.state_dict(),
            "teacher": teacher.model.state_dict(),
            "teacher_steps": teacher.steps,
            "rectifier": rectifier.state_dict(),
            "optimizer": optimizer.state_dict(),
            "rectifier_optimizer": rectifier_optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rectifier_scheduler": rectifier_scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "best_dice": best_dice,
            "config": {key: value for key, value in config.items() if not key.startswith("_")},
        },
        path,
    )


def load_training_checkpoint(
    path: Path,
    student: torch.nn.Module,
    teacher: MeanTeacher,
    rectifier: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    rectifier_optimizer: torch.optim.Optimizer,
    scheduler,
    rectifier_scheduler,
    scaler,
) -> Tuple[int, int, float]:
    checkpoint = torch.load(path, map_location="cpu")
    student.load_state_dict(checkpoint["student"])
    teacher.model.load_state_dict(checkpoint["teacher"])
    teacher.steps = int(checkpoint.get("teacher_steps", checkpoint.get("global_step", 0)))
    rectifier.load_state_dict(checkpoint["rectifier"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    rectifier_optimizer.load_state_dict(checkpoint["rectifier_optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    rectifier_scheduler.load_state_dict(checkpoint["rectifier_scheduler"])
    scaler.load_state_dict(checkpoint["scaler"])
    return int(checkpoint["epoch"]) + 1, int(checkpoint["global_step"]), float(checkpoint["best_dice"])


def load_inference_checkpoint(
    path: Path, model: torch.nn.Module, rectifier: torch.nn.Module, use_teacher: bool = True
) -> Dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu")
    key = "teacher" if use_teacher and "teacher" in checkpoint else "student"
    model.load_state_dict(checkpoint[key])
    rectifier.load_state_dict(checkpoint["rectifier"])
    return checkpoint
