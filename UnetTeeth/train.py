from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset_cui import CUITrainDataset, CUIVolumeDataset, read_case_list, split_training_cases
from evaluate import evaluate_dataset, write_evaluation
from losses import (
    boundary_contrastive_loss,
    boundary_supervision_loss,
    boundary_target,
    contrastive_reconstruction_loss,
    one_hot,
    segmentation_loss,
    uncertainty_boundary_consistency_loss,
    unsupervised_loss,
)
from runtime import (
    MeanTeacher,
    build_models,
    config_path,
    get_device,
    load_config,
    load_training_checkpoint,
    polynomial_scheduler,
    save_checkpoint,
    seed_everything,
    seed_worker,
    strong_augment,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train CRLN 3D U-Net on a teeth HDF5 dataset")
    parser.add_argument("--config", required=True, help="Path to a JSON configuration")
    parser.add_argument("--resume", default=None, help="Optional checkpoint to resume")
    return parser.parse_args()


def make_datasets(config):
    data_root = config_path(config, "data_root")
    data_dir = data_root / "data"
    train_ids = read_case_list(data_root / config.get("train_list", "train.txt"))
    val_ids = read_case_list(data_root / config.get("val_list", "val.txt"))
    test_ids = read_case_list(data_root / config.get("test_list", "test.txt"))

    all_ids = train_ids + val_ids + test_ids
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("train/val/test lists overlap; evaluation would be invalid")

    labeled_ids, unlabeled_ids = split_training_cases(train_ids, int(config["num_labels"]))
    dataset_options = config["dataset"]
    common = {
        "data_dir": data_dir,
        "patch_size": config["patch_size"],
    }
    labeled_dataset = CUITrainDataset(
        case_ids=labeled_ids,
        labeled=True,
        foreground_probability=float(dataset_options["foreground_crop_probability"]),
        min_foreground_voxels=int(dataset_options["min_foreground_voxels"]),
        crop_attempts=int(dataset_options["crop_attempts"]),
        **common,
    )
    unlabeled_dataset = CUITrainDataset(case_ids=unlabeled_ids, labeled=False, **common)
    val_dataset = CUIVolumeDataset(data_dir, val_ids)
    return labeled_dataset, unlabeled_dataset, val_dataset, labeled_ids, unlabeled_ids, val_ids, test_ids


def make_loader(dataset, batch_size, iterations, config, seed):
    sampler = RandomSampler(dataset, replacement=True, num_samples=int(batch_size) * int(iterations))
    generator = torch.Generator()
    generator.manual_seed(seed)
    workers = int(config["dataset"]["num_workers"])
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        sampler=sampler,
        num_workers=workers,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=workers > 0,
    )


def main():
    args = parse_args()
    config = load_config(args.config)
    seed_everything(int(config["seed"]), bool(config.get("deterministic", True)))
    device = get_device(config)
    output_dir = config_path(config, "output_dir")
    checkpoint_dir = output_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)

    (
        labeled_dataset,
        unlabeled_dataset,
        val_dataset,
        labeled_ids,
        unlabeled_ids,
        val_ids,
        test_ids,
    ) = make_datasets(config)
    split_manifest = {
        "num_labels": len(labeled_ids),
        "selection": "first_num_labels_from_train_list",
        "labeled": labeled_ids,
        "unlabeled": unlabeled_ids,
        "validation": val_ids,
        "test": test_ids,
    }
    (output_dir / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2), encoding="utf-8"
    )

    iterations_per_epoch = int(config["training"]["iterations_per_epoch"])
    labeled_loader = make_loader(
        labeled_dataset, config["training"]["labeled_batch_size"], iterations_per_epoch, config, config["seed"]
    )
    unlabeled_loader = make_loader(
        unlabeled_dataset,
        config["training"]["unlabeled_batch_size"],
        iterations_per_epoch,
        config,
        int(config["seed"]) + 1,
    )

    student, rectifier = build_models(config, device)
    teacher = MeanTeacher(student, float(config["training"]["ema_decay"]))
    optimizer_options = config["optimizer"]
    optimizer = torch.optim.SGD(
        student.parameters(),
        lr=float(optimizer_options["learning_rate"]),
        momentum=float(optimizer_options["momentum"]),
        weight_decay=float(optimizer_options["weight_decay"]),
        nesterov=True,
    )
    rectifier_optimizer = torch.optim.SGD(
        rectifier.parameters(),
        lr=float(optimizer_options["learning_rate"]),
        momentum=float(optimizer_options["momentum"]),
        weight_decay=float(optimizer_options["weight_decay"]),
        nesterov=True,
    )
    total_steps = int(config["training"]["epochs"]) * iterations_per_epoch
    scheduler = polynomial_scheduler(optimizer, total_steps)
    rectifier_scheduler = polynomial_scheduler(rectifier_optimizer, total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(config.get("amp", True)))

    start_epoch = 0
    global_step = 0
    best_dice = -1.0
    resume_path = Path(args.resume).expanduser().resolve() if args.resume else None
    if resume_path is not None:
        start_epoch, global_step, best_dice = load_training_checkpoint(
            resume_path,
            student,
            teacher,
            rectifier,
            optimizer,
            rectifier_optimizer,
            scheduler,
            rectifier_scheduler,
            scaler,
        )
        print(f"Resumed {resume_path} at epoch {start_epoch}, step {global_step}")

    writer = SummaryWriter(log_dir=str(output_dir / "tensorboard"))
    log_path = output_dir / "train_log.jsonl"
    losses_config = config["loss"]
    model_config = config["model"]
    use_boundary_supervision = bool(model_config.get("use_boundary_supervision", False))
    use_uncertainty_consistency = bool(model_config.get("use_uncertainty_consistency", False))
    use_boundary_contrast = bool(model_config.get("use_boundary_contrast", False))
    if (use_boundary_supervision or use_uncertainty_consistency or use_boundary_contrast) and not bool(
        model_config.get("use_boundary_fusion", False)
    ):
        raise ValueError("Boundary losses require model.use_boundary_fusion=true")
    rectification_start = int(config["training"]["rectification_start_step"])
    epochs = int(config["training"]["epochs"])

    for epoch in range(start_epoch, epochs):
        student.train()
        rectifier.train()
        teacher.model.eval()
        running = {
            "supervised": 0.0, "unsupervised": 0.0, "contrastive": 0.0, "boundary": 0.0,
            "uncertainty_boundary": 0.0, "boundary_contrast": 0.0, "rectifier": 0.0,
        }
        progress = tqdm(
            zip(labeled_loader, unlabeled_loader),
            total=iterations_per_epoch,
            desc=f"Epoch {epoch + 1}/{epochs}",
            ncols=120,
        )

        for labeled_batch, unlabeled_batch in progress:
            labeled_image, labeled_target, _ = labeled_batch
            unlabeled_image, _ = unlabeled_batch
            labeled_image = labeled_image.to(device, non_blocking=True)
            labeled_target = labeled_target.to(device, non_blocking=True)
            unlabeled_image = unlabeled_image.to(device, non_blocking=True)
            use_rectification = global_step >= rectification_start

            with torch.no_grad(), torch.cuda.amp.autocast(enabled=bool(config.get("amp", True))):
                teacher_logits, _, teacher_map, teacher_prototypes, teacher_auxiliary = teacher.model(unlabeled_image, mm=True)
                if use_rectification:
                    pseudo_logits = rectifier(teacher_logits, teacher_map)
                else:
                    pseudo_logits = teacher_logits
                    teacher_prototypes = None
                confidence, pseudo_target = torch.softmax(pseudo_logits, dim=1).max(dim=1)
                pseudo_boundary = (
                    torch.sigmoid(teacher_auxiliary["boundary_logits"]).squeeze(1)
                    if teacher_auxiliary is not None else None
                )
                pseudo_distance = teacher_auxiliary["distance"].squeeze(1) if teacher_auxiliary is not None else None
            if use_uncertainty_consistency:
                strong_image, strong_target, strong_confidence, strong_boundary, strong_distance = strong_augment(
                    unlabeled_image, pseudo_target, confidence, config["training"]["mix_mode"],
                    auxiliary=(pseudo_boundary, pseudo_distance),
                )
            else:
                strong_image, strong_target, strong_confidence = strong_augment(
                    unlabeled_image, pseudo_target, confidence, config["training"]["mix_mode"]
                )
                strong_boundary = strong_distance = None

            optimizer.zero_grad(set_to_none=True)
            rectifier_optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=bool(config.get("amp", True))):
                labeled_logits, labeled_representation, labeled_map, _, labeled_auxiliary = student(labeled_image, mm=True)
                unlabeled_logits, unlabeled_representation, unlabeled_auxiliary = student(strong_image)
                supervised = segmentation_loss(labeled_logits, labeled_target) + segmentation_loss(
                    labeled_map, labeled_target
                )
                unsupervised = unsupervised_loss(
                    unlabeled_logits,
                    strong_target,
                    strong_confidence,
                    float(losses_config["strong_threshold"]),
                )

                with torch.no_grad():
                    combined_labels = torch.cat((
                        one_hot(labeled_target),
                        one_hot(strong_target),
                    ))
                    labeled_valid = torch.ones_like(labeled_target, dtype=torch.float32).unsqueeze(1)
                    unlabeled_valid = strong_confidence.ge(float(losses_config["weak_threshold"])).float().unsqueeze(1)
                    combined_valid = torch.cat((labeled_valid, unlabeled_valid))
                    combined_probability = torch.cat((
                        torch.softmax(labeled_logits, dim=1),
                        torch.softmax(unlabeled_logits, dim=1),
                    ))
                combined_representation = torch.cat((labeled_representation, unlabeled_representation))
                contrastive = contrastive_reconstruction_loss(
                    representation=combined_representation,
                    labels=combined_labels,
                    valid_mask=combined_valid,
                    probabilities=combined_probability,
                    class_prototypes=teacher_prototypes if use_rectification else None,
                    threshold=float(losses_config["strong_threshold"]),
                    temperature=float(losses_config["temperature"]),
                    num_queries=int(losses_config["num_queries"]),
                    num_negatives=int(losses_config["num_negatives"]),
                    xi=float(losses_config["xi"]),
                )
                boundary = boundary_supervision_loss(
                    labeled_auxiliary, labeled_target, float(losses_config.get("distance_weight", 0.2))
                ) if use_boundary_supervision else labeled_logits.sum() * 0.0
                uncertainty_boundary = uncertainty_boundary_consistency_loss(
                    unlabeled_auxiliary,
                    strong_boundary,
                    strong_distance,
                    strong_confidence,
                    float(losses_config["weak_threshold"]),
                    float(losses_config.get("uncertainty_gamma", 2.0)),
                ) if use_uncertainty_consistency else labeled_logits.sum() * 0.0
                if use_boundary_contrast:
                    with torch.no_grad():
                        combined_boundaries = torch.cat((
                            boundary_target(labeled_target).squeeze(1),
                            strong_boundary.ge(0.5).float(),
                        ))
                    boundary_contrast = boundary_contrastive_loss(
                        combined_representation,
                        torch.cat((labeled_target, strong_target)),
                        combined_boundaries,
                        combined_valid.squeeze(1),
                        temperature=float(losses_config["temperature"]),
                        num_queries=int(losses_config["num_queries"]),
                    )
                else:
                    boundary_contrast = labeled_logits.sum() * 0.0
                total_loss = (
                    float(losses_config["supervised_weight"]) * supervised
                    + float(losses_config["unsupervised_weight"]) * unsupervised
                    + float(losses_config["contrastive_weight"]) * contrastive
                    + float(losses_config.get("boundary_weight", 0.3)) * boundary
                    + float(losses_config.get("uncertainty_boundary_weight", 0.3)) * uncertainty_boundary
                    + float(losses_config.get("boundary_contrast_weight", 0.1)) * boundary_contrast
                )

            scaler.scale(total_loss).backward()
            scaler.step(optimizer)

            with torch.cuda.amp.autocast(enabled=bool(config.get("amp", True))):
                rectified_labeled = rectifier(labeled_logits.detach(), labeled_map.detach())
                rectifier_loss = segmentation_loss(rectified_labeled, labeled_target)
            scaler.scale(rectifier_loss).backward()
            scaler.step(rectifier_optimizer)
            scaler.update()
            scheduler.step()
            rectifier_scheduler.step()
            teacher.update(student)

            values = {
                "supervised": float(supervised.detach()),
                "unsupervised": float(unsupervised.detach()),
                "contrastive": float(contrastive.detach()),
                "boundary": float(boundary.detach()),
                "uncertainty_boundary": float(uncertainty_boundary.detach()),
                "boundary_contrast": float(boundary_contrast.detach()),
                "rectifier": float(rectifier_loss.detach()),
            }
            for key, value in values.items():
                running[key] += value
                writer.add_scalar(f"train/{key}", value, global_step)
            writer.add_scalar("train/learning_rate", optimizer.param_groups[0]["lr"], global_step)
            global_step += 1
            progress.set_postfix(loss=f"{float(total_loss.detach()):.4f}")

        epoch_record = {
            "epoch": epoch + 1,
            "global_step": global_step,
            **{key: value / iterations_per_epoch for key, value in running.items()},
        }

        validation_interval = int(config["training"]["validation_interval"])
        should_validate = (epoch + 1) % validation_interval == 0 or epoch + 1 == epochs
        if should_validate:
            summary, cases = evaluate_dataset(teacher.model, rectifier, val_dataset, device, config)
            epoch_record["validation"] = summary
            for key, value in summary.items():
                writer.add_scalar(f"validation/{key}", value, epoch + 1)
            write_evaluation(
                output_dir / "validation" / f"epoch_{epoch + 1:03d}.json",
                summary,
                cases,
                {"epoch": epoch + 1, "global_step": global_step},
            )
            if summary["dice"] > best_dice:
                best_dice = summary["dice"]
                save_checkpoint(
                    checkpoint_dir / "best.pt",
                    student,
                    teacher,
                    rectifier,
                    optimizer,
                    rectifier_optimizer,
                    scheduler,
                    rectifier_scheduler,
                    scaler,
                    epoch,
                    global_step,
                    best_dice,
                    config,
                )

        save_checkpoint(
            checkpoint_dir / "last.pt",
            student,
            teacher,
            rectifier,
            optimizer,
            rectifier_optimizer,
            scheduler,
            rectifier_scheduler,
            scaler,
            epoch,
            global_step,
            best_dice,
            config,
        )
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(epoch_record, allow_nan=True) + "\n")
        print(json.dumps(epoch_record, indent=2, allow_nan=True))

    writer.close()


if __name__ == "__main__":
    main()
