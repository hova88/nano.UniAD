import json
import math
import os

import torch
from mmcv.runner import HOOKS, Hook


@HOOKS.register_module()
class Stage2SmokeEvidenceHook(Hook):
    """Prove that a one-step Stage 2 smoke performed a finite optimizer step."""

    _HEADS = (
        "pts_bbox_head",
        "seg_head",
        "motion_head",
        "occ_head",
        "planning_head",
    )

    def __init__(self, output="stage2_smoke_evidence.json", strict=True):
        self.output = output
        self.strict = strict
        self.before = {}

    @staticmethod
    def _model(runner):
        return runner.model.module if hasattr(runner.model, "module") else runner.model

    def before_run(self, runner):
        model = self._model(runner)
        for head in self._HEADS:
            module = getattr(model, head, None)
            if module is None:
                continue
            self.before[head] = {
                name: parameter.detach().view(-1)[:16].float().cpu().clone()
                for name, parameter in module.named_parameters()
                if parameter.requires_grad and parameter.numel()
            }
        torch.cuda.reset_peak_memory_stats()

    def after_train_iter(self, runner):
        model = self._model(runner)
        loss_value = float(runner.outputs["loss"].detach().float().cpu())
        gradients_finite = True
        parameter_updates = {}
        gradient_tensors = {}
        nonfinite_gradients = []
        for head, snapshots in self.before.items():
            module = getattr(model, head)
            changed = False
            grad_count = 0
            for name, parameter in module.named_parameters():
                if name not in snapshots:
                    continue
                now = parameter.detach().view(-1)[:16].float().cpu()
                changed |= not torch.equal(now, snapshots[name])
                if parameter.grad is not None:
                    grad_count += 1
                    finite = bool(torch.isfinite(parameter.grad).all())
                    gradients_finite &= finite
                    if not finite and len(nonfinite_gradients) < 32:
                        nonfinite_gradients.append(f"{head}.{name}")
            parameter_updates[head] = changed
            gradient_tensors[head] = grad_count

        report = {
            "schema": "uniad/stage2-mini-smoke-v1",
            "epoch": int(runner.epoch),
            "iteration": int(runner.iter),
            "optimizer_steps": int(any(parameter_updates.values())),
            "loss": loss_value,
            "loss_finite": math.isfinite(loss_value),
            "gradients_finite": gradients_finite,
            "parameter_updates": parameter_updates,
            "gradient_tensors": gradient_tensors,
            "nonfinite_gradients": nonfinite_gradients,
            "precision": (
                "fp16"
                if any(type(hook).__name__ == "Fp16OptimizerHook"
                       for hook in runner.hooks)
                else "fp32"
            ),
            "optimizer_step_skipped": not any(parameter_updates.values()),
            "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_vram_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "device": torch.cuda.get_device_name(),
        }
        target = self.output
        if not os.path.isabs(target):
            target = os.path.join(runner.work_dir, target)
        with open(target, "w") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")

        valid = (
            report["loss_finite"]
            and report["gradients_finite"]
            and not report["optimizer_step_skipped"]
            and all(parameter_updates.values())
            and report["peak_vram_reserved_bytes"] < 16 * 1024**3
        )
        if self.strict and not valid:
            raise RuntimeError(f"Stage 2 smoke acceptance failed: {report}")
