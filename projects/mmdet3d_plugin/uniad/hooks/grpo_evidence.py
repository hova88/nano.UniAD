import json
import math
import os

import torch
from mmcv.runner import HOOKS, Hook

from projects.mmdet3d_plugin.models.utils.lora import iter_planning_head_lora_parameters


@HOOKS.register_module()
class PlannerGRPOEvidenceHook(Hook):
    """Log GRPO metrics and verify planner-only post-training invariants."""

    METRIC_KEYS = (
        'reward_mean',
        'reward_std',
        'ade',
        'fde',
        'min_ade',
        'min_fde',
        'collision',
        'comfort',
        'kl',
        'entropy',
        'ppo_ratio',
        'clip_fraction',
        'lora_grad_norm',
    )

    def __init__(self, output='planner_grpo_evidence.json', strict=True):
        self.output = output
        self.strict = strict
        self.base_snapshots = {}

    @staticmethod
    def _model(runner):
        return runner.model.module if hasattr(runner.model, 'module') else runner.model

    def before_run(self, runner):
        model = self._model(runner)
        if not getattr(model, 'planner_posttrain_only', False):
            return
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                continue
            if parameter.numel() == 0:
                continue
            self.base_snapshots[name] = parameter.detach().view(-1)[:16].float().cpu().clone()
        torch.cuda.reset_peak_memory_stats()

    def after_train_iter(self, runner):
        model = self._model(runner)
        if not getattr(model, 'planner_posttrain_only', False):
            return

        log_vars = dict(runner.log_buffer.output)
        if hasattr(runner, 'outputs') and runner.outputs:
            log_vars.update(runner.outputs.get('log_vars', {}))

        metrics = {}
        for key in self.METRIC_KEYS:
            full_key = f'planning.{key}'
            if full_key in log_vars:
                metrics[key] = float(log_vars[full_key])
            elif key in log_vars:
                metrics[key] = float(log_vars[key])

        lora_params = iter_planning_head_lora_parameters(model.planning_head)
        lora_grads = [p.grad for p in lora_params if p.grad is not None]
        if lora_grads:
            metrics['lora_grad_norm'] = float(
                torch.norm(torch.stack([g.detach().float().norm() for g in lora_grads])).cpu())
        else:
            metrics.setdefault('lora_grad_norm', 0.0)

        non_lora_grads = []
        base_changed = []
        for name, parameter in model.named_parameters():
            if name in self.base_snapshots:
                now = parameter.detach().view(-1)[:16].float().cpu()
                if not torch.equal(now, self.base_snapshots[name]):
                    base_changed.append(name)
            if not parameter.requires_grad and parameter.grad is not None:
                non_lora_grads.append(name)
            if parameter.requires_grad and 'lora_' not in name and not name.endswith('log_std'):
                if parameter.grad is not None:
                    non_lora_grads.append(name)

        loss_value = float(runner.outputs['loss'].detach().float().cpu())
        report = {
            'schema': 'uniad/planner-grpo-lora-v1',
            'epoch': int(runner.epoch),
            'iteration': int(runner.iter),
            'loss': loss_value,
            'loss_finite': math.isfinite(loss_value),
            'metrics': metrics,
            'base_params_changed': base_changed[:32],
            'unexpected_gradients': non_lora_grads[:32],
            'peak_vram_bytes': int(torch.cuda.max_memory_allocated()),
            'peak_vram_reserved_bytes': int(torch.cuda.max_memory_reserved()),
        }

        target = self.output
        if not os.path.isabs(target):
            target = os.path.join(runner.work_dir, target)
        with open(target, 'w') as handle:
            json.dump(report, handle, indent=2)
            handle.write('\n')

        valid = (
            report['loss_finite']
            and len(base_changed) == 0
            and len(non_lora_grads) == 0
        )
        if self.strict and not valid:
            raise RuntimeError(f'Planner GRPO smoke acceptance failed: {report}')
