import json
import math
import os
import time
from datetime import datetime, timezone

import torch
from mmcv.runner import HOOKS, Hook

from projects.mmdet3d_plugin.models.utils.lora import iter_planning_head_lora_parameters


@HOOKS.register_module()
class PlannerGRPOExperimentHook(Hook):
    """Append a full per-iteration record to JSONL for experiment analysis."""

    LOSS_KEYS = (
        'planning.loss_grpo',
        'planning.loss_kl',
        'planning.loss_ade',
        'loss',
        'grad_norm',
    )
    METRIC_KEYS = (
        'planning.reward_mean',
        'planning.reward_std',
        'planning.ade',
        'planning.fde',
        'planning.min_ade',
        'planning.min_fde',
        'planning.collision',
        'planning.comfort',
        'planning.kl',
        'planning.entropy',
        'planning.ppo_ratio',
        'planning.clip_fraction',
    )

    def __init__(
        self,
        jsonl_path='experiment_log.jsonl',
        manifest_path='experiment_manifest.json',
        phase_name='unknown',
        experiment_id=None,
        strict=False,
    ):
        self.jsonl_path = jsonl_path
        self.manifest_path = manifest_path
        self.phase_name = phase_name
        self.experiment_id = experiment_id or datetime.now(timezone.utc).strftime(
            '%Y%m%d_%H%M%S')
        self.strict = strict
        self._started_at = None

    @staticmethod
    def _model(runner):
        return runner.model.module if hasattr(runner.model, 'module') else runner.model

    def before_run(self, runner):
        self._started_at = time.time()
        model = self._model(runner)
        manifest = {
            'experiment_id': self.experiment_id,
            'phase_name': self.phase_name,
            'started_at_utc': datetime.now(timezone.utc).isoformat(),
            'planner_posttrain_only': bool(getattr(model, 'planner_posttrain_only', False)),
            'work_dir': runner.work_dir,
            'max_epochs': runner.max_epochs,
        }
        if self.with_planning_head(model):
            head = model.planning_head
            manifest['grpo_cfg'] = dict(getattr(head, 'grpo_cfg', {}))
        target = self._resolve(runner, self.manifest_path)
        with open(target, 'w') as handle:
            json.dump(manifest, handle, indent=2)
            handle.write('\n')

    @staticmethod
    def with_planning_head(model):
        return hasattr(model, 'planning_head') and model.planning_head is not None

    def _resolve(self, runner, path):
        if os.path.isabs(path):
            return path
        return os.path.join(runner.work_dir, path)

    def after_train_iter(self, runner):
        model = self._model(runner)
        log_vars = dict(runner.log_buffer.output)
        if hasattr(runner, 'outputs') and runner.outputs:
            log_vars.update(runner.outputs.get('log_vars', {}))

        record = {
            'schema': 'uniad/planner-grpo-experiment-v1',
            'experiment_id': self.experiment_id,
            'phase_name': self.phase_name,
            'timestamp_utc': datetime.now(timezone.utc).isoformat(),
            'epoch': int(runner.epoch),
            'iter_in_epoch': int(getattr(runner, 'inner_iter', 0)),
            'global_iter': int(runner.iter),
            'lr': float(runner.current_lr()[0]) if runner.current_lr() else None,
            'time': float(log_vars.get('time', 0.0)),
            'data_time': float(log_vars.get('data_time', 0.0)),
            'memory_mb': float(log_vars.get('memory', 0.0)),
        }

        for key in self.LOSS_KEYS + self.METRIC_KEYS:
            if key in log_vars:
                short = key.split('.')[-1] if key.startswith('planning.') else key
                record[short] = float(log_vars[key])

        if self.with_planning_head(model):
            head = model.planning_head
            lora_params = iter_planning_head_lora_parameters(head)
            lora_grads = [p.grad for p in lora_params if p.grad is not None]
            if lora_grads:
                record['lora_grad_norm'] = float(
                    torch.norm(torch.stack([g.detach().float().norm() for g in lora_grads])).cpu())
            if hasattr(head, 'log_std'):
                record['log_std_mean'] = float(head.log_std.detach().mean().cpu())
                record['log_std_std'] = float(head.log_std.detach().std().cpu())

        loss_value = float(runner.outputs['loss'].detach().float().cpu())
        record['loss_finite'] = math.isfinite(loss_value)

        jsonl_target = self._resolve(runner, self.jsonl_path)
        with open(jsonl_target, 'a') as handle:
            handle.write(json.dumps(record) + '\n')

        if self.strict and not record['loss_finite']:
            raise RuntimeError(f'Non-finite loss at iter {runner.iter}: {record}')

    def after_run(self, runner):
        manifest_path = self._resolve(runner, self.manifest_path)
        if not os.path.exists(manifest_path):
            return
        with open(manifest_path) as handle:
            manifest = json.load(handle)
        manifest['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
        manifest['wall_time_sec'] = time.time() - (self._started_at or time.time())
        manifest['total_iters'] = int(runner.iter) + 1
        jsonl_path = self._resolve(runner, self.jsonl_path)
        if os.path.exists(jsonl_path):
            with open(jsonl_path) as handle:
                rows = [json.loads(line) for line in handle if line.strip()]
            if rows:
                manifest['final'] = rows[-1]
                manifest['best_min_ade'] = min(r.get('min_ade', float('inf')) for r in rows)
                manifest['best_min_fde'] = min(r.get('min_fde', float('inf')) for r in rows)
        with open(manifest_path, 'w') as handle:
            json.dump(manifest, handle, indent=2)
            handle.write('\n')
