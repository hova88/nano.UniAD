# Shared defaults for planner GRPO + LoRA experiments.
_base_ = ["../stage2_e2e/base_e2e.py"]

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=0,
    train=dict(
        smoke_index=None,
        max_train_samples=None,
        queue_length=3,
    ),
)

model = dict(
    planner_posttrain_only=True,
    task_loss_weight=dict(track=0.0, map=0.0, motion=0.0, occ=0.0, planning=1.0),
    planning_head=dict(
        type='PlanningHeadGRPO',
        with_adapter=True,
        use_col_optim=False,
        loss_planning=dict(type='PlanningLoss'),
        loss_collision=[],
    ),
)

optimizer = dict(type='AdamW', lr=1e-4, weight_decay=0.0)
optimizer_config = dict(grad_clip=dict(max_norm=5.0, norm_type=2))
load_from = 'ckpts/uniad_base_e2e.pth'
checkpoint_config = dict(interval=1)
log_config = dict(interval=1, hooks=[dict(type='TextLoggerHook')])
evaluation = dict(interval=999)
find_unused_parameters = True

lr_config = dict(
    policy='CosineAnnealing',
    warmup='linear',
    warmup_iters=50,
    warmup_ratio=0.1,
    min_lr_ratio=0.01,
)

custom_hooks = [
    dict(
        type='PlannerGRPOExperimentHook',
        jsonl_path='experiment_log.jsonl',
        manifest_path='experiment_manifest.json',
        phase_name='base',
        strict=False,
        priority='LOWEST',
    ),
    dict(
        type='PlannerGRPOEvidenceHook',
        output='planner_grpo_evidence.json',
        strict=False,
        priority='LOWEST',
    ),
]
