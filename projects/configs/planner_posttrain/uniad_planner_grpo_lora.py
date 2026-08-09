# Planner-only GRPO + LoRA post-training on nuScenes mini.
#
# Run:
# CUDA_VISIBLE_DEVICES=0 /root/miniconda3/envs/uniad2.0/bin/python tools/train.py \
#   projects/configs/planner_posttrain/uniad_planner_grpo_lora.py \
#   --gpus 1 --no-validate \
#   --work-dir projects/work_dirs/planner_posttrain/grpo_lora_mini

_base_ = ["../stage2_e2e/base_e2e.py"]

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=0,
    train=dict(smoke_index=8, queue_length=3),
)

model = dict(
    planner_posttrain_only=True,
    task_loss_weight=dict(track=0.0, map=0.0, motion=0.0, occ=0.0, planning=1.0),
    planning_head=dict(
        type='PlanningHeadGRPO',
        with_adapter=True,
        use_col_optim=False,
        grpo=dict(
            num_samples=4,
            clip_eps=0.2,
            kl_coef=0.01,
            aux_loss_weight=1.0,
            lora_rank=8,
            lora_alpha=16.0,
            reward_ade_w=1.0,
            reward_fde_w=1.0,
            reward_collision_w=2.5,
            reward_comfort_w=0.1,
        ),
        loss_planning=dict(type='PlanningLoss'),
        loss_collision=[],
    ),
)

optimizer = dict(
    type='AdamW',
    lr=1e-4,
    weight_decay=0.0,
)

load_from = 'ckpts/uniad_base_e2e.pth'
total_epochs = 1
runner = dict(type='EpochBasedRunner', max_epochs=1)
checkpoint_config = dict(interval=1)
log_config = dict(interval=1, hooks=[dict(type='TextLoggerHook')])
evaluation = dict(interval=2)
custom_hooks = [
    dict(
        type='PlannerGRPOEvidenceHook',
        output='planner_grpo_evidence.json',
        strict=True,
        priority='LOWEST',
    )
]
find_unused_parameters = True
