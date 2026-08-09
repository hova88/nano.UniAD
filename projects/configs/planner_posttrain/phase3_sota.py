# Phase 3: SOTA candidate — full nuScenes mini, tuned hyperparameters
_base_ = ['./_base_grpo.py']

data = dict(train=dict(max_train_samples=None))
model = dict(
    planning_head=dict(
        grpo=dict(
            num_samples=8,
            clip_eps=0.12,
            kl_coef=0.015,
            aux_loss_weight=0.3,
            lora_rank=16,
            lora_alpha=32.0,
            reward_ade_w=1.0,
            reward_fde_w=2.0,
            reward_collision_w=3.0,
            reward_comfort_w=0.15,
        ),
    ),
)
optimizer = dict(type='AdamW', lr=8e-5, weight_decay=0.0)
total_epochs = 3
runner = dict(type='EpochBasedRunner', max_epochs=3)
custom_hooks = [
    dict(type='PlannerGRPOExperimentHook', phase_name='phase3_sota', priority='LOWEST'),
    dict(type='PlannerGRPOEvidenceHook', strict=False, priority='LOWEST'),
]
