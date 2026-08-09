# Phase 2: full GRPO — 100 samples, balanced reward weights
_base_ = ['./_base_grpo.py']

data = dict(train=dict(max_train_samples=100))
model = dict(
    planning_head=dict(
        grpo=dict(
            num_samples=6,
            clip_eps=0.15,
            kl_coef=0.01,
            aux_loss_weight=0.5,
            lora_rank=16,
            lora_alpha=32.0,
            reward_ade_w=1.0,
            reward_fde_w=1.5,
            reward_collision_w=2.5,
            reward_comfort_w=0.1,
        ),
    ),
)
optimizer = dict(type='AdamW', lr=1e-4, weight_decay=0.0)
total_epochs = 3
runner = dict(type='EpochBasedRunner', max_epochs=3)
custom_hooks = [
    dict(type='PlannerGRPOExperimentHook', phase_name='phase2_grpo', priority='LOWEST'),
    dict(type='PlannerGRPOEvidenceHook', strict=False, priority='LOWEST'),
]
