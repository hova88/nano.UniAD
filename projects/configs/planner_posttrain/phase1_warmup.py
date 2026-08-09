# Phase 1: auxiliary warmup — stabilize LoRA on 50 mini samples
_base_ = ['./_base_grpo.py']

data = dict(train=dict(max_train_samples=50))
model = dict(
    planning_head=dict(
        grpo=dict(
            num_samples=4,
            clip_eps=0.2,
            kl_coef=0.001,
            aux_loss_weight=2.0,
            lora_rank=8,
            lora_alpha=16.0,
            reward_ade_w=0.5,
            reward_fde_w=0.5,
            reward_collision_w=1.0,
            reward_comfort_w=0.05,
        ),
    ),
)
optimizer = dict(type='AdamW', lr=5e-5, weight_decay=0.0)
total_epochs = 2
runner = dict(type='EpochBasedRunner', max_epochs=2)
custom_hooks = [
    dict(type='PlannerGRPOExperimentHook', phase_name='phase1_warmup', priority='LOWEST'),
    dict(type='PlannerGRPOEvidenceHook', strict=False, priority='LOWEST'),
]
