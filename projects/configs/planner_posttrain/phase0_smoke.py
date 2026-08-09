# Phase 0: single-step smoke (pipeline verification)
_base_ = ['./_base_grpo.py']

data = dict(train=dict(smoke_index=8, max_train_samples=None))
model = dict(
    planning_head=dict(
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
    ),
)
total_epochs = 1
runner = dict(type='EpochBasedRunner', max_epochs=1)
custom_hooks = [
    dict(
        type='PlannerGRPOExperimentHook',
        phase_name='phase0_smoke',
        strict=False,
        priority='LOWEST',
    ),
    dict(
        type='PlannerGRPOEvidenceHook',
        strict=True,
        priority='LOWEST',
    ),
]
