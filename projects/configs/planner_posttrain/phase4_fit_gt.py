# Phase 4: GT-fit refinement — resume phase3, strong mean-ADE supervision, tighter policy
_base_ = ['./_base_grpo.py']

load_from = 'projects/work_dirs/planner_posttrain/campaign/phase3_sota/epoch_3.pth'

data = dict(train=dict(max_train_samples=None))
model = dict(
    planning_head=dict(
        grpo=dict(
            num_samples=6,
            clip_eps=0.10,
            kl_coef=0.005,
            aux_loss_weight=2.5,
            lora_rank=16,
            lora_alpha=32.0,
            reward_ade_w=2.0,
            reward_fde_w=3.0,
            reward_collision_w=1.0,
            reward_comfort_w=0.05,
            min_log_std=-6.0,
            max_log_std=-1.0,
        ),
    ),
)
optimizer = dict(type='AdamW', lr=5e-5, weight_decay=0.0)
total_epochs = 5
runner = dict(type='EpochBasedRunner', max_epochs=5)
custom_hooks = [
    dict(type='PlannerGRPOExperimentHook', phase_name='phase4_fit_gt', priority='LOWEST'),
    dict(type='PlannerGRPOEvidenceHook', strict=False, priority='LOWEST'),
]
