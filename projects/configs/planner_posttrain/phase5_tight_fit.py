# Phase 5: tight GT fit — resume phase4, maximize aux ADE, minimal exploration
_base_ = ['./_base_grpo.py']

load_from = 'projects/work_dirs/planner_posttrain/campaign/phase4_fit_gt/latest.pth'

data = dict(train=dict(max_train_samples=None))
model = dict(
    planning_head=dict(
        grpo=dict(
            num_samples=6,
            clip_eps=0.08,
            kl_coef=0.002,
            aux_loss_weight=4.0,
            lora_rank=16,
            lora_alpha=32.0,
            reward_ade_w=3.0,
            reward_fde_w=4.0,
            reward_collision_w=0.5,
            reward_comfort_w=0.02,
            min_log_std=-7.0,
            max_log_std=-2.0,
        ),
    ),
)
optimizer = dict(type='AdamW', lr=3e-5, weight_decay=0.0)
total_epochs = 5
runner = dict(type='EpochBasedRunner', max_epochs=5)
custom_hooks = [
    dict(type='PlannerGRPOExperimentHook', phase_name='phase5_tight_fit', priority='LOWEST'),
    dict(type='PlannerGRPOEvidenceHook', strict=False, priority='LOWEST'),
]
