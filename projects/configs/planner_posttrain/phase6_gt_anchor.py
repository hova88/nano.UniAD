# Phase 6: GT anchor — resume best phase4, near-imitation on mean trajectory
_base_ = ['./_base_grpo.py']

load_from = 'projects/work_dirs/planner_posttrain/campaign/phase4_fit_gt/epoch_5.pth'

data = dict(train=dict(max_train_samples=None))
model = dict(
    planning_head=dict(
        grpo=dict(
            num_samples=4,
            clip_eps=0.05,
            kl_coef=0.0005,
            aux_loss_weight=8.0,
            lora_rank=16,
            lora_alpha=32.0,
            reward_ade_w=5.0,
            reward_fde_w=6.0,
            reward_collision_w=0.2,
            reward_comfort_w=0.01,
            min_log_std=-8.0,
            max_log_std=-3.0,
        ),
    ),
)
optimizer = dict(type='AdamW', lr=2e-5, weight_decay=0.0)
total_epochs = 8
runner = dict(type='EpochBasedRunner', max_epochs=8)
custom_hooks = [
    dict(type='PlannerGRPOExperimentHook', phase_name='phase6_gt_anchor', priority='LOWEST'),
    dict(type='PlannerGRPOEvidenceHook', strict=False, priority='LOWEST'),
]
