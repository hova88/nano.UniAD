_base_ = ["./base_e2e.py"]

# One real six-camera temporal sample, one optimizer update, no accuracy claim.
data = dict(
    samples_per_gpu=1,
    workers_per_gpu=0,
    train=dict(is_debug=False, smoke_index=8, queue_length=3),
)

# Stage 2 already freezes the image backbone, neck, BN and BEV encoder.
model = dict(
    queue_length=3,
)
load_from = "ckpts/uniad_base_track_map.pth"

optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))
total_epochs = 1
runner = dict(type="EpochBasedRunner", max_epochs=1)
checkpoint_config = dict(interval=1)
log_config = dict(interval=1, hooks=[dict(type="TextLoggerHook")])
evaluation = dict(interval=2)
custom_hooks = [
    dict(
        type="Stage2SmokeEvidenceHook",
        output="stage2_smoke_evidence.json",
        strict=True,
        priority="LOWEST",
    )
]
