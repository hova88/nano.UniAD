_base_ = ["./mini_smoke.py"]

# Diagnostic only on the pinned Torch 2.0.1/MMCV 1.7.2 environment. Even an
# initial scale of 1 produces non-finite tracking-head gradients, so the strict
# evidence hook intentionally fails instead of silently accepting a skipped
# optimizer step.
fp16 = dict(loss_scale=dict(init_scale=1.0, growth_interval=2000))
