import copy

import pytest
import torch
import torch.nn as nn

from projects.mmdet3d_plugin.losses.grpo_loss import (
    compute_group_advantages,
    grpo_surrogate_loss,
)
from projects.mmdet3d_plugin.models.utils.lora import LoRALinear
from projects.mmdet3d_plugin.uniad.dense_heads.planning_head_grpo import PlanningHeadGRPO


def _build_head(**overrides):
    cfg = dict(
        bev_h=8,
        bev_w=8,
        embed_dims=32,
        planning_steps=6,
        loss_planning=dict(type='PlanningLoss'),
        loss_collision=[],
        with_adapter=False,
        grpo=dict(num_samples=3, lora_rank=4, lora_alpha=8.0),
    )
    cfg.update(overrides)
    return PlanningHeadGRPO(**cfg)


def _synthetic_inputs(batch_size=1, bev_h=8, bev_w=8, embed_dims=32, num_modes=2):
    device = torch.device('cpu')
    bev_embed = torch.randn(bev_h * bev_w, batch_size, embed_dims, device=device)
    bev_pos = torch.randn(batch_size, embed_dims, bev_h, bev_w, device=device)
    sdc_traj_query = torch.randn(3, batch_size, num_modes, embed_dims, device=device)
    sdc_track_query = torch.randn(batch_size, embed_dims, device=device)
    sdc_planning = torch.randn(1, 1, 6, 3, device=device)
    sdc_planning_mask = torch.ones(1, 1, 6, 2, device=device)
    command = torch.tensor([2], device=device)
    outs_motion = dict(
        sdc_traj_query=sdc_traj_query,
        sdc_track_query=sdc_track_query,
        bev_pos=bev_pos,
    )
    return bev_embed, outs_motion, sdc_planning, sdc_planning_mask, command


def test_lora_disabled_matches_base():
    base = nn.Linear(16, 8, bias=True)
    base.weight.data.normal_(0, 0.02)
    base.bias.data.zero_()
    frozen = copy.deepcopy(base)
    lora = LoRALinear(base, rank=4, alpha=8.0)
    lora.lora_A.data.normal_(0, 0.1)
    lora.lora_B.data.normal_(0, 0.1)
    x = torch.randn(2, 16)
    lora.set_lora_enabled(False)
    assert torch.allclose(lora(x), frozen(x), atol=1e-6)


def test_sample_shapes():
    head = _build_head()
    bev_embed, outs_motion, sdc_planning, sdc_planning_mask, command = _synthetic_inputs()
    out = head.forward_train(
        bev_embed, outs_motion, sdc_planning, sdc_planning_mask, command)
    samples = out['outs_motion']['traj_samples']
    log_prob = out['outs_motion']['log_prob']
    assert samples.shape == (1, 3, 6, 2)
    assert log_prob.shape == (1, 3)


def test_group_advantages_zero_mean():
    reward = torch.tensor([[1.0, 2.0, 3.0], [0.5, 0.5, 0.5]])
    adv = compute_group_advantages(reward)
    assert adv.mean(dim=1).abs().max() < 1e-5


def test_grpo_loss_finite():
    head = _build_head()
    head.train()
    bev_embed, outs_motion, sdc_planning, sdc_planning_mask, command = _synthetic_inputs()
    out = head.forward_train(
        bev_embed, outs_motion, sdc_planning, sdc_planning_mask, command)
    losses = out['losses']
    total = losses['loss_grpo'] + losses['loss_kl'] + losses['loss_ade']
    assert torch.isfinite(total).all()
    total.backward()
    assert all(
        torch.isfinite(p.grad).all()
        for p in head.parameters()
        if p.requires_grad and p.grad is not None
    )


def test_only_lora_logstd_grad():
    head = _build_head()
    head.freeze_for_posttrain()
    bev_embed, outs_motion, sdc_planning, sdc_planning_mask, command = _synthetic_inputs()
    out = head.forward_train(
        bev_embed, outs_motion, sdc_planning, sdc_planning_mask, command)
    loss = out['losses']['loss_grpo'] + out['losses']['loss_kl'] + out['losses']['loss_ade']
    loss.backward()
    trainable_names = []
    for name, param in head.named_parameters():
        if not param.requires_grad:
            assert param.grad is None, name
            continue
        assert 'lora_' in name or name.endswith('log_std'), name
        trainable_names.append(name)
    assert any('log_std' in name for name in trainable_names)
    assert any('lora_B' in name for name in trainable_names)
    grads = [
        param.grad
        for name, param in head.named_parameters()
        if param.requires_grad and param.grad is not None
    ]
    assert grads, 'expected at least one trainable gradient'


def test_base_params_frozen_after_step():
    head = _build_head()
    head.freeze_for_posttrain()
    snapshots = {
        name: param.detach().clone()
        for name, param in head.named_parameters()
        if not param.requires_grad
    }
    trainable = [p for p in head.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=1e-3)
    bev_embed, outs_motion, sdc_planning, sdc_planning_mask, command = _synthetic_inputs()
    out = head.forward_train(
        bev_embed, outs_motion, sdc_planning, sdc_planning_mask, command)
    loss = out['losses']['loss_grpo'] + out['losses']['loss_kl'] + out['losses']['loss_ade']
    loss.backward()
    optimizer.step()
    for name, before in snapshots.items():
        after = dict(head.named_parameters())[name].detach()
        assert torch.equal(before, after), name


def test_inference_deterministic_mean():
    head = _build_head()
    head.eval()
    bev_embed, outs_motion, _, _, command = _synthetic_inputs()
    bev_pos = outs_motion['bev_pos']
    out1 = head(
        bev_embed, None, bev_pos,
        outs_motion['sdc_traj_query'], outs_motion['sdc_track_query'], command)
    out2 = head(
        bev_embed, None, bev_pos,
        outs_motion['sdc_traj_query'], outs_motion['sdc_track_query'], command)
    assert torch.allclose(out1['sdc_traj'], out2['sdc_traj'], atol=1e-6)


def test_grpo_surrogate_finite():
    new_log_prob = torch.randn(2, 4, requires_grad=True)
    old_log_prob = new_log_prob.detach()
    advantages = compute_group_advantages(torch.randn(2, 4))
    loss, metrics = grpo_surrogate_loss(new_log_prob, old_log_prob, advantages)
    assert torch.isfinite(loss)
    assert torch.isfinite(metrics['ppo_ratio'])
