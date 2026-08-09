#!/usr/bin/env python3
"""Generate TrackFormer decoder/refinement oracles from a shared BEV boundary.

The production C/CUDA runtime can dump its complete first-frame encoder output
as row-major float32 ``[40000, 256]``.  Feeding that exact boundary into the
released PyTorch decoder isolates decoder correctness from known upstream
visual-prefix drift.  The resulting JSON records deterministic 32-value
windows for every decoder state, regression branch, and refined reference.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import mmcv
import numpy as np
import torch
from mmcv.runner import load_checkpoint
from mmdet3d.models import build_model


def window(tensor, count=32):
    return tensor.detach().float().contiguous().view(-1)[:count].cpu().tolist()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("checkpoint")
    parser.add_argument("encoder_boundary")
    parser.add_argument("--output", required=True)
    parser.add_argument("--track-state")
    parser.add_argument("--track-regression")
    parser.add_argument("--track-reference")
    args = parser.parse_args()

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark = False

    repository_root = Path(__file__).resolve().parents[1]
    if str(repository_root) not in sys.path:
        sys.path.insert(0, str(repository_root))
    cfg = mmcv.Config.fromfile(args.config)
    if hasattr(cfg, "plugin_dir"):
        import projects.mmdet3d_plugin  # noqa: F401
    model = build_model(
        cfg.model, train_cfg=cfg.get("train_cfg"),
        test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, args.checkpoint, map_location="cpu")
    model = model.cuda().eval()

    boundary_path = Path(args.encoder_boundary)
    boundary = np.fromfile(boundary_path, dtype=np.float32)
    expected = 40000 * 256
    if boundary.size != expected:
        raise ValueError(
            f"{boundary_path} contains {boundary.size} floats, "
            f"expected {expected}")
    bev = torch.from_numpy(boundary.reshape(40000, 1, 256)).cuda()

    with torch.no_grad():
        tracks = model._generate_empty_tracks()
        states, initial_reference, references = (
            model.pts_bbox_head.transformer.get_states_and_refs(
                bev,
                tracks.query,
                model.pts_bbox_head.bev_h,
                model.pts_bbox_head.bev_w,
                reference_points=tracks.ref_pts,
                reg_branches=model.pts_bbox_head.reg_branches,
                cls_branches=None,
                img_metas=None))
        records = []
        for layer in range(states.shape[0]):
            state = states[layer].permute(1, 0, 2)
            regression = model.pts_bbox_head.reg_branches[layer](state)
            records.append({
                "layer": layer,
                "state_shape": list(state.shape),
                "state_window": window(state),
                "regression_shape": list(regression.shape),
                "regression_window": window(regression),
                "reference_shape": list(references[layer].shape),
                "reference_window": window(references[layer]),
            })
        final_state = states[-1].permute(1, 0, 2)
        class_logits = model.pts_bbox_head.cls_branches[-1](final_state)
        past_trajectory = (
            model.pts_bbox_head.past_traj_reg_branches[-1](final_state))
        boxes = model.pts_bbox_head.reg_branches[-1](final_state).clone()
        box_reference = references[-2].clamp(
            min=1e-5, max=1.0 - 1e-5)
        box_reference = torch.log(box_reference / (1.0 - box_reference))
        boxes[..., :2] = (boxes[..., :2] + box_reference[..., :2]).sigmoid()
        boxes[..., 4:5] = (
            boxes[..., 4:5] + box_reference[..., 2:3]).sigmoid()
        boxes[..., 0:1] = boxes[..., 0:1] * 102.4 - 51.2
        boxes[..., 1:2] = boxes[..., 1:2] * 102.4 - 51.2
        boxes[..., 4:5] = boxes[..., 4:5] * 8.0 - 5.0

    payload = {
        "schema": "uniad.c/track-decoder-oracle-v1",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "config": str(Path(args.config).resolve()),
        "shared_input": {
            "path": str(boundary_path.resolve()),
            "shape": [40000, 1, 256],
            "dtype": "float32",
            "sha256": file_sha256(boundary_path),
        },
        "initial_reference_window": window(initial_reference),
        "layers": records,
        "final_outputs": {
            "class_logits_shape": list(class_logits.shape),
            "class_logits_window": window(class_logits),
            "box_shape": list(boxes.shape),
            "box_window": window(boxes),
            "past_trajectory_shape": list(past_trajectory.shape),
            "past_trajectory_window": window(past_trajectory),
        },
        "claim_scope": (
            "Decoder/refinement operator equivalence from the recorded shared "
            "BEV boundary; this is not an upstream visual or end-to-end gate."
        ),
    }
    direct_paths = (
        args.track_state, args.track_regression, args.track_reference)
    if any(direct_paths) and not all(direct_paths):
        raise ValueError(
            "--track-state, --track-regression and --track-reference "
            "must be supplied together")
    if all(direct_paths):
        direct_state = torch.from_numpy(
            np.fromfile(args.track_state, dtype=np.float32).reshape(
                1, 901, 256)).cuda()
        direct_regression = torch.from_numpy(
            np.fromfile(args.track_regression, dtype=np.float32).reshape(
                1, 901, 10)).cuda()
        direct_reference = torch.from_numpy(
            np.fromfile(args.track_reference, dtype=np.float32).reshape(
                1, 901, 3)).cuda()
        with torch.no_grad():
            direct_class = model.pts_bbox_head.cls_branches[-1](direct_state)
            direct_past = (
                model.pts_bbox_head.past_traj_reg_branches[-1](direct_state))
            direct_boxes = direct_regression.clone()
            logits = direct_reference.clamp(
                min=1e-5, max=1.0 - 1e-5)
            logits = torch.log(logits / (1.0 - logits))
            direct_boxes[..., :2] = (
                direct_boxes[..., :2] + logits[..., :2]).sigmoid()
            direct_boxes[..., 4:5] = (
                direct_boxes[..., 4:5] + logits[..., 2:3]).sigmoid()
            direct_boxes[..., :2] = direct_boxes[..., :2] * 102.4 - 51.2
            direct_boxes[..., 4:5] = direct_boxes[..., 4:5] * 8.0 - 5.0
            direct_scores, direct_classes = (
                direct_class[0, :900].sigmoid().max(dim=-1))
            direct_selected = torch.nonzero(
                direct_scores >= 0.4, as_tuple=False).view(-1)[:300]
            qim_queries = 32
            qim_query = model.query_embedding.weight[:qim_queries].half().float()
            qim_pos = qim_query[:, :256]
            qim_feat = qim_query[:, 256:]
            qim_output = direct_state[0, :qim_queries]
            qim_qk = qim_pos + qim_output
            qim_attended = model.query_interact.self_attn(
                qim_qk[:, None], qim_qk[:, None],
                value=qim_output[:, None])[0][:, 0]
            qim_target = model.query_interact.norm1(
                qim_output + qim_attended)
            qim_ffn = model.query_interact.linear2(torch.relu(
                model.query_interact.linear1(qim_target)))
            qim_target = model.query_interact.norm2(qim_target + qim_ffn)
            qim_feat_update = model.query_interact.linear_feat2(torch.relu(
                model.query_interact.linear_feat1(qim_target)))
            qim_result = model.query_interact.norm_feat(
                qim_feat + qim_feat_update)
        payload["direct_head_inputs"] = {
            "state_sha256": file_sha256(args.track_state),
            "regression_sha256": file_sha256(args.track_regression),
            "reference_sha256": file_sha256(args.track_reference),
        }
        payload["direct_final_outputs"] = {
            "class_logits_window": window(direct_class),
            "box_window": window(direct_boxes),
            "past_trajectory_window": window(direct_past),
            "score_window": window(direct_scores),
            "class_window": window(direct_classes),
            "selected_count": int(direct_selected.numel()),
            "selected_indices_window": window(direct_selected),
        }
        payload["direct_query_interaction"] = {
            "active_queries": qim_queries,
            "output_shape": list(qim_result.shape),
            "output_window": window(qim_result),
        }
    Path(args.output).write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}: {len(records)} decoder layers")


if __name__ == "__main__":
    main()
