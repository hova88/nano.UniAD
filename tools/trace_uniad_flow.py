#!/usr/bin/env python3
"""Trace a real UniAD call into JSONL, fixtures, profiler and tensor maps.

This is an oracle/evidence tool, not part of the production runtime. It records
module boundaries, saved-tensor lifetime, source locations, CUDA timings and a
PyTorch profiler trace for one deterministic batch.
"""

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mmcv
import numpy as np
import torch
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint
from mmdet3d.models import build_model

from projects.mmdet3d_plugin.datasets import custom_build_dataset
from projects.mmdet3d_plugin.datasets.builder import build_dataloader


def tensors(value):
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from tensors(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from tensors(child)


def tensor_meta(tensor):
    return {
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "dtype": str(tensor.dtype).replace("torch.", ""),
        "device": str(tensor.device),
        "layout": str(tensor.layout).replace("torch.", ""),
        "nbytes": tensor.numel() * tensor.element_size(),
        "requires_grad": tensor.requires_grad,
        "contiguous": tensor.is_contiguous(),
    }


class FlowTrace:
    def __init__(self, model, output, fixtures):
        self.model = model
        self.output = output
        self.fixtures = fixtures
        self.records = []
        self.pending = {}
        self.calls = {}
        self.events = []
        self.handles = []
        self.saved_live = {}
        self.saved_serial = 0

    def install(self):
        for name, module in self.model.named_modules():
            self.handles.append(module.register_forward_pre_hook(
                lambda mod, inp, n=name: self.pre(n, mod, inp)))
            self.handles.append(module.register_forward_hook(
                lambda mod, inp, out, n=name: self.post(n, mod, inp, out)))

    def remove(self):
        for handle in self.handles:
            handle.remove()

    def pre(self, name, module, inputs):
        call = self.calls.get(name, 0)
        self.calls[name] = call + 1
        key = (name, call)
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        torch.cuda.nvtx.range_push(f"uniad::{name or '<root>'}#{call}")
        self.pending[name] = (key, start, time.perf_counter_ns())

    def post(self, name, module, inputs, output):
        key, start, cpu_start = self.pending.pop(name)
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        torch.cuda.nvtx.range_pop()
        try:
            source = inspect.getsourcefile(type(module))
            line = inspect.getsourcelines(type(module))[1]
        except (OSError, TypeError):
            source, line = None, None
        record = {
            "kind": "module",
            "module": name or "<root>",
            "call": key[1],
            "operator": f"{type(module).__module__}.{type(module).__name__}",
            "source": source,
            "line": line,
            "inputs": [tensor_meta(t) for t in tensors(inputs)],
            "outputs": [tensor_meta(t) for t in tensors(output)],
            "cpu_enqueue_us": (time.perf_counter_ns() - cpu_start) / 1000.0,
        }
        self.records.append(record)
        self.events.append((record, start, end))
        signature = hashlib.sha256(json.dumps(
            [record["operator"], record["inputs"], record["outputs"]],
            sort_keys=True).encode()).hexdigest()[:20]
        target = self.fixtures / f"{signature}.pt"
        if not target.exists():
            samples = []
            for tensor in tensors(output):
                flat = tensor.detach().contiguous().view(-1)
                samples.append({
                    "meta": tensor_meta(tensor),
                    "sample": flat[:4096].cpu(),
                    "full_sha256": hashlib.sha256(
                        flat.cpu().numpy().tobytes()).hexdigest()
                    if tensor.numel() * tensor.element_size() <= 1024**2
                    else None,
                })
            torch.save({"record": record, "outputs": samples}, target)

    def pack(self, tensor):
        serial = self.saved_serial
        self.saved_serial += 1
        self.saved_live[id(tensor)] = serial
        self.records.append({
            "kind": "saved_tensor_pack",
            "tensor_id": serial,
            "tensor": tensor_meta(tensor),
        })
        return tensor

    def unpack(self, tensor):
        serial = self.saved_live.pop(id(tensor), None)
        self.records.append({
            "kind": "saved_tensor_unpack",
            "tensor_id": serial,
            "tensor": tensor_meta(tensor),
        })
        return tensor

    def finish(self):
        torch.cuda.synchronize()
        for record, start, end in self.events:
            record["cuda_elapsed_ms"] = start.elapsed_time(end)
        with self.output.open("w") as handle:
            for record in self.records:
                handle.write(json.dumps(record, sort_keys=True) + "\n")


def checkpoint_map(model, checkpoint, records, target):
    state = torch.load(checkpoint, map_location="cpu")
    state = state.get("state_dict", state)
    observed = {r["module"]: r for r in records if r["kind"] == "module"}
    mapping = []
    for key, value in sorted(state.items()):
        if not torch.is_tensor(value):
            continue
        normalized = key[7:] if key.startswith("module.") else key
        module_name = normalized.rsplit(".", 1)[0]
        consumer = module_name
        while consumer and consumer not in observed:
            consumer = consumer.rsplit(".", 1)[0] if "." in consumer else ""
        mapping.append({
            "checkpoint_key": key,
            "shape": list(value.shape),
            "dtype": str(value.dtype).replace("torch.", ""),
            "runtime_module": consumer or None,
            "consumer_operator": observed.get(consumer, {}).get("operator"),
        })
    target.write_text(json.dumps(mapping, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("checkpoint")
    parser.add_argument("--output-dir", default="evidence/torch-trace")
    parser.add_argument("--mode", choices=("train", "infer"), default="infer")
    args = parser.parse_args()

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(False)

    out = Path(args.output_dir)
    fixtures = out / "fixtures"
    fixtures.mkdir(parents=True, exist_ok=True)
    cfg = mmcv.Config.fromfile(args.config)
    if hasattr(cfg, "plugin_dir"):
        import projects.mmdet3d_plugin  # noqa: F401
    dataset_cfg = cfg.data.train if args.mode == "train" else cfg.data.test
    dataset = custom_build_dataset(dataset_cfg)
    loader = build_dataloader(
        dataset, 1, 0, 1, dist=False, shuffle=False,
        shuffler_sampler=cfg.data.shuffler_sampler,
        nonshuffler_sampler=cfg.data.nonshuffler_sampler)
    batch = next(iter(loader))
    model = build_model(cfg.model, train_cfg=cfg.get("train_cfg"),
                        test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, args.checkpoint, map_location="cpu")
    model = MMDataParallel(model.cuda().eval(), device_ids=[0])
    trace = FlowTrace(model.module, out / "calls.jsonl", fixtures)
    trace.install()

    activities = [torch.profiler.ProfilerActivity.CPU,
                  torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(
            activities=activities, record_shapes=True, profile_memory=False,
            with_stack=False) as profiler:
        with torch.autograd.graph.saved_tensors_hooks(trace.pack, trace.unpack):
            if args.mode == "train":
                model.train()
                result = model.train_step(batch, optimizer=None)
                result["loss"].backward()
            else:
                with torch.no_grad():
                    result = model(return_loss=False, rescale=True, **batch)
    trace.remove()
    trace.finish()
    profiler.export_chrome_trace(str(out / "cuda_trace.json"))
    cuda_kernel_events = sum(
        1 for event in profiler.events()
        if "CUDA" in str(getattr(event, "device_type", ""))
    )
    checkpoint_map(model.module, args.checkpoint, trace.records,
                   out / "checkpoint_runtime_map.json")
    torch.save(result, out / "stage_boundary_result.pt")

    module_records = [r for r in trace.records if r["kind"] == "module"]
    peak = torch.cuda.max_memory_reserved()
    (out / "README.zh-CN.md").write_text(
        "# UniAD PyTorch 算子流证据\n\n"
        f"- 模式：`{args.mode}`\n"
        f"- module 调用数：{len(module_records)}\n"
        f"- saved tensor 事件数：{len(trace.records) - len(module_records)}\n"
        f"- 峰值 reserved VRAM：{peak / 1024**3:.3f} GiB\n"
        "- `calls.jsonl`：逐 module 调用、shape/layout/dtype/生命周期/CUDA 时间。\n"
        f"- profiler CUDA 活动数：{cuda_kernel_events}（0 表示 CUPTI 不可用）。\n"
        "- `cuda_trace.json`：PyTorch profiler 时间线；是否含 kernel 以上一项为准。\n"
        "- `checkpoint_runtime_map.json`：checkpoint key 到已观测消费 module。\n"
        "- `fixtures/`：唯一 operator/shape 的输出样本与可行时完整 SHA256。\n\n"
        "这些产物证明逐调用与图级 oracle；不构成 nuScenes 数据集精度结论。\n"
    )
    print(out)


if __name__ == "__main__":
    main()
