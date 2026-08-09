# Stage 2 单卡 mini smoke

这个 smoke 只验收一次真实六相机、三帧 temporal queue 的五任务 forward、
backward 和 optimizer update，不复现 nuScenes trainval 精度，也不代表官方
20 epochs 训练。

## 数据

真实数据根目录是 `/data/nuscenes`，仓库中的 `data/nuscenes` 指向该目录；
`/data/unscenes` 是误写。只需要 `v1.0-mini`、四个 map expansion JSON 和
motion anchors，不需要下载完整 trainval。

本仓库用以下命令从 mini 自带的 ego pose 生成十个 pose-only CAN 文件。
加速度、角速度和速度被置零，因此这些文件只适用于链路 smoke，不能用于指标：

```bash
python tools/prepare_nuscenes_mini_metadata.py --dataroot data/nuscenes
mkdir -p data/infos
PYTHONPATH=. python tools/create_data.py nuscenes \
  --root-path data/nuscenes --out-dir data/infos \
  --extra-tag nuscenes --version v1.0-mini \
  --canbus data/nuscenes --max-sweeps 10
```

生成结果是 mini train 323 帧、val 81 帧。`mini_smoke.py` 固定选择
`smoke_index=8` 并让 dataset 长度为 1，因此一个 epoch 只产生一个
optimizer step；底层 dataset 仍从完整 mini info 读取此前两帧和未来标签。

## 运行

`uniad_dist_train.sh <config> 1` 可以运行单进程 DDP。正式 smoke 使用更低
开销的非 DDP 入口：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train.py \
  projects/configs/stage2_e2e/mini_smoke.py \
  --gpus 1 --no-validate \
  --work-dir projects/work_dirs/stage2_e2e/mini_smoke
```

配置加载 `ckpts/uniad_base_track_map.pth`，batch=1、queue=3、worker=0，
并沿用 Stage 2 对 backbone、neck、BN 和 BEV encoder 的冻结设置。五个
task loss 和所有可训练 task-head 参数均保持原始设置。

实测发现 pinned Torch 2.0.1/MMCV 1.7.2 环境的 MMCV FP16 wrapper 即使把
动态 loss scale 初值降到 1，tracking decoder/分类分支仍产生 NaN gradient，
AMP 因而连续跳步。这不是 loss-scale overflow，不能用梯度清洗冒充通过。
失败复现配置保留为 `mini_smoke_fp16_experimental.py`。通过配置使用 FP32，
实测仍低于 16 GiB；这是对原计划“FP16 动态 loss scaling”的证据驱动修正。
`Stage2SmokeEvidenceHook` 将有限 loss/gradient、各
任务头参数更新、AMP 是否跳步和 peak VRAM 写入
`stage2_smoke_evidence.json`；任何验收条件失败都会令命令非零退出。

## 结论边界

只有证据 JSON 中以下条件全部成立，才可称为 smoke 通过：

- loss 与所有已产生的 gradient 有限；
- optimizer step 未跳过；
- tracking、mapping、motion、occupancy、planning 五个任务头均有参数更新；
- peak reserved VRAM 小于 16 GiB。

mini smoke 不提供 nuScenes 官方指标。完整 trainval 数据到位后，20 epochs
训练和数据集评估是独立 gate。

## 2026-07-26 实测

最终默认配置在 RTX 4060 Ti 16GB 上完成 1/1 iteration，wall time 约
14.0 秒（data time 约 1.8 秒），总 loss `271.3976135`、grad norm
`223.6089`。五个任务头分别观测到 264、577、255、258、76 个 gradient
tensor，全部有限且每个头均发生参数更新。optimizer step 未跳过。

peak allocated 为 11,818,971,136 bytes（约 11.01 GiB），peak reserved 为
12,677,283,840 bytes（约 11.81 GiB），低于 16 GiB。正式证据见
`docs/evidence/stage2_mini_smoke_2026-07-26.json`；FP16 失败证据单独保存在
`docs/evidence/stage2_mini_smoke_fp16_failure_2026-07-26.json`。
