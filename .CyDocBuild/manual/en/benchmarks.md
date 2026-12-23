---
id: benchmarks
title: Performance measurements
description: Interpret latency, accuracy, memory and the benchmark command.
section: CyNSD manual
order: 80
parent: overview
revision: 2
---

## RTX 3090 reference {#results}

Built-in torso + arm + sleeve character, GPU bake (`tiny` preset, 400 training poses, 200 at 100k),
errors on 32 unseen poses against the non-linear reference. GPU timestamps (median of 200 iterations,
best of 5 rounds); the output is a device-local interleaved vertex buffer (position + normal + tangent).
`MLP` is one CyNNL batch for all characters (CoopVec), `deform` is `cynsd_deform.slang`.

| vertices | K | chars | MLP (ms) | deform (ms) | total (ms) | per char (ms) | CPU 1 char (ms) | mean / max error mm (LBS) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 10k | 32 | 1 | 0.025 | 0.012 | 0.037 | 0.037 | 0.34 | 0.21 / 4.6 (7.80 / 87.3) |
| 10k | 32 | 16 | 0.045 | 0.039 | 0.085 | 0.005 | - | 0.21 / 4.6 (7.80 / 87.3) |
| 10k | 64 | 1 | 0.048 | 0.030 | 0.078 | 0.078 | 0.30 | 0.21 / 3.6 (7.80 / 87.3) |
| 10k | 64 | 16 | 0.049 | 0.055 | 0.104 | 0.007 | - | 0.21 / 3.6 (7.80 / 87.3) |
| 50k | 32 | 1 | 0.044 | 0.037 | 0.081 | 0.081 | 0.96 | 0.23 / 5.1 (7.78 / 87.3) |
| 50k | 32 | 16 | 0.045 | 0.173 | 0.218 | 0.014 | - | 0.23 / 5.1 (7.78 / 87.3) |
| 50k | 64 | 1 | 0.046 | 0.057 | 0.103 | 0.103 | 1.79 | 0.24 / 4.0 (7.78 / 87.3) |
| 50k | 64 | 16 | 0.047 | 0.249 | 0.296 | 0.019 | - | 0.24 / 4.0 (7.78 / 87.3) |
| 100k | 32 | 1 | 0.045 | 0.066 | 0.111 | 0.111 | 2.17 | 0.35 / 6.5 (7.78 / 87.3) |
| 100k | 32 | 16 | 0.046 | 0.328 | 0.374 | 0.023 | - | 0.35 / 6.5 (7.78 / 87.3) |
| 100k | 64 | 1 | 0.046 | 0.107 | 0.154 | 0.154 | 3.94 | 0.36 / 6.3 (7.78 / 87.3) |
| 100k | 64 | 16 | 0.048 | 0.502 | 0.550 | 0.034 | - | 0.36 / 6.3 (7.78 / 87.3) |

* The deform pass of a 50k-vertex character with K = 64 takes 0.057 ms; the MLP cost (~0.045 ms) is
  almost independent of the number of characters, so 16 characters cost 0.02 ms each.
* Accuracy: 21x to 38x lower mean error than plain LBS (7.8 mm -> 0.21-0.36 mm, max 87 mm -> 4-6 mm).
* VRAM per character type: FP16 basis 18.9 MiB (50k, K = 32) / 37.2 MiB (50k, K = 64) / 74.5 MiB
  (100k, K = 64), network 31-42 KiB, i.e. 8-16 % of the 400 raw FP32 training poses it reproduces.
* Mode 2 (per-vertex network, no basis): 0.32 ms (10k) / 0.94 ms (50k) per character, mean error
  1.9 mm: 10x more arithmetic for a 4x less accurate result on this character, a reference path.
* Bake time on the GPU: about 1 s of training for 50k vertices (+ PCA and validation on the CPU).

`cynsd-bench --dump-meshes DIR` exports one strong pose (126° elbow flexion, 74° wrist twist) of the
50k character: `lbs_only.obj` 12.4 mm mean error against `gt_pose.obj`, `cynsd_deformed.obj` (read
back from the GPU) 0.28 mm.


## Run the benchmark {#run}

~~~powershell
.\build\vk-release\bench\cynsd-bench.exe --report build/bench.md --dump-meshes build/meshes
~~~

The benchmark bakes every configuration on the GPU, then measures timestamps for 10k/50k/100k vertices × K=32/64 × 1/16 characters, memory and residual mode. `--dump-meshes` exports `rest.obj`, `gt_pose.obj`, `lbs_only.obj`, `cynsd_deformed.obj` plus a mesh-error README. `--previous` and `--influences` also measure the positions of the previous frame, and 8 skin influences per vertex against 4. Results depend on the GPU, driver, build and dataset; the table is a measurement of this synthetic rig, not a latency or accuracy guarantee for other characters.
