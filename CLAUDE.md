# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Layout

Fork of the official RT-DETR / RT-DETRv2 repo (lyuwenyu/RT-DETR). Four independent, self-contained implementations — no shared code between them; each has its own `requirements.txt`, `configs/`, `src/` and `tools/`:

- `rtdetrv2_pytorch/` — RT-DETRv2 (PyTorch). The one `hubconf.py` at the root loads (`torch.hub`).
- `rtdetr_pytorch/` — RT-DETR v1 (PyTorch). Near-identical structure to v2.
- `rtdetr_paddle/`, `rtdetrv2_paddle/` — PaddlePaddle versions (`rtdetr_paddle/` vendors a full `ppdet/`; `rtdetrv2_paddle/` only points to PaddleDetection). Not used for local work here.
- `benchmark/` — speed-test helpers (TensorRT, YOLOv8 comparisons), not part of training.

There is no test suite or linter configured. Run everything from inside the version directory (`cd rtdetrv2_pytorch`): `tools/*.py` do `sys.path.insert(0, '..')` and configs/checkpoint paths are relative to it.

## Commands (run from `rtdetrv2_pytorch/` or `rtdetr_pytorch/`)

```bash
pip install -r requirements.txt

# train (multi-GPU); single GPU: `python tools/train.py -c ...`
torchrun --master_port=9909 --nproc_per_node=4 tools/train.py -c configs/rtdetrv2/rtdetrv2_r50vd_6x_coco.yml --use-amp --seed=0
# eval only
torchrun --nproc_per_node=4 tools/train.py -c <config> -r <checkpoint> --test-only
# fine-tune from pretrained weights (-t and -r are mutually exclusive; -t accepts a URL)
torchrun --nproc_per_node=4 tools/train.py -c <config> -t <checkpoint> --use-amp --seed=0

# export
python tools/export_onnx.py -c <config> -r <checkpoint> --check    # --check validates with onnx.checker (+ onnxruntime output comparison in v2)
python tools/export_trt.py -i model.onnx                           # v2 only
python tools/run_profile.py ...                                    # v2 only: params / FLOPs

# inference (v2): references/deploy/rtdetrv2_{torch,onnxruntime,tensorrt}.py
```

**AMP flag differs between versions:** v2 uses `--use-amp`, v1 uses `--amp`. The SLURM scripts already reflect this.

Config values can be overridden at the CLI with `-u key=value ...` (`--update`); CLI args (`--output-dir`, `--seed`, `-r`, `-t`, ...) take priority and are merged into the YAML config.

## Cluster (SLURM)

`tools/train_multigpu.slurm` exists in both `rtdetr_pytorch/` and `rtdetrv2_pytorch/` (they differ only in job name, conda env, config/checkpoint, AMP flag). Submit with `sbatch` **from the version directory** (it `cd`s to `$SLURM_SUBMIT_DIR` and expects `logs/` and `checkpoints/<pretrained>.pth` relative to it). Cluster-specific details that are easy to break:
- Conda is stripped from `PATH` before `module load` (EasyBuild's python breaks under miniconda), then re-sourced; `set -u` is enabled only after conda activation.
- Hardcoded to `--gres=gpu:a40:1 --nodelist=gpu04`, CUDA 11.8 / GCC 12.2, conda envs `rtdetr` (v1) / `rtdetrv2` (v2).
- Checkpoint must be downloaded beforehand from the login node (nodes may lack network); `*.pth` and `output/` are gitignored.

## Architecture (PyTorch versions)

Everything is config-driven through a registry; reading one model's behavior takes several files:

1. **`src/core/workspace.py`** — `@register()` decorator puts classes/functions in `GLOBAL_CONFIG` and extracts an init-signature schema (`__inject__`, `__share__` class attrs control dependency injection and shared params). `create(name, global_cfg)` instantiates by name, recursively resolving injected modules from config.
2. **`src/core/yaml_config.py` / `yaml_utils.py`** — `YAMLConfig` loads YAML, resolves `__include__` lists (deep-merged in order, later wins), and lazily builds `model`, `criterion`, `postprocessor`, `optimizer`, `lr_scheduler`, `train_dataloader`, etc. via `create()`.
3. **Configs** — `configs/<model>/<name>.yml` includes `configs/dataset/*.yml`, `configs/runtime.yml`, and `configs/<model>/include/{dataloader,optimizer,<arch>}.yml`. The arch include names the registered modules (`RTDETR: {backbone: PResNet, encoder: HybridEncoder, decoder: RTDETRTransformerv2}`) and their hyperparameters. To add a model variant, usually add a small YAML overriding an include rather than touching code. Dataset paths (`img_folder`, `ann_file`) live in `configs/dataset/coco_detection.yml`.
4. **`src/zoo/rtdetr/`** — the model: `RTDETR` (arch) = backbone (`PResNet`, HGNetv2, ...) → `HybridEncoder` → `RTDETRTransformer(v2)` decoder, plus `RTDETRCriterion(v2)` (VFL/L1/GIoU losses with `HungarianMatcher`) and `RTDETRPostProcessor`. v2 adds per-level `num_points`, `cross_attn_method: default|discrete`, `query_select_method`.
5. **`src/solver/`** — `TASKS[cfg.yaml_cfg['task']]` (`detection` or classification) selects the solver; `det_solver.py` runs `fit()`/`val()` using `det_engine.py` (train/eval loops, AMP, EMA, COCO eval).
6. **`src/data/`, `src/optim/`, `src/misc/`** — COCO dataset + transforms (registered the same way), EMA/warmup/AMP, distributed setup (`dist_utils.setup_distributed`).

`rtdetr_pytorch` has the same shape but its sources live under `src/nn/` (arch/backbone/criterion/postprocessor) and `src/zoo/`, and configs sit under `configs/rtdetr/`.

Custom datasets: set `remap_mscoco_category: False` in the dataset config; otherwise category IDs are remapped using `mscoco_category2name` in the COCO dataset code. Output goes to `output_dir` set in each config (`./output/<name>`, gitignored).

## Work in progress

`rtdetrv2_pytorch/tools/export_onnx.py` has uncommitted changes: with `--check` it now also runs the exported model in onnxruntime (CPU) and compares `labels/boxes/scores` against PyTorch, raising on mismatch.
