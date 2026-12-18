<div align="center">
<h1>DAFIC: Depth-guided Geometric Adaptation for Few-shot Image Classification</h1>

Zhiqi Miao <sup>1</sup> · Estefanía Talavera <sup>2</sup> · Weichuan Zhang <sup>3</sup> · Jiapan Guo <sup>1</sup>

<sup>1</sup> University of Groningen ·
<sup>2</sup> University of Twente ·
<sup>3</sup> Shaanxi University of Science and Technology

[![arXiv](https://img.shields.io/badge/arXiv-DAFIC-b31b1b.svg)](https://arxiv.org/abs/2610.28856)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-blue)](https://arxiv.org/pdf/2610.28856)
</div>

Official code for DAFIC: Depth-guided Geometric Adaptation for Few-shot Image Classification, accepted at [WACV 2027](https://wacv.thecvf.com) (Main Conference Track). DAFIC uses monocular depth maps as geometric guidance for representation learning, few-shot adaptation, and patch-level few-shot matching. 

## Repository Layout

```text
DAFIC/
├── config/                         # Dataset & shot Config files
├── core/                           # Trainer, models, dataloaders
├── results/                        # Default results directory
├── run_trainer.py                  # Main entry file
├── general_runner.sh               # Runner for most datasets
├── tiered_runner.sh                # Runner for tieredImageNet
├── requirements.txt                # Environment Setup  
├── Opt__Depth_map_extraction/      # (Optional) Depth Extraction 
└── Opt__FewTrue_RGBDpretrain/      # (Optional) RGB-D MIM pretrain
```

---

## 1. Environment

Python **3.10**, PyTorch **2.0.0 (CUDA 11.7)**. See `requirements.txt`.

```bash
python -m venv dafic_env
source dafic_env/bin/activate

pip install torch==2.0.0 torchvision==0.15.1 torchaudio==2.0.1 \
  --index-url https://download.pytorch.org/whl/cu117
pip install -r requirements.txt
```

Point the `source .../bin/activate` lines in the `.sh` scripts to your env.

---

## 2. Data & Checkpoints Download

| Resource | Link |
|----------|------|
| 1) FSIC datasets | [Provided by DN4](https://drive.google.com/drive/u/0/folders/1SEoARH5rADckI-_gZSQRkLclrunL-yb0) |
| 2) Our RGB-D MIM pretrained checkpoints | [ClickHere](https://huggingface.co/MeowMeowMiao/DAFIC_checkpoints/tree/main/DAFIC_pretrained_checkpoints) |
| 3) Our cached/pre-extracted depth `.npy`  | [ClickHere](https://huggingface.co/MeowMeowMiao/DAFIC_checkpoints/tree/main/DAFIC_depthmaps_npy_fromDA2) |

In each `config/*.yaml`, set yours:

| Key | Meaning |
|-----|---------|
| `data_root` | dataset root |
| `depth_npy_path` | Folder of depth `.npy` files |
| `pretrain_path` | RGB-D pretrained checkpoint |
| `result_root` | Output directory |

## 3. Depth Maps Extraction

DAFIC needs one `.npy` depth map per RGB image (same basename, no extension).

**Option A — download from [Here](https://huggingface.co/MeowMeowMiao/DAFIC_checkpoints/tree/main/DAFIC_depthmaps_npy_fromDA2)**  
We directly privide depth .npy files, especially for the large dataset with time-consuming extraction, e.g. tieredImageNet:


**Option B — extract yourself**  
Use [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) with our example under `Opt__Depth_map_extraction/`:

1. Clone Depth Anything V2 and put `Tiered_depthmaps_extraction.py` as an example into that repo (or adapt paths).
2. Edit / run `Tiered_depthmaps_extraction.sh` as a template (activate env, set `--save_path`, `--setname`, `--weights_path`).
3. Point `depth_npy_path` to the saved `.npy` folder.

---

## 4. (Optional) RGB-D MIM Pretraining based on [FewTrue](https://github.com/mrkshllr/FewTURE)

We provide a FewTrue-based RGB-D MIM pretraining codebase in `Opt__FewTrue_RGBDpretrain/`.  
Use `FewTrue_RGBDpretrain_script.sh` to start the pretraining (multi-GPU `torchrun` example). Edit:

- virtual env path
- `--data_path` (RGB dataset root)
- `--depth_npy_path` (folder of depth `.npy` maps)
- `--output_dir`

**(You can skip this step and directly use our released RGB-D pretraining checkpoints!)**

---

## 5. Run DAFIC
Notes:  Before running DAFIC, please ensure that the pretrained RGB-D checkpoints, datasets, and their corresponding depth maps have been properly prepared and placed in the correct directories.

**1) Most datasets** — Update the paths in the corresponding YAML configuration file, then run:

```bash
bash general_runner.sh
# or: python3 run_trainer.py --model_yaml cifarfs_DAFIC_1shot.yaml
```

Configs (under `config/`):

| Dataset | 1-shot / 5-shot | Runner |
|---------|-----------------|--------|
| miniImageNet | `mini_DAFIC_*.yaml` | `general_runner.sh` |
| CIFAR-FS | `cifarfs_DAFIC_*.yaml` | `general_runner.sh` |
| FC100 | `fc100_DAFIC_*.yaml` | `general_runner.sh` |
| CUB | `CUB_DAFIC_*.yaml` | `general_runner.sh` |
| Stanford Cars | `stanfordcars_DAFIC_*.yaml` | `general_runner.sh` |
| tieredImageNet | `tiered_DAFIC_*.yaml` | `tiered_runner.sh` |

**2) TieredImageNet** — large data; `tiered_runner.sh` copies RGB + depth archives to `$TMPDIR`, extracts, then trains. Adjust the `cp` source paths first:

```bash
bash tiered_runner.sh
```

## Acknowledgements

This codebase builds upon [LibFewShot](https://github.com/rl-vig/libfewshot), an excellent open-source library that provides unified implementations of numerous classical few-shot learning methods. We also sincerely thank [CPEA](https://github.com/FushengHao/CPEA), [FewTrue](https://github.com/mrkshllr/FewTURE), [DN4](https://github.com/WenbinLee/DN4), [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) and the broader few-shot action recognition community for open-source code and resources.

## License

The original DAFIC code is released under the [MIT License](LICENSE). Third-party code included in this repository keeps its own license; see [NOTICE](NOTICE) and [licenses/](licenses/). Pretrained models, datasets and the released depth maps are subject to the terms of their original providers.

## Citation

If you find this work helpful, please consider giving us a star and citing our paper:
```bibtex
@article{miao2026dafic,
  title={Depth-guided Geometric Adaptation for Few-shot Image Classification},
  author={Miao, Zhiqi and Talavera, Estefanía and Zhang, Weichuan and Guo, Jiapan},
  journal={arXiv preprint arXiv:2610.28856},
  year={2026}
}
```



