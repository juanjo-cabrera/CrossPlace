# CrossPlace

**Cross-modal place recognition between fisheye cameras and LiDAR via a unified descriptor space**

Juan José Cabrera, Marcos Alfaro, María Flores, Álvaro Martínez, Arturo Gil, Luis Payá —
*Expert Systems With Applications* 328 (2026) 132838 ·
[paper](https://doi.org/10.1016/j.eswa.2026.132838) ·
[project page](https://juanjo-cabrera.github.io/projects-CrossPlace/)

CrossPlace localises a fisheye-camera query in a LiDAR map (2D-3D) and a LiDAR query in a camera
map (3D-2D) with a single model. Both sensors are transformed into the same three *bridging
sources* — **intensity**, **depth** and **semantics** — rendered as 64 × 1024 panoramic images.
Each source is embedded by its own CosPlace (ResNet-152) branch whose weights are shared by both
sensors, and the final descriptor is the concatenation of the three branch descriptors (late
fusion).

| Branch    | Camera (2D) input                                      | LiDAR (3D) input                                              |
|-----------|--------------------------------------------------------|---------------------------------------------------------------|
| depth     | Depth Anything V2-L, ego-vehicle inpainted, power p=5  | range image, vertically interpolated                          |
| semantic  | SegFormer-B5 (Cityscapes), ego-vehicle set to *road*   | MinkUNet34C, vertically interpolated, ego-vehicle set to *road* |
| intensity | grayscale panorama, ego-vehicle inpainted              | remission image, vertically interpolated                      |

---

## Results

KITTI-360, SaliencyI2PLoc protocol, Recall@1 averaged over the 8 query/database combinations
(Test: urban 00 and highway 03; Further Test: urban 18 and highway 07; 2D-3D = camera queries
against a LiDAR database, 3D-2D = the reverse). Released models = `final` checkpoints of
`python train.py --branch {depth,semantic,intensity}` (default seed), evaluated with
`python eval/evaluate.py --ablation` and `python eval/evaluate.py --distances 1 2 5 10 20`.
The results of the released weights differ slightly from those reported in the paper; paper values
are shown below each row in small font.

**R@1 (%) at d = 10 m, each branch and fusion strategy (paper Table 10).** Upper row: this release; lower row (grey): paper.

| | 00 2D-3D | 00 3D-2D | 03 2D-3D | 03 3D-2D | 18 2D-3D | 18 3D-2D | 07 2D-3D | 07 3D-2D | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Intensity | 98.49 | 98.49 | 76.49 | 74.01 | 96.01 | 93.57 | 70.21 | 67.02 | **84.29** |
| <sub>paper</sub> | <sub>98.19</sub> | <sub>97.89</sub> | <sub>76.98</sub> | <sub>76.49</sub> | <sub>96.34</sub> | <sub>92.57</sub> | <sub>68.88</sub> | <sub>72.87</sub> | <sub>85.03</sub> |
| Depth | 100.00 | 99.70 | 91.83 | 93.32 | 99.11 | 98.67 | 86.97 | 86.44 | **94.50** |
| <sub>paper</sub> | <sub>99.70</sub> | <sub>99.40</sub> | <sub>95.54</sub> | <sub>92.08</sub> | <sub>99.22</sub> | <sub>99.22</sub> | <sub>88.03</sub> | <sub>85.37</sub> | <sub>94.82</sub> |
| Semantics | 100.00 | 99.70 | 74.01 | 88.12 | 98.23 | 97.67 | 79.52 | 74.73 | **89.00** |
| <sub>paper</sub> | <sub>98.80</sub> | <sub>100.00</sub> | <sub>83.17</sub> | <sub>87.87</sub> | <sub>98.34</sub> | <sub>98.23</sub> | <sub>79.79</sub> | <sub>75.80</sub> | <sub>90.25</sub> |
| Late fusion (addition) | 100.00 | 100.00 | 95.05 | 97.52 | 99.89 | 99.56 | 94.41 | 89.89 | **97.04** |
| <sub>paper</sub> | <sub>100.00</sub> | <sub>100.00</sub> | <sub>95.30</sub> | <sub>96.53</sub> | <sub>99.89</sub> | <sub>99.67</sub> | <sub>93.88</sub> | <sub>90.43</sub> | <sub>96.96</sub> |
| **CrossPlace** (concatenation) | 100.00 | 100.00 | 95.54 | 97.77 | 99.89 | 100.00 | 96.01 | 92.02 | **97.65** |
| <sub>paper</sub> | <sub>100.00</sub> | <sub>100.00</sub> | <sub>96.29</sub> | <sub>98.02</sub> | <sub>99.78</sub> | <sub>99.89</sub> | <sub>94.41</sub> | <sub>91.22</sub> | <sub>97.45</sub> |

**CrossPlace R@1 (%) for different distance thresholds (paper Table 11).**

| d | 00 2D-3D | 00 3D-2D | 03 2D-3D | 03 3D-2D | 18 2D-3D | 18 3D-2D | 07 2D-3D | 07 3D-2D | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 m | 64.63 | 56.91 | 43.48 | 34.78 | 34.37 | 33.78 | 14.29 | 57.14 | **42.42** |
| <sub>paper</sub> | <sub>66.24</sub> | <sub>58.52</sub> | <sub>50.00</sub> | <sub>36.96</sub> | <sub>35.40</sub> | <sub>33.78</sub> | <sub>57.14</sub> | <sub>42.86</sub> | <sub>47.61</sub> |
| 2 m | 88.55 | 86.14 | 69.80 | 70.30 | 71.62 | 69.84 | 65.89 | 59.69 | **72.73** |
| <sub>paper</sub> | <sub>91.27</sub> | <sub>87.35</sub> | <sub>70.54</sub> | <sub>72.77</sub> | <sub>72.73</sub> | <sub>68.96</sub> | <sub>60.85</sub> | <sub>60.85</sub> | <sub>73.17</sub> |
| 5 m | 100.00 | 97.89 | 85.40 | 85.64 | 97.01 | 96.67 | 82.18 | 76.60 | **90.17** |
| <sub>paper</sub> | <sub>99.70</sub> | <sub>99.10</sub> | <sub>85.64</sub> | <sub>87.62</sub> | <sub>98.34</sub> | <sub>96.56</sub> | <sub>80.05</sub> | <sub>73.94</sub> | <sub>90.12</sub> |
| 10 m | 100.00 | 100.00 | 95.54 | 97.77 | 99.89 | 100.00 | 96.01 | 92.02 | **97.65** |
| <sub>paper</sub> | <sub>100.00</sub> | <sub>100.00</sub> | <sub>96.29</sub> | <sub>98.02</sub> | <sub>99.78</sub> | <sub>99.89</sub> | <sub>94.41</sub> | <sub>91.22</sub> | <sub>97.45</sub> |
| 20 m | 100.00 | 100.00 | 99.01 | 99.26 | 100.00 | 100.00 | 99.47 | 97.07 | **99.35** |
| <sub>paper</sub> | <sub>100.00</sub> | <sub>100.00</sub> | <sub>99.50</sub> | <sub>99.50</sub> | <sub>100.00</sub> | <sub>100.00</sub> | <sub>98.67</sub> | <sub>96.54</sub> | <sub>99.28</sub> |

**CrossPlace at d = 20 m, R@1 / R@5 (%) (paper Table 12).**

| | 00 | 03 | 18 | 07 | mean R@1 |
|---|---:|---:|---:|---:|---:|
| 2D-3D | 100.00 / 100.00 | 99.01 / 100.00 | 100.00 / 100.00 | 99.47 / 100.00 | **99.62** |
| <sub>paper</sub> | <sub>100.00 / 100.00</sub> | <sub>99.50 / 99.75</sub> | <sub>100.00 / 100.00</sub> | <sub>98.67 / 100.00</sub> | <sub>99.54</sub> |
| 3D-2D | 100.00 / 100.00 | 99.26 / 100.00 | 100.00 / 100.00 | 97.07 / 99.47 | **99.08** |
| <sub>paper</sub> | <sub>100.00 / 100.00</sub> | <sub>99.50 / 100.00</sub> | <sub>100.00 / 100.00</sub> | <sub>96.54 / 100.00</sub> | <sub>99.01</sub> |

Mean metric error of the top-1 candidate (d = 10 m queries): urban 1.49 m, highway 3.58 m.


Notes:

* The released model matches the paper (97.65 vs 97.45 % at 10 m); the individual branches land
  within about one point of it. Training is not bit-reproducible across runs, so expect some
  spread when retraining: a second run of the whole recipe (`--seed 43`) gives 93.85 / 88.81 /
  83.75 % for the depth / semantic / intensity branches and **96.46 %** for CrossPlace (mostly
  lower on the highway 3D-2D queries). The released checkpoints are those of the default seed,
  chosen before evaluation; no checkpoint selection is done on the Test sets (using the
  best-on-validation checkpoints instead gives 97.48 %).
* At d = 1 m very few queries have a database element closer than 1 m (46 in sequence 03,
  7 in sequence 07), so those columns are very noisy.

---

## 1. Installation

Training and evaluation need only PyTorch (no MinkowskiEngine):

```bash
conda env create -f environment.yml      # creates the `crossplace` env (Python 3.10, torch 2.0.0+cu118)
conda activate crossplace
```

or, equivalently, `conda create -n crossplace python=3.10 -y && conda activate crossplace && pip install -r requirements.txt`.

The first training run downloads the CosPlace SF-XL initialisation (`ResNet152_1024_cosplace.pth`)
from the CosPlace GitHub release; evaluation works offline.

## 2. Data

Download the **CrossPlace KITTI-360** package from Hugging Face,
[ARVC-UMH/CrossPlace-KITTI-360](https://huggingface.co/datasets/ARVC-UMH/CrossPlace-KITTI-360)
(pre-computed modality images for the 11 sequences used in the paper, poses and the SaliencyI2PLoc
splits), and extract every archive in the same folder:

| Archive | Content | Size |
|---|---|---|
| `CrossPlace_KITTI-360_common.tar` | `data_poses/*/poses.txt`, `SaliencyI2PLoc-DataSplitting/` | 18 MB |
| `CrossPlace_KITTI-360_depth.tar` | depth branch (2D + 3D) | 1.8 GB |
| `CrossPlace_KITTI-360_semantic.tar` | semantic branch (2D + 3D) | 3.4 GB |
| `CrossPlace_KITTI-360_intensity.tar` | intensity branch (2D + 3D) | 6.0 GB |

```bash
pip install -U "huggingface_hub[cli]"
hf download ARVC-UMH/CrossPlace-KITTI-360 --repo-type dataset --local-dir /data/CrossPlace_KITTI-360
cd /data/CrossPlace_KITTI-360
sha256sum -c SHA256SUMS
for f in common depth semantic intensity; do tar xf CrossPlace_KITTI-360_$f.tar; done
```

To train or evaluate a single branch, only `common` and that branch's archive are needed, e.g.
`hf download ARVC-UMH/CrossPlace-KITTI-360 CrossPlace_KITTI-360_common.tar CrossPlace_KITTI-360_depth.tar --repo-type dataset --local-dir ...`.
The `.tar` files can be deleted after extraction.

Then set `dataset_folder` in `config/general_parameters.yaml` (or pass `--dataset-folder` to any script).

```
CrossPlace_KITTI-360/
├── data_2d_raw/2013_05_28_drive_XXXX_sync/
│   ├── equirectangular_dav2_powered/data_rgb/0000000001.jpeg ...                 # depth, 2D
│   ├── equirectangular_segformer_semantic_cropped/data_rgb/...                   # semantic, 2D
│   └── equirectangular_image_cropped_inpainted/data_rgb/...                      # intensity, 2D
├── data_3d_raw/2013_05_28_drive_XXXX_sync/
│   ├── velodyne_spherical_vertical_inpainted/data/0000000001.jpeg ...            # depth, 3D
│   ├── velodyne_spherical_semantics_MinkUNet_vertically_car_inpainted/data/...   # semantic, 3D
│   └── velodyne_remission_vertical_inpainted/data/...                            # intensity, 3D
├── data_poses/2013_05_28_drive_XXXX_sync/poses.txt
└── SaliencyI2PLoc-DataSplitting/2013_05_28_drive_XXXX_sync/{query,database,query_val,database_val}.csv
```

Sequences 0000, 0002-0010 and 0018 are included (82,516 frames: every frame with a pose, a panorama
and a LiDAR scan). The package is derived from [KITTI-360](https://www.cvlibs.net/datasets/kitti-360/)
and is distributed under the same CC BY-NC-SA 3.0 license.

### Data split (SaliencyI2PLoc)

CrossPlace uses the split of [SaliencyI2PLoc](https://github.com/whu-lyh/SaliencyI2PLoc)
(Li et al., *Information Fusion* 118, 2025, [doi](https://doi.org/10.1016/j.inffus.2025.103015)),
which in turn follows AE-Spherical. Its per-sequence CSV files are distributed by SaliencyI2PLoc with
their dataset (Google Drive, `data_2d_pano_512_1024/<sequence>/*.csv`); they are included unchanged
in `CrossPlace_KITTI-360_common.tar` under `SaliencyI2PLoc-DataSplitting/`, so nothing else has to be
downloaded. Each CSV lists frames as `key` (the KITTI-360 frame index padded with `a`, e.g.
`2000aaaaaa` = frame 2000); positions are taken from `data_poses/<sequence>/poses.txt` (x, y of the
pose translation), as in the paper, and the `east`/`north` columns of the CSVs are not used.

| Set | Sequences | CSV files | Size |
|---|---|---|---|
| Training | 00, 02, 04-10 (urban parts) | `query.csv` + `database.csv` | 74,232 frames → 148,464 camera + LiDAR elements |
| Validation | 03 | `query_val.csv` + `database_val.csv` | 1,010 frames → 2,020 elements |
| **Test**, urban | 00 | queries `query_val.csv`, database `database_val.csv` | 332 queries / 1,169 database |
| **Test**, highway | 03 | idem | 404 / 606 |
| **Further Test**, urban | 18 | idem | 902 / 2,545 |
| **Further Test**, highway | 07 | idem | 376 / 466 |

Queries are sampled every 3 m. For 2D-3D the queries are camera images and the database LiDAR images
of the same frames; 3D-2D is the reverse.

No pickle files are distributed: `datasets/kitti360.py` builds everything from the CSVs and the poses.

* **Training / validation tuples** (positives < 10 m, non-negatives < 50 m) are built the first time
  `train.py` runs for a branch (a few seconds) and cached as
  `splits/{train,val}_<image folder>__<lidar folder>.pickle` (~730 MB for training). Delete them to
  rebuild, e.g. after changing the distances in the config.
* **Evaluation sets** are built on the fly by `eval/evaluate.py` (they are small), and the ground
  truth is computed for whatever `--distances` are requested.

Both have been checked against the pickles used in the paper: same elements in the same order, same
positions, same positives/non-negatives, and same query/database sets and 10 m ground truth for the
8 evaluation combinations.

## 3. Pretrained models

The released weights are on Hugging Face,
[ARVC-UMH/CrossPlace](https://huggingface.co/ARVC-UMH/CrossPlace). Download
`crossplace_depth.pth`, `crossplace_semantic.pth` and `crossplace_intensity.pth` into `weights/`,
the paths expected by `config/general_parameters.yaml`:

```bash
hf download ARVC-UMH/CrossPlace --include "*.pth" --local-dir weights
```

## 4. Evaluation

```bash
# CrossPlace (late fusion by concatenation), d = 10 m
python eval/evaluate.py

# Table 10: every branch alone + additive / concatenation fusion
python eval/evaluate.py --ablation

# Table 11: several distance thresholds (embeddings are computed once)
python eval/evaluate.py --distances 1 2 5 10 20

# Table 12: R@1 / R@5 at 20 m
python eval/evaluate.py --distances 20 --metrics R@1 R@5

# a single branch / a specific checkpoint
python eval/evaluate.py --branches depth --weights depth=weights/depth/<run>_final.pth
```

Results are printed as Markdown tables (R@1, R@5, R@1 % and mean top-1 metric error for the 8
query/database combinations) and saved to `results/`. Evaluation of the full model takes a few
minutes on one GPU.

## 5. Training

Each branch is trained independently (paper Sec. 4.4 / Table 5: Truncated Smooth-AP, k = 4,
τ = 0.01, batch of 2048 elements = 1024 camera/LiDAR pairs with multi-staged back-propagation,
Adam, lr 1e-3 divided by 10 at epochs 2 and 3, 4 epochs, positives < 10 m, negatives > 50 m).
Every batch mixes camera and LiDAR images, so the same weights learn to embed both sensors.

```bash
python train.py --branch depth     --gpu cuda:0
python train.py --branch semantic  --gpu cuda:1
python train.py --branch intensity --gpu cuda:0
```

Each run takes about 1.5–2 h on an RTX 3090 (dataset on an NVMe disk), writes `weights/<branch>/crossplace_<branch>_<date>_{best,final}.pth`
(+ a training history and a test-set report of the final checkpoint) and caches the training
tuples under `splits/`. The released models are the `final` checkpoints (the validation set,
sequence 03, overlaps the Test set, so no checkpoint selection is done on it). Copy them to
`weights/crossplace_<branch>.pth` or pass them to `eval/evaluate.py --weights`.
Use `--seed` to change the random seed, `--debug` for a 2-batch smoke test and `--wandb` to log to Weights & Biases.

## 6. Regenerating the data from raw KITTI-360 (optional)

Only needed to rebuild the package or to process new sequences. It requires a second environment
(**Env A**) with Depth Anything V2, LaMa, SegFormer and, for the LiDAR semantics only,
MinkowskiEngine — see `generate_datasets/KITTI-360/requirements-generation.txt`.

1. Download raw KITTI-360: `data_2d_raw` (fisheye `image_02`, `image_03`), `data_3d_raw`
   (`velodyne_points`), `data_poses`, `calibration`; and the SaliencyI2PLoc split CSVs (take
   `SaliencyI2PLoc-DataSplitting/` from `CrossPlace_KITTI-360_common.tar`, see
   [Data split](#data-split-saliencyi2ploc)).
2. Clone [LaMa](https://github.com/advimman/lama) (+ `big-lama` weights) and
   [Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2) (+ `depth_anything_v2_vitl.pth`);
   get the MinkUNet34C model definition and SemanticKITTI weights.
3. Fill in `generate_datasets/KITTI-360/generation.yaml` and run

```bash
bash generate_datasets/KITTI-360/generate_all.sh            # all sequences
bash generate_datasets/KITTI-360/generate_all.sh 0000 0003  # or a subset
```

| Step | Script | Output folder |
|---|---|---|
| 1 | `generate2D_360depth.py` — fisheye stitching | `equirectangular_image` |
| 2 | `generate2D_360_dav2.py` — DAv2-L, LaMa, power 5 | `equirectangular_dav2_powered` |
| 3 | `generate2D_360_inpaint_car.py` — crop + LaMa | `equirectangular_image_cropped_inpainted` |
| 4 | `generate2D_360_semantics_segformer.py` — SegFormer-B5 | `equirectangular_segformer_semantic_cropped` |
| 5 | `generate3D_360depth_vertical_inpainted.py` — range image | `velodyne_spherical_vertical_inpainted` |
| 6 | `generate3D_360depth_intensity_inpainted.py` — remission | `velodyne_remission_vertical_inpainted` |
| 7 | `generate3D_360depth_semantics_MinkUNet.py` — MinkUNet34C | `velodyne_spherical_semantics_MinkUNet_vertically_car_inpainted` |

The fixed ego-vehicle masks are versioned next to the scripts (`car_mask.pkl`/`.png` for the
64 × 1024 camera crops, `equi_car_mask.png` for the full panorama, `lidar_car_mask.png` for the
LiDAR images).

*Validation (sequence 0000):* steps 5–7 reproduce the released LiDAR images bit-exactly; steps 1–4
reproduce the released camera images with Pearson correlation 0.995 (depth), 0.999 (intensity)
and 0.975 (semantic colour maps) — the residual comes from the order of the pre-processing
operations and from JPEG re-encoding.

Two external-tool notes: steps 2–3 call `DepthAnythingV2.infer_image` from the upstream
repository, which uses the current CUDA device (`cuda_device` in `generation.yaml`); and the
camera semantic maps and LiDAR semantic maps are stored with the same on-disk colour convention,
so do not "fix" the R/B channel order of only one of them.

## Repository structure

```
config/general_parameters.yaml   dataset path, splits, branches, model and training hyper-parameters
train.py                         trains one branch
eval/evaluate.py                 single-branch / late-fusion evaluation (PointNetVLAD protocol)
model/crossplace.py              CosPlace branch + late-fusion model
datasets/kitti360.py             SaliencyI2PLoc splits (relative paths, positions from poses.txt)
datasets/                        training dataset, batch sampler (pairs of positives), collate
losses/truncated_smoothap.py     Truncated Smooth-AP loss
training/trainer.py              multi-staged back-propagation step
generate_datasets/KITTI-360/     optional data generation pipeline (Env A)
tools/build_release_from_legacy.py   maintainers: builds the released package from the original data folders
```

## Citation

```bibtex
@article{cabrera2026crossplace,
  title   = {CrossPlace: Cross-modal place recognition between fisheye cameras and LiDAR via a unified descriptor space},
  author  = {Cabrera, Juan Jos{\'e} and Alfaro, Marcos and Flores, Mar{\'i}a and Mart{\'i}nez, {\'A}lvaro and Gil, Arturo and Pay{\'a}, Luis},
  journal = {Expert Systems with Applications},
  volume  = {328},
  pages   = {132838},
  year    = {2026},
  doi     = {10.1016/j.eswa.2026.132838}
}
```

## Acknowledgements

Training code adapted from [MinkLoc3Dv2](https://github.com/jac99/MinkLoc3Dv2); branches built on
[CosPlace](https://github.com/gmberton/CosPlace); evaluation protocol from
[PointNetVLAD](https://github.com/mikacuy/pointnetvlad); data split from
[SaliencyI2PLoc](https://github.com/whu-lyh/SaliencyI2PLoc). Pre-processing relies on
[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2),
[SegFormer](https://huggingface.co/nvidia/segformer-b5-finetuned-cityscapes-1024-1024),
[LaMa](https://github.com/advimman/lama) and [MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine).
