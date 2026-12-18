# GMN sky mask: a U-Net that draws the mask from a flat

A neural network that looks at the **flat** picture of a meteor camera (`flat.bmp`) and draws the **mask** (`mask.bmp`): the trees, buildings and other fixed things that must be ignored. Black (0) = object, white (255) = sky, the same convention as RMS. It was built for the Global Meteor Network (GMN) and runs in SkyFit (the **ML Mask** button) with TensorFlow Lite, without PyTorch.

**Licence:** the code and the two models are under GPL-3.0 (see `LICENSE`). The training and test pictures are flats and masks of Global Meteor Network (GMN) cameras; the GMN agreed to their release (Denis Vida). Always check the result by eye: the model gives a first draft of a mask, not a finished one.

**The full description, method and all results are in the model card:** [`u_net/1764_images/ml_unet_1764/README.md`](u_net/1764_images/ml_unet_1764/README.md).

## Run it yourself, step by step

You need **Python 3.9 or newer** and **Git**. Check with `python --version` and `git --version` in a terminal (on Windows, open "Command Prompt"; if `python` is not found, try `py`). You need an internet connection for steps 1, 2 and 4.

**Step 1. Get the code.**

```bash
git clone https://github.com/GMN-Contrails/GMN-Auto-Mask.git
cd GMN-Auto-Mask
```

**Step 2. Install the packages** (about 1 minute). Everything below needs only these; no PyTorch and no GPU.

```bash
python -m pip install numpy opencv-python matplotlib ai-edge-litert notebook
```

(On an older Python where `ai-edge-litert` cannot be installed, use `tflite-runtime` in its place.)

**Step 3. Make a mask from an example flat** (a few seconds).

```bash
python examples/predict.py examples/de000y_flat.bmp --truth examples/de000y_true_mask.bmp
```

It prints how much of the picture is object and the IoU with the hand-made mask (1.00 = identical; this one gives 0.75). Look at the two new files in the folder `examples/output/`: `de000y_flat_overlay.png` (the flat with the object in red) and `de000y_flat_mask.bmp` (black = object, white = sky). **Other cameras.** Change the flat (and its `--truth` mask, which must be from the same camera). The three examples:

| Camera | What the flat shows | Command | IoU |
|---|---|---|---|
| `de000y` | tree wall at both sides and a tree at the bottom | `python examples/predict.py examples/de000y_flat.bmp --truth examples/de000y_true_mask.bmp` | 0.75 |
| `au004n` | trees in the two bottom corners, an easy case | `python examples/predict.py examples/au004n_flat.bmp --truth examples/au004n_true_mask.bmp` | 0.91 |
| `usc0s1` | a long row of bare trees and a lamp at the bottom | `python examples/predict.py examples/usc0s1_flat.bmp --truth examples/usc0s1_true_mask.bmp` | 0.86 |

`--truth` is optional: it only adds the IoU line. Without it, the mask and the overlay picture are still written, so use `python examples/predict.py /path/to/flat.bmp` for any flat of your own. You can give several flats in one command, and `--out some_folder` chooses where the results are saved. All results are written to `examples/output/`, named after the flat.

**Step 4. Open the notebook: measurements and masks.** Start it **from the repository folder** (the folder you are in after step 1):

```bash
python -m notebook GMN_Auto_Mask_demo.ipynb
```

A browser page opens. Click **Run → Run All Cells**, or press Shift+Enter on each cell, from top to bottom. The notebook shows:
1. which model is called (file, size, checksum, input, output);
2. the **measurements** on all test images (table below);
3. the **masks side by side**: the flat, the hand-made mask, the model's mask, and both outlines on the flat;
4. a cell where you can put the path of **your own flat**.

The first run downloads the test images once (163 MB). The full measurement takes about 3 minutes. For a quick run (20 seconds), change `LIMIT = None` to `LIMIT = 10` in the measurements cell. If the download fails, open the page [Releases](https://github.com/GMN-Contrails/GMN-Auto-Mask/releases), download `test_sets.zip`, and unzip it **inside the repository folder**, so that the folder `test_sets/` is next to `README.md`. Then run the notebook again.

**Step 5. Your own flat.** The `flat.bmp` of a night is in the night's folder that RMS makes.

```bash
python examples/predict.py /path/to/flat.bmp
```

## The test images

They are flats of GMN cameras with a **hand-checked mask** (`flat.bmp` and `mask.bmp` in each folder; black = object). The model was **not trained** on any of them. They are in the release `data-v1` as `test_sets.zip` (163 MB), and the notebook downloads them for you.

| Set (folder in `test_sets/`) | Pictures | What it tests |
|---|---|---|
| `pilot_heldout`, `pilot_heldout2` | 117 nights (104 with an object) | other nights of cameras that are in the training set |
| `big4_nov3` | 37 pictures from 15 cameras (34 with an object) | cameras the model has **never seen** (masks corrected by hand) |
| `recent_144_reviewed` | 144 pictures (110 with an object) | an older mixed set |
| `new_cameras_dec17` | 79 pictures from 79 cameras (46 with an object) | new cameras, one picture each |

The measurements count only pictures that have an object in the mask. The **training images** (1764 flats with masks) are in the same release as `training_set_1764.zip` (708 MB); they are only needed to train again.

## The two models

**The model used by `examples/predict.py`, the notebook and SkyFit is `models/unet_v2_small_4.4MB.tflite` (4.4 MB).** The second file is the older, larger model, kept only for comparison.

| File | Size | What it is | Pooled IoU (known / unseen / older 144 / 79 new cameras) |
|---|---|---|---|
| [`models/unet_v2_small_4.4MB.tflite`](models/unet_v2_small_4.4MB.tflite) | **4.4 MB** | Small U-Net (base 24), distilled from the big one. Input: standardized brightness and a black top-hat. | 0.799 / 0.706 / 0.805 / 0.701 |
| [`models/unet_v1_resnet34_24.7MB.tflite`](models/unet_v1_resnet34_24.7MB.tflite) | 24.7 MB | U-Net with a ResNet34 encoder, seed 0. Input: plain brightness and standardized brightness. | 0.807 / 0.699 / 0.818 / 0.744 |

Both are 8-bit-weight TFLite files; the numbers are for the TFLite files at cutoff 0.10. `models/SHA256SUMS.txt` has the checksums. **The two models need different input channels** (see `rms/AutoMask.py` for the small one); do not swap the files without changing the input code.

## What is in each folder

**Top level**

| File | What it is |
|---|---|
| `README.md` | this page |
| `LICENSE` | GPL-3.0 |
| `GMN_Auto_Mask_demo.ipynb` | the demo notebook: which model is called, the measurements on all test sets, the masks side by side, your own flat |
| `notebooks/` | `compare_1764_heldout.ipynb` and `compare_small_models.ipynb`: older notebooks that compare the models picture by picture (the pictures are saved inside, so the files are big; they are not needed to run the demo) |
| `.gitignore` | tells git not to store the data, the PyTorch weights and the outputs |

**`models/`: the trained models (what runs)**
- `unet_v2_small_4.4MB.tflite`: the model we use. Small U-Net, 4.4 MB. Inputs: standardized brightness and black top-hat.
- `unet_v1_resnet34_24.7MB.tflite`: the older, larger model (ResNet34 encoder). Different input channels. Kept for comparison.
- `SHA256SUMS.txt`: checksums of the two files.

**`examples/`: try the model without any data**
- `predict.py`: flat in, mask and overlay picture out.
- three example flats (`au004n`, `de000y`, `usc0s1`), each with its hand-made mask (`*_true_mask.bmp`).

**`rms/`: how the model connects to RMS and SkyFit**
- `AutoMask.py`: builds the two input channels, runs the TFLite model, returns the mask (0 = object, 255 = sky), and downloads the model once if it is missing. `predict.py` and the notebook use it too.
- `AutoMask.md`: the guide for this code.
- `skyfit_ml_mask.patch`: the changes to RMS that add the **ML Mask** button to SkyFit.

**`u_net/1764_images/`: training, scoring and converting (needs PyTorch; the training data is not in git)**

| Files | What they do |
|---|---|
| `train_unet_1764.py`, `train_unet_1764_s1.py` | train the big model (ResNet34 encoder), seed 0 and seed 1 |
| `train_unet_1764_plain8.py`, `plain16`, `plain24`, `plain32` | train small U-Nets of different widths from scratch |
| `train_unet_1764_plain16_distill.py`, `plain24_distill.py` | train a small U-Net to copy the big model (distillation) |
| `train_unet_1764_plain24_distill_ch.py` | the final small model: distillation with a choice of input channels (`--inputs 2X` is the model we use) |
| `score_plain_models.py`, `score_channels.py` | score the PyTorch models on all test pictures (pooled IoU, precision, recall) |
| `export_tflite.py`, `export_tflite_2x.py` | convert a trained PyTorch model to a TFLite file (big model, small model) |
| `quantize_tflite.py` | make smaller TFLite versions (8-bit and 4-bit weights) |
| `check_tflite.py`, `check_tflite_2x.py` | check that a TFLite file gives the same masks as its PyTorch model, and score it |
| `ablate_blocks.py`, `check_new_channel.py` | experiments: which blocks of the big model matter least, and whether a new input channel separates object and sky |
| `ml_unet_1764.ipynb`, `compare_new_masks.ipynb` | the notebook the big model was made from, and a notebook that compares hand-made masks with the models' masks on the new cameras |
| `train_unet_1764.log` | the training log of the big model |
| `ml_unet_1764/README.md` | **the model card**: method, all results, limits |

**`labelling/`: how the training and test masks were made (tools for people who label)**

| Files | What they do |
|---|---|
| `mask_editor.py`, `mask_editor.html` | a mask editor that runs in the browser: look at a flat and its mask, fix it, mark it as checked |
| `check_masks.py`, `maskcore.py` | check a whole folder tree of flats and masks automatically (empty masks, wrong sizes, and so on) and write a report; `maskcore.py` has the helper functions |
| `make_manifest.py` | tags the reviewed masks by picture type and writes a manifest |
| `make_label_priority.py` | picks a country-balanced set of cameras to label next |
| `make_pilot_review.py`, `make_pilot_trainset.py` | extra nights of cameras that are in the training set: build the review folder, then split into extra training nights and a held-out test night per camera |
| `make_week_review.py`, `make_new_review.py` | build the review folders for the test cameras (a week of flats, and the new cameras) for the mask editor |
| `pilot_pick.py`, `scan_new_flats.py`, `count_new_flats.py`, `fetch_new_flats.py`, `fill_missing.sh` | find flats of cameras on the data server and copy chosen ones out (the first four only read from the server) |
| `unet_train.py`, `compare_two_unets.py` | the first training script, and a comparison of the plain U-Net with a deeper U-Net |
| `make_release_zips.sh` | builds the zip files of the data release |

**Folders that appear when you unpack or train (not in git):** `u_net/1764_images/final_dataset/` (the training flats and masks), `test_sets/` (the test pictures), `u_net/1764_images/ml_unet_1764/results_*/` (trained PyTorch models), and `examples/output/` (what `predict.py` writes).

## What is NOT in git: data and PyTorch weights

They are too big for git, so they are attached to the GitHub **Release `data-v1`** as zip files:

| Release file | Content | Unpack it in |
|---|---|---|
| `training_set_1764.zip` | the 1764 training flats and masks (`final_dataset/<name>/{flat.bmp, mask.bmp}`) | the folder `u_net/1764_images/` (it creates `final_dataset/`) |
| `test_sets.zip` | the test sets: `pilot_heldout`, `pilot_heldout2`, `recent_144_reviewed`, `big4_nov3` (corrected masks, old ones kept as `mask_old.bmp`), `new_cameras_dec17` | the repository folder (it creates `test_sets/`) |
| `weights_pytorch.zip` | PyTorch weights: the big model seed 0 and the small model (2X, seed 1) | the repository folder (the paths inside the zip are already right) |
| `weights_experiments_big.zip` | PyTorch weights of the other experiments with the big model (ResNet34 encoder): training sets of 660, 1057, 1306, 1531, 1649 and 1764 images, seed 1, and others (1.3 GB) | the repository folder (it creates the folders `u_net/<N>_images/...`) |
| `weights_experiments_small.zip` | PyTorch weights of the other small U-Nets: widths 8, 16, 24 and 32, with and without distillation, and the input-channel experiments (303 MB) | the repository folder |
| `SHA256SUMS.txt`, `SHA256SUMS_experiments.txt` | checksums of the files above | |

You do not need the two `weights_experiments_*` files to run or retrain the final model. They are kept so that every result in the model card can be checked: each file is in a folder named after its experiment.

The flats and masks come from GMN cameras, and the GMN agreed to this release. The file `unet_v2.tflite` that RMS downloads is in a separate small release, **`model-v2`** (only the 4.4 MB model), so RMS does not need the big files.

## Quick use: SkyFit

Apply `rms/skyfit_ml_mask.patch` to an RMS checkout, copy `rms/AutoMask.py` to `RMS/Routines/` and `rms/AutoMask.md` to `Guides/`, and put `models/unet_v2_small_4.4MB.tflite` at `share/automask/unet_v2.tflite` (or set `RMS_AUTOMASK_MODEL` to its path). No PyTorch is needed; RMS already installs a TFLite runtime. The finished version of this change is also the branch `automask-ml-mask` of https://github.com/aman-cs-dev/RMS .

## Train, score and convert it yourself (needs PyTorch; training needs a GPU)

Everything below is run from the repository folder. You need the data of the release `data-v1` (see the table above).

**Step 1. Install and download the data.**

```bash
python -m pip install torch torchvision opencv-python numpy matplotlib
```

```bash
for f in training_set_1764.zip test_sets.zip weights_pytorch.zip; do curl -L -O https://github.com/GMN-Contrails/GMN-Auto-Mask/releases/download/data-v1/$f; done
```

**Step 2. Unpack it.**

```bash
unzip -q training_set_1764.zip -d u_net/1764_images && unzip -q test_sets.zip && unzip -q weights_pytorch.zip
```

This creates `u_net/1764_images/final_dataset/` (the 1764 training pictures), `test_sets/`, and the two PyTorch models in `u_net/1764_images/ml_unet_1764/`.

**Step 3. Try the training on a few pictures first** (short; it checks that the data and the teacher model are found):

```bash
cd u_net/1764_images && python -u train_unet_1764_plain24_distill_ch.py --inputs 2X --seed 1 --epochs 2 --limit 20
```

**Step 4. Train.** Both scripts save their results in `u_net/1764_images/ml_unet_1764/results_<name>/`.

| What | Command (in `u_net/1764_images`) | Notes |
|---|---|---|
| Big model (ResNet34 encoder), seed 0 | `python -u train_unet_1764.py 2>&1 \| tee train_unet_1764.log` | about 4 hours on a modern GPU. It is also the teacher of the small model, and it is already in `weights_pytorch.zip`, so you can skip this. Seed 1: `train_unet_1764_s1.py`. |
| **Small model, the chosen one** (base 24, distilled, input `2X`, seed 1) | `python -u train_unet_1764_plain24_distill_ch.py --inputs 2X --seed 1 2>&1 \| tee train_distill_2X_s1.log` | needs the big model's weights as teacher (`results_pretrained_s0/`, in `weights_pytorch.zip`). Other inputs: `--inputs 12`, `X`, `1X`; other seed: `--seed 0`. |
| Other small U-Nets | `python -u train_unet_1764_plain8.py` (also `plain16`, `plain24`, `plain32`, `plain16_distill`, `plain24_distill`) | the width experiments of the model card |

**Step 5. Score** (about 3 minutes on the CPU; it scores every model whose file it finds, on the four test sets):

```bash
python score_channels.py
```

**Step 6. Convert the small model to TFLite** (4.4 MB, 8-bit weights). This needs a separate environment with `litert-torch` and PyTorch (the script header says how), not the one used above:

```bash
python export_tflite_2x.py && python check_tflite_2x.py
```

The first writes `ml_unet_1764/tflite/unet_1764_plain24_distill_2X_s1_wi8.tflite` and the float version, and compares them with the PyTorch model. The second scores the TFLite file on the four test sets (cutoff 0.10).

**Step 7. Use your new model** on a flat, back at the repository folder:

```bash
cd ../.. && python examples/predict.py examples/de000y_flat.bmp --model u_net/1764_images/ml_unet_1764/tflite/unet_1764_plain24_distill_2X_s1_wi8.tflite
```

The training scripts look for the data in their own folder (`u_net/1764_images`). Older notebooks and the scripts in `labelling/` still have the author's folder names (`/home/asharma/...`); change the path lines at the top before running them elsewhere.
