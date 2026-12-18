# GMN sky mask: a U-Net that draws the mask from a flat

A neural network that looks at the **flat** picture of a meteor camera (`flat.bmp`) and draws the **mask** (`mask.bmp`): the trees, buildings and other fixed things that must be ignored. Black (0) = object, white (255) = sky, the same convention as RMS. It was built for the Global Meteor Network (GMN) and runs in SkyFit (the **ML Mask** button) with TensorFlow Lite, without PyTorch.

**Licence:** the code and the two models are under GPL-3.0 (see `LICENSE`). The training and test pictures are flats and masks of Global Meteor Network (GMN) cameras; the GMN agreed to their release (Denis Vida). Always check the result by eye: the model gives a first draft of a mask, not a finished one.

**The full description, method and all results are in the model card:** [`u_net/1764_images/ml_unet_1764/README.md`](u_net/1764_images/ml_unet_1764/README.md).

## Start here: the notebook

**[`GMN_Auto_Mask_demo.ipynb`](GMN_Auto_Mask_demo.ipynb)** shows which model is called (file, size, checksum, input, output), then the **measurements** on all test sets (it downloads the test pictures from the release `data-v1` once), then the **masks side by side** with the hand-made masks, and lets you run your own flat. Open it in Jupyter or VS Code and run the cells from top to bottom.

## Try it in one minute (nothing else needed)

You need Python and a flat picture. Three example flats (with their hand-made masks) are in `examples/`. The `flat.bmp` of your own camera is in the night's folder that RMS makes.

```bash
git clone https://github.com/GMN-Contrails/GMN-Auto-Mask.git
cd GMN-Auto-Mask
pip install numpy opencv-python ai-edge-litert      # on an older Python: tflite-runtime instead of ai-edge-litert
python examples/predict.py examples/de000y_flat.bmp --truth examples/de000y_true_mask.bmp
```

It prints the share of the picture that is object (and the IoU with the hand-made mask), and writes `examples/output/de000y_flat_mask.bmp` (black = object, white = sky) and `de000y_flat_overlay.png` (the flat with the object in red). With your own flat: `python examples/predict.py /path/to/flat.bmp`. It takes about half a second per picture on a normal computer. No PyTorch and no GPU are needed.

## The two models

| File | Size | What it is | Pooled IoU (known / unseen / older 144 / 79 new cameras) |
|---|---|---|---|
| [`models/unet_v2_small_4.4MB.tflite`](models/unet_v2_small_4.4MB.tflite) | **4.4 MB** | Small U-Net (base 24), distilled from the big one. Input: standardized brightness and a black top-hat. | 0.799 / 0.706 / 0.805 / 0.701 |
| [`models/unet_v1_resnet34_24.7MB.tflite`](models/unet_v1_resnet34_24.7MB.tflite) | 24.7 MB | U-Net with a ResNet34 encoder, seed 0. Input: plain brightness and standardized brightness. | 0.807 / 0.699 / 0.818 / 0.744 |

Both are 8-bit-weight TFLite files; the numbers are for the TFLite files at cutoff 0.10. `models/SHA256SUMS.txt` has the checksums. **The two models need different input channels** (see `rms/AutoMask.py` for the small one); do not swap the files without changing the input code.

## What is in this repository

| Folder | Content |
|---|---|
| `examples/` | `predict.py` (flat in, mask out) and three example flats with hand-made masks |
| `models/` | the two TFLite files |
| `u_net/1764_images/` | training scripts (big model, small models, distillation, input variants), scoring scripts, TFLite conversion and check scripts, notebooks, training log |
| `u_net/1764_images/ml_unet_1764/README.md` | the model card |
| `labelling/` | the tools used to check and fix the masks by hand (`check_masks.py`, `mask_editor.py`), to pick extra nights, and to find and fetch flats from a data server (read-only) |
| `rms/` | `AutoMask.py` (the TFLite code for RMS), `AutoMask.md` (its guide) and `skyfit_ml_mask.patch` (the ML Mask button in SkyFit) |
| `compare_*.ipynb` | notebooks that compare the models |

## What is NOT in git: data and PyTorch weights

They are too big for git, so they are attached to the GitHub **Release `data-v1`** as zip files:

| Release file | Content | Unpack it in |
|---|---|---|
| `training_set_1764.zip` | the 1764 training flats and masks (`final_dataset/<name>/{flat.bmp, mask.bmp}`) | the folder `u_net/1764_images/` (it creates `final_dataset/`) |
| `test_sets.zip` | the test sets: `pilot_heldout`, `pilot_heldout2`, `recent_144_reviewed`, `big4_nov3` (corrected masks, old ones kept as `mask_old.bmp`), `new_cameras_dec17` | the repository folder (it creates `test_sets/`) |
| `weights_pytorch.zip` | PyTorch weights: the big model seed 0 and the small model (2X, seed 1) | the repository folder (the paths inside the zip are already right) |
| `SHA256SUMS.txt` | checksums of the files above | |

The flats and masks come from GMN cameras, and the GMN agreed to this release. The file `unet_v2.tflite` that RMS downloads is in a separate small release, **`model-v2`** (only the 4.4 MB model), so RMS does not need the big files.

## Quick use

- **In SkyFit:** apply `rms/skyfit_ml_mask.patch` to an RMS checkout, copy `rms/AutoMask.py` to `RMS/Routines/` and `rms/AutoMask.md` to `Guides/`, and put `models/unet_v2_small_4.4MB.tflite` at `share/automask/unet_v2.tflite` (or set `RMS_AUTOMASK_MODEL` to its path). No PyTorch is needed; RMS already installs a TFLite runtime.
- **Score a model:** unpack the test sets, then `python u_net/1764_images/score_channels.py` (PyTorch) or `check_tflite_2x.py` (TFLite; run in the conversion environment).
- **Train again:** unpack the training set, then see section 8 of the model card (`train_unet_1764.py` for the big model; `train_unet_1764_plain24_distill_ch.py --inputs 2X --seed 1` for the small one, which also needs the big model's weights as its teacher).

Several scripts have the author's folder names written into them (`/home/asharma/...`); change the path lines at the top before running them elsewhere.
