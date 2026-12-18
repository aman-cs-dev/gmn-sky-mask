# Sky mask from a flat: U-Net 1764

**Status: draft.** Numbers below come from the saved notebook outputs and CSV files of this project, measured with the PyTorch model; the TFLite file that RMS uses gives the same results (section 6.9). Anything marked `TODO` has not been measured yet or still needs a decision. Licence and data-release terms are not decided (see section 10).

**Update 2026-12-17:** (1) The masks of the unseen-camera test set were found to be partly wrong and were corrected by hand; the unseen numbers in sections 6.2, 6.5, 6.6, 6.7 and 6.9 below were measured with the **old, uncorrected masks** and are kept only for history. (2) A **new test set of 79 cameras** was added. (3) A **small model (4.4 MB, base 24, distilled)** was built because RMS wants a file of at most 10 MB. Its results, with the corrected masks and the new test set, are in **section 6.10**. The RMS prototype still uses the 24.7 MB file.

A neural network that looks at the **flat** picture of a meteor camera (`flat.bmp`) and draws the **mask** (`mask.bmp`): the trees, buildings, poles and other fixed things that must be ignored when looking for meteors and stars.

- Input: one grayscale flat picture (normally 1280x720).
- Output: a mask picture of the same size. **Black (0) = object (masked, ignored). White (255) = sky (used).** This is the same convention as RMS.
- One mask per camera is enough: the camera does not move, so the same mask is used for all later nights.

> **Always look at the result.** On cameras the model has never seen, it often paints too little (section 7). Treat the output as a first draft to be checked and fixed by hand, not as a finished mask.

---

## Contents

1. [How it fits into the Global Meteor Network pipeline](#1-how-it-fits-into-the-pipeline)
2. [Data](#2-data)
3. [How the labels were made](#3-how-the-labels-were-made)
4. [The algorithm](#4-the-algorithm)
5. [How it was tested](#5-how-it-was-tested)
6. [Results](#6-results)
7. [Limitations](#7-limitations)
8. [Files and how to reproduce](#8-files-and-how-to-reproduce)
9. [Using the model in RMS (SkyFit)](#9-using-the-model-in-rms-skyfit)
10. [Licence, data release, open questions](#10-licence-data-release-open-questions)

---

## 1. How it fits into the pipeline

RMS cameras record video at 25 frames per second (1280x720). Every 256 frames are squeezed into one FF file, which holds four pictures: `maxpixel`, `maxframe`, `avepixel` and `stdpixel`. At the end of the night RMS builds one **flat** (`flat.bmp`) from the average pictures of the good, star-rich FF files. The **mask** (`mask.bmp`) is a separate file, one per camera. RMS uses it to ignore masked areas when it extracts stars and detects meteors.

So the model works on **one flat per camera, not on video frames.** It has not been tested on a single FF `avepixel` picture or on a video frame, only on whole-night flats.

## 2. Data

All pictures are flats and masks from Global Meteor Network (GMN) cameras.

### Training set (1764 pictures)

| | |
|---|---|
| Pictures | 1764 (`final_dataset/<name>/{flat.bmp, mask.bmp}`) |
| Cameras | 1531, one original picture each, plus 233 extra nights from 118 of those cameras |
| Country codes | 45 |
| Big four countries (UK, US, NZ, KR) | 984 pictures (56%) |
| Picture sizes | 1718 at 1280x720, 43 at 1920x1080, 3 other sizes (everything is resized to 512x288 for the network) |

Object share = how much of the picture the mask covers:

| Object share | Pictures |
|---|---|
| none (0%) | 434 |
| 0 to 1% | 204 |
| 1 to 5% | 456 |
| 5 to 15% | 432 |
| 15% and more | 238 |

Largest countries by picture count: UK 349, US 267, NZ 236, KR 132, AU 102, CA 73, HR 51, BE 46, BR 41, NL 37, and 35 other country codes.

### How the training set grew

| Version | Pictures | What was added |
|---|---|---|
| 1531 | 1531 | One picture per camera |
| 1649 | 1649 | +118 extra nights of 60 cameras (round 1) |
| 1764 | 1764 | +115 extra nights of 58 new cameras (round 2) |

Each round picked about 60 cameras with 3 nights each, at least 7 days apart, using quotas that copy the object-share mix and country mix of the dataset (country caps and object-share quotas, one camera per camera-number block). One night per camera was **held out** as a test picture and never trained on.

### Test sets

| Test set | Pictures | Cameras | Notes |
|---|---|---|---|
| **Older test set** | 144 | 144 | 144 reviewed pictures from October nights, never trained on. 137 are from cameras that are in training, 7 are not. Big four: 32%. Scored in section 6.8. |
| **Held-out nights, round 1** | 60 | 60 | A different night of a training camera. Big four: 58%. |
| **Held-out nights, round 2** | 57 | 57 | Same, round 2. Big four: 58%. |
| **Unseen cameras** | 38 | 15 | Big-four cameras that are in **no** training set. Masks came from the camera archive and were **not reviewed** (sections 6.5 and 7). On 2026-12-17 the masks of 12 of the 15 cameras were checked and fixed by hand (25 nights changed; one night was left out). Since then: **37 pictures, 34 with an object**, scored with the corrected masks in 6.10. 3 cameras are still unreviewed. |
| **New cameras (Dec 2026)** | 79 | 79 | One flat from each of 79 cameras found on the GMN server that were not used before (19 country codes; Romania 25, US 16, Australia 8, Poland 6). The camera's archive mask was the starting point where there was one (42 cases), otherwise the mask was drawn from scratch; **every picture was looked at and fixed by one person** (66 edited, 13 kept unchanged, 1 left out). 46 pictures have an object, 33 are clear sky. No mask started from a model's output. Scored in 6.10. |

The 117 held-out nights (60 + 57) are the main test. 104 of them have an object in the mask; 13 have none. Their object-share mix: none 12, 0 to 1% 22, 1 to 5% 35, 5 to 15% 28, 15% and more 20. 68 of 117 are from the big four.

**Guards against test pictures leaking into training:**
- a test picture's name must not appear in the training folder (checked with an assertion before every run);
- the extra nights of a camera were chosen only from nights after the original training flat, and the old test nights were skipped when picking;
- a held-out night had to differ from the camera's training flat (mean absolute grey difference of at least 5);
- the unseen-camera test checks that none of its cameras is in the training data.

## 3. How the labels were made

1. **Collect.** Flats and camera masks come from GMN archive uploads. The masks in the archive are **not guaranteed to be correct** (for example, some are empty or cover the whole picture).
2. **Automatic check** (`check_masks.py`): repairs format problems (not 0/255, wrong size, noise), flags suspicious masks and makes contact sheets so every mask can be looked at.
3. **Manual review** (`mask_editor.py`, a local browser editor): every training picture was marked *verified*, *edited* (painted over by hand) or *excluded*. Only reviewed pictures are exported to `final_dataset`.
4. **Extra nights** (rounds 1 and 2): the camera's mask is copied to its new nights, then every night is checked and fixed by hand the same way.

The labelling was done by one person, so label noise and mistakes are possible. `TODO`: measure how often a second pass would change a mask.

## 4. The algorithm

### Preprocessing (both for training and for use)
1. Read the flat as grayscale.
2. Shrink it to **512x288** with area interpolation (a 1280x720 picture keeps its shape; 4:3 pictures are stretched).
3. Build **two input channels**:
   - channel 1: plain brightness, `x/255 - 0.5`;
   - channel 2: brightness relative to this picture, `clip((x - mean) / max(std, 8), -4, 4) / 2`.

### Network
- **U-Net with a ResNet34 encoder** (`ResNetUNet` in `train_unet_1764.py`), 24.45 million numbers to learn.
- The encoder starts from ImageNet-pretrained weights (torchvision `IMAGENET1K_V1`). Its first layer is changed from 3 colour channels to 2 by averaging the colour filters.
- The decoder has 5 upsampling stages with skip connections; each block is two 3x3 convolutions with batch normalisation, ReLU and dropout 0.1.
- Output: one number per pixel, turned into a probability with a sigmoid.

### From probability to mask
1. Resize the probability picture back to the original size (bilinear).
2. A pixel is **object** when its probability is at least the **cutoff**.
3. Write 0 for object and 255 for sky.

**Cutoff.** The default in the notebook is 0.20. The best cutoff by overall IoU on the held-out nights is **0.10**, and it also catches more of the object. Missing object is the worse mistake (it leaves trees in the sky area), while painting some extra sky is cheap, so **0.10 is the recommended cutoff.** The RMS prototype uses 0.10.

### Training
| Setting | Value |
|---|---|
| Training pictures | all 1764 (no validation split; the model after the last epoch is used, nothing is picked by test score) |
| Epochs | 500 |
| Batch | 4 |
| Loss | binary cross-entropy + Dice |
| Optimiser | AdamW, weight decay 1e-4; learning rate 5e-4 for the encoder and 2e-3 for the decoder |
| Schedule | OneCycle, 15% warm-up |
| Augmentation | left-right flip (50%, never upside down), rotation up to 3 degrees, zoom 0.9 to 1.1, shift up to 5%, brightness curve (gamma 0.7 to 1.4), contrast 0.7 to 1.3, brightness shift up to 0.1, noise |
| Seed | 0 (one run) |
| Hardware / time | one NVIDIA RTX 6000 Ada, about 3.9 hours |
| Final training loss | 0.2155 (still very slowly falling; flat over the last 100 epochs) |

### In SkyFit
SkyFit turns the mask into editable polygons (outline simplified), so the result can be corrected with the polygon and brush tools before saving.

## 5. How it was tested

**Metrics** (per picture at the full original size; the mask says what is truly object):

- **IoU** = overlap of model and true object / union of both. 1.0 is perfect.
  - **pooled IoU:** all pixels of all pictures added up, so big objects count more;
  - **mean IoU per picture:** every picture counts the same;
  - **mean per camera:** every camera counts the same (used for the unseen set, where nights of one camera look almost identical).
- **precision** = share of the model's paint that is really object; **recall** = share of the real object that the model caught.
- **caught %, right %, extra %:** per picture, caught = recall, right = precision, extra = sky painted by mistake as % of the whole picture.
- **good picture:** caught at least 90% of the object **and** extra at most 2% of the picture.
- **2x2 pixel table:** object right, object missed (**under-masking**), sky painted by mistake (**over-masking**), sky right.

**Comparing two models:** the same pictures are scored by both; a paired mean difference is given with a 95% bootstrap interval. **Run-to-run noise is not included in these intervals.** Two runs of the U-Net 1764 differed by about 0.01 pooled IoU (section 6.7); every other model was trained only once.

## 6. Results

Numbers are for the **U-Net 1764** model at **cutoff 0.10** (YOLO at its best confidence, 0.05) unless stated. "Known cameras" = the 117 held-out nights (104 with an object in the mask).

### 6.1 Known cameras, U-Net 1649 vs 1764 (cutoff 0.10)

| | 1649 | 1764 |
|---|---|---|
| Pooled IoU | 0.785 | **0.807** |
| Mean IoU per picture | 0.715 | **0.734** |
| Median IoU per picture | 0.735 | **0.766** |
| Precision | 0.900 | 0.913 |
| Recall | 0.860 | **0.874** |

Paired mean difference per picture: **+0.019** (95% interval +0.005 to +0.035); better on 45 pictures, worse on 17. The pooled gain (+0.022) is about three times the difference we measured between two training runs of the same model (0.008, section 6.7), so it is small but probably real. The same comparison at the notebook's old default cutoff of 0.20 gave 0.783 to 0.805.

### 6.2 Cutoff (1764, 104 pictures with an object)

| Cutoff | Pooled IoU | Mean IoU | Precision | Recall |
|---|---|---|---|---|
| 0.80 | 0.772 | 0.709 | 0.969 | 0.792 |
| 0.70 | 0.782 | 0.717 | 0.963 | 0.806 |
| 0.60 | 0.788 | 0.721 | 0.959 | 0.815 |
| 0.50 | 0.792 | 0.725 | 0.954 | 0.824 |
| 0.40 | 0.797 | 0.728 | 0.950 | 0.832 |
| 0.30 | 0.800 | 0.731 | 0.944 | 0.840 |
| 0.20 | 0.805 | 0.733 | 0.935 | 0.852 |
| 0.15 | 0.807 | 0.735 | 0.927 | 0.861 |
| **0.10** | **0.807** | 0.734 | 0.913 | **0.874** |

The IoU barely changes below 0.20; going lower mostly trades precision for recall.

**How far can the cutoff be pushed to catch more object?** The sweep below goes down to 0.01. "caught" = share of the true object that was painted (pooled); "extra" = sky painted by mistake as % of the picture (average per picture); "good" = pictures with at least 90% caught and at most 2% extra; **F2** counts missed object twice as bad as extra paint.

U-Net 1764, known cameras (104 pictures with an object):

| Cutoff | Pooled IoU | Caught % | Extra % | Good pictures | F2 |
|---|---|---|---|---|---|
| 0.20 | 0.805 | 85.2 | 0.52 | 41 | 0.868 |
| **0.10** | **0.807** | 87.4 | 0.73 | 37 | 0.882 |
| 0.07 | 0.806 | 88.7 | 0.89 | 33 | 0.889 |
| 0.05 | 0.800 | 90.0 | 1.10 | 37 | 0.896 |
| 0.03 | 0.784 | 91.9 | 1.49 | 36 | 0.903 |
| 0.02 | 0.765 | 93.2 | 1.90 | 37 | **0.905** |
| 0.01 | 0.724 | 94.8 | 2.68 | 30 | 0.901 |

U-Net 1764, unseen cameras (35 pictures with an object):

| Cutoff | Pooled IoU | Caught % | Extra % | Good pictures | F2 |
|---|---|---|---|---|---|
| 0.20 | 0.312 | 35.5 | 1.70 | 8 | 0.395 |
| **0.10** | 0.317 | 36.5 | 1.86 | 8 | 0.404 |
| 0.05 | 0.322 | 37.7 | 2.11 | 8 | 0.415 |
| 0.02 | **0.324** | 39.4 | 2.64 | 8 | 0.427 |
| 0.01 | 0.321 | 40.5 | 3.24 | 9 | **0.434** |

YOLO 1764 (1000 epochs), key rows:

| Set | Confidence | Pooled IoU | Caught % | Extra % | Good pictures | F2 |
|---|---|---|---|---|---|---|
| Known | 0.35 | 0.779 | 81.9 | 0.42 | 53 | 0.841 |
| Known | 0.10 | 0.798 | 84.3 | 0.46 | 55 | 0.860 |
| Known | **0.05** | 0.807 | 85.4 | 0.48 | 56 | 0.869 |
| Known | 0.01 | 0.808 | 86.5 | 0.59 | 56 | 0.876 |
| Unseen | 0.35 | 0.301 | 34.8 | 1.81 | 8 | 0.386 |
| Unseen | **0.05** | 0.313 | 36.8 | 2.17 | 9 | 0.405 |
| Unseen | 0.01 | 0.315 | 37.2 | 2.25 | 9 | 0.409 |

What this shows:
- **On known cameras** a lower cutoff catches more: 87.4% at 0.10, 90.0% at 0.05, 94.8% at 0.01. The cost is more extra paint and a falling IoU: it is flat down to 0.07, 0.800 at 0.05 and 0.765 at 0.02. F2 keeps rising down to 0.02 only because it counts missed object double.
- **On unseen cameras the cutoff hardly helps.** Going from 0.10 to 0.01 raises the share caught only from 36.5% to 40.5% while precision falls from 70.6% to 60.7%, and the number of good pictures stays at 8 to 9 of 35. The under-masking there comes from the model not recognising the objects, not from a cutoff that is too high.
- **YOLO cannot be pushed as far** (86.5% caught at its lowest tested confidence, 0.01, the floor used when predicting).
- **Recommended cutoff: 0.10** as a balance (IoU at its best, 87% caught, 0.7% extra). If catching object matters most and extra paint is acceptable, **0.05** catches 90% of the object on known cameras for 0.007 less IoU and 1.1% extra paint.

### 6.3 By object share (mean IoU per picture)

| Object share | Pictures | 1649 | 1764 |
|---|---|---|---|
| 0 to 1% | 18 | 0.610 | 0.602 |
| 1 to 5% | 35 | 0.690 | 0.721 |
| 5 to 15% | 28 | 0.788 | 0.797 |
| 15% and more | 20 | 0.800 | 0.822 |

The model is weakest on cameras with **very little object** (under 1%): a tiny object is easy to get wrong in IoU terms, and it is where the model most often over-paints.

### 6.4 By country group and by test round (mean IoU per picture)

| Group | Pictures | 1649 | 1764 |
|---|---|---|---|
| Big four (UK, US, NZ, KR) | 63 | 0.726 | 0.746 |
| All other countries | 41 | 0.698 | 0.717 |
| Round 1 nights | 54 | 0.714 | 0.728 |
| Round 2 nights | 50 | 0.717 | 0.742 |

**Pictures with no object in the mask** (13): the median share of the picture marked as object by mistake is **0.00%** for all models.

### 6.5 Unseen cameras (38 pictures, 15 cameras, 35 pictures with an object)

> **Superseded (2026-12-17).** This section was measured with the **uncorrected archive masks**. Many of them were wrong (for example one camera's mask covered 100% of the picture), so the low scores below are largely label errors. With the corrected masks the shipped model reaches pooled IoU **0.699** on this set (section 6.10), not 0.317. The text below is kept as it was.

| | Pooled IoU | Mean per picture | Mean per camera | Median per camera | Precision | Recall |
|---|---|---|---|---|---|---|
| U-Net 1649 | 0.316 | 0.459 | 0.454 | 0.534 | 0.672 | 0.373 |
| **U-Net 1764** | 0.317 | 0.459 | 0.450 | 0.509 | 0.706 | 0.365 |

Paired per camera (1764 minus 1649): mean difference **-0.004**, interval -0.024 to +0.017; better on 4 cameras, worse on 5, of 14. **The extra nights of known cameras did not help unseen cameras.**

What the model gets right and wrong on the unseen set (U-Net 1764, as a share of the whole picture, all pixels together):

| | model: object | model: sky |
|---|---|---|
| **mask: object** | 5.05% (right) | 8.77% (missed) |
| **mask: sky** | 2.12% (painted by mistake) | 84.07% (right) |

It caught **36.5%** of the true object and kept 97.5% of the sky: it **under-masks** on unseen cameras. Averaged per picture it caught 69% of the object, with 69% of its paint right; 8 of 35 pictures are "good" (caught at least 90%, extra at most 2% of the picture). The difference between 36.5% (pooled) and 69% (per picture) shows that it fails mainly on cameras with **large** objects.

Scores per camera range from nearly perfect (IoU about 0.92) to almost nothing (IoU about 0), so a single average hides a lot. The camera IDs are not listed here.

### 6.6 YOLO (for comparison, not used in the RMS prototype)

YOLO11s-seg was trained on the same pictures (objects as polygons, 640 px; the 1764 model for 1000 epochs). Its validation set during training was the training pictures, so its own training scores say nothing about new cameras. Scored at its best confidence (0.05) and U-Net at 0.10:

| Model | Known: pooled IoU | Known: mean per picture | Known: recall | Unseen: pooled IoU | Unseen: mean per camera |
|---|---|---|---|---|---|
| YOLO 1649 | 0.781 | 0.698 | 0.834 | 0.305 | 0.441 |
| YOLO 1764 (1000 epochs) | 0.807 | 0.730 | 0.854 | 0.313 | 0.457 |
| U-Net 1649 | 0.785 | 0.715 | 0.860 | 0.316 | 0.454 |
| **U-Net 1764** | **0.807** | **0.734** | **0.874** | **0.317** | 0.450 |

At their best cutoffs the two 1764 models are **level** on both test sets (differences well inside the noise). U-Net catches slightly more of the object (recall 0.874 against 0.854); YOLO paints slightly less extra (precision 0.936 against 0.913). On the held-out nights YOLO also gives more pictures that are "good" (56 of 104 against 37 for U-Net at 0.10): it outlines whole objects more cleanly, while U-Net catches more object overall. On the older 144-picture set YOLO is slightly ahead (section 6.8). YOLO's single-picture results swing more: its biggest drops between 1649 and 1764 are -0.62 and -0.52 IoU, against -0.25 and -0.23 for U-Net.

A caution about epochs: an earlier 500-epoch YOLO 1764 scored 0.816 pooled on known cameras at the default confidence of 0.35, against 0.779 for the 1000-epoch model at the same setting. That model was overwritten and was never scored at its best confidence, so **we cannot say whether longer training made YOLO better or worse**. `TODO`: retrain a 500-epoch YOLO under another name and score both at their best confidence.

U-Net is used for RMS mainly for non-accuracy reasons: on accuracy the two are level (YOLO slightly ahead on some measures, U-Net on others), U-Net is simpler to ship in RMS, and it has a simpler licence (YOLO is AGPL-3.0).

### 6.7 Two training runs of the U-Net 1764 (run-to-run noise)

The same recipe trained twice, with seed 0 and seed 1 (different random picture order, picture changes and starting values; everything else identical), cutoff 0.10:

| | Known: pooled IoU | Known: mean per picture | Unseen: pooled IoU | Unseen: mean per picture |
|---|---|---|---|---|
| Seed 0 | 0.807 | 0.734 | 0.317 | 0.459 |
| Seed 1 | 0.799 | 0.733 | 0.310 | 0.454 |

- Paired per picture, seed 1 minus seed 0: known cameras mean -0.001 (interval -0.015 to +0.011; better on 31, worse on 29, within 0.01 on 44); unseen cameras mean -0.005 (interval -0.017 to +0.008).
- The two seeds' scores per picture are very similar (correlation 0.93 on known cameras, 0.99 on unseen). On one picture they usually differ by about 0.01, but the largest difference was 0.39 on a known-camera picture.
- Per camera on the unseen set: mean difference -0.003, largest 0.08.

So the noise between two runs is about **0.01 pooled IoU**, smaller than the 0.02 assumed earlier, but this is only **one pair of runs**, so treat it as a rough size and not an exact value. It is not included in the intervals elsewhere in this document.

### 6.8 The 144 older test pictures (cutoffs 0.10 and 0.05)

144 reviewed pictures from October nights, never trained on; 110 have an object in the mask.

| Model | Pooled IoU | Mean per picture | Precision | Recall |
|---|---|---|---|---|
| U-Net 1649 | 0.802 | 0.692 | 0.866 | 0.916 |
| **U-Net 1764** | 0.818 | 0.702 | 0.881 | 0.920 |
| YOLO 1649 | 0.822 | 0.728 | 0.907 | 0.897 |
| **YOLO 1764** | **0.829** | **0.726** | 0.919 | 0.894 |

| Subset (pooled IoU) | Pictures | U-Net 1649 | U-Net 1764 | YOLO 1649 | YOLO 1764 |
|---|---|---|---|---|---|
| Big four | 36 | 0.842 | 0.854 | 0.852 | 0.859 |
| Other countries | 74 | 0.778 | 0.795 | 0.802 | 0.810 |
| Cameras never trained on | 6 | 0.577 | 0.602 | 0.621 | 0.658 |

Paired per picture (1764 minus 1649): U-Net **+0.010** (interval -0.006 to +0.028; better on 44, worse on 24); YOLO **-0.001** (interval -0.019 to +0.015; better on 50, worse on 35). Neither change is clearly different from zero. On this set YOLO is slightly ahead of U-Net (0.829 against 0.818 pooled, 0.726 against 0.702 per picture). The "never trained on" subset has only 6 pictures, so it says little.

### 6.9 The TFLite files that RMS uses

For RMS the model was converted from PyTorch to TensorFlow Lite (LiteRT-Torch) and the weights were stored as 8-bit integers (`wi8`, about 4 times smaller; the maths still runs in float). All 299 test pictures above were scored with each version at cutoff 0.10:

| Version | Size | Pooled IoU: known / unseen / older 144 | Mask pixels that differ from PyTorch |
|---|---|---|---|
| PyTorch (reference) | 98 MB | 0.8073 / 0.3171 / 0.8177 | n/a |
| TFLite fp32 | 97.8 MB | 0.8073 / 0.3171 / 0.8177 | 0.0000% on every set |
| **TFLite wi8 (shipped)** | **24.7 MB** | **0.8071 / 0.3168 / 0.8176** | **0.006% / 0.014% / 0.006%** |
| TFLite dyn8 (int8 weights and activations) | 24.7 MB | 0.8056 / 0.3147 / 0.8212 | 0.17% / 0.13% / 0.12% |

- The fp32 conversion is identical to PyTorch, and `wi8` differs by at most 0.0003 IoU, so **every number in this document applies to the shipped file** (to three decimals, with one exception: unseen mean per picture is 0.458 instead of 0.459).
- `dyn8` is faster (0.10 s against 0.32 s on a desktop CPU) but changes the masks a little more, so it is not used.
- The `wi8` file was run on the TFLite runtime that RMS installs (`tflite-runtime`) and on `ai-edge-litert`, and both gave the same mask. Speed: about 0.7 s per flat with `tflite-runtime` on a desktop CPU. `TODO`: measure it on a Raspberry Pi.
- Shipped file: `unet_v1.tflite` = `unet_1764_pretrained_s0_wi8.tflite`, 24,701,488 bytes, SHA-256 `4137cedeae48c90f848ba026df1f91f01b081d1f398aeaaa8126b4ed9c2da854`.

### 6.10 A smaller model: base 24, distilled (4.4 MB), and the corrected test sets

RMS wants a model file of at most 10 MB; the shipped file is 24.7 MB.

**The small model.** A plain U-Net with no pretrained encoder: 5 levels with 24, 48, 96, 192 and 384 filters, **4,367,857** numbers to learn (4.4 MB as an int8 TFLite file, 17.5 MB as a float file). It is trained by **distillation**: the loss is BCE + Dice against the real mask, plus 1.0 x BCE against the probabilities of the shipped 24.7 MB model (the "teacher", which always gets its own two input channels). Everything else is as in section 4 (the same 1764 pictures and augmentation, 500 epochs, batch 4). Two seeds (0 and 1) were trained for each input.

**Input channels tested** (picture shrunk to 512x288, `x` = grey values 0 to 255):

| Name | Channels |
|---|---|
| `12` | the two channels of the big model: `x/255 - 0.5` and `clip((x - mean) / max(std, 8), -4, 4) / 2` |
| **`2X`** | the second channel above, plus a **black top-hat**: `clip((closing(x, 121 x 121 square) - x) / 128, 0, 1.5)` |
| `X` | the black top-hat only |

The black top-hat is large where a dark thing sits in a brighter area, so it was tried to widen the difference between object and sky. It is one `cv2.morphologyEx` call (a square window is used because a round one is about 90 times slower in training). In a quick check without any training, a local-normalisation channel separated object and sky worse than plain brightness, while the top-hat separated them better, so only the top-hat was trained.

**Pooled IoU at cutoff 0.10, mean of the two seeds** (pictures with an object):

| Test set | Pictures | Shipped model (24.7 MB) | small `12` | small `2X` | small `X` |
|---|---|---|---|---|---|
| Known cameras (117 held-out nights) | 104 | 0.807 | 0.799 | **0.803** | 0.779 |
| Unseen cameras, **corrected masks** | 34 | 0.699 | 0.622 | **0.682** | 0.623 |
| Older 144 pictures | 110 | 0.818 | 0.811 | 0.808 | 0.791 |
| **New cameras (79)** | 46 | **0.745** | 0.702 | 0.707 | 0.688 |

- **`2X` against `12`:** +0.003, +0.060, -0.003 and +0.006 on the four sets. The gain is clear only on the corrected unseen set (both `2X` seeds, 0.657 and 0.706, beat both `12` seeds, 0.623 and 0.620), and that set has only 12 cameras with 3 almost identical nights each. On the other three sets the differences are inside the run-to-run noise. The unseen masks were also corrected after model results had been seen, which favours all models a little (the 79 new-camera masks were not changed that way). **So `2X` is a small, not proven, gain; it was never worse than `12` by more than noise.**
- **`X` alone is worse** (about -0.02 on known and older cameras).
- **Run-to-run noise** between two seeds of the same input: up to 0.05 pooled IoU on the unseen set, about 0.01 on known cameras.
- **Chosen:** `2X`, seed 1 (mean pooled IoU over the four sets 0.753, against 0.747 for seed 0; the seed was picked on the test sets, so its numbers are slightly optimistic).
- **Size against accuracy:** compared with the shipped model, the small `2X` (mean of two seeds) loses 0.004 (known), 0.010 (older), 0.017 (corrected unseen) and 0.038 (new cameras) pooled IoU; the chosen seed 1 alone is level with the shipped model on the corrected unseen set (0.706 against 0.699). The mean IoU per picture differs less: 0.623 against 0.634 on the new cameras (seed 1). Bigger small models did not help (base 32 and base 16 scored like base 24 without distillation; base 8, 0.5 MB, was clearly worse).

**The TFLite file** (converted with LiteRT-Torch, weights stored as int8 as in 6.9), cutoff 0.10, pooled IoU:

| Version | Size | Known | Unseen (corrected) | Older 144 | New cameras (79) | Mean mask IoU with PyTorch |
|---|---|---|---|---|---|---|
| Small `2X` seed 1, PyTorch | 17.5 MB | 0.7988 | 0.7060 | 0.8056 | 0.7013 | 1.0000 |
| **Small `2X` seed 1, TFLite wi8** | **4.44 MB** | **0.7986** | **0.7061** | **0.8054** | **0.7012** | 0.990 to 0.998 |
| Shipped model, TFLite wi8 | 24.7 MB | 0.8071 | 0.6985 | 0.8176 | 0.7444 | n/a |

- The int8 file scores within 0.0003 of PyTorch on all four sets; its masks differ from PyTorch's in at most 0.013% of the pixels. The fp32 file is identical to PyTorch (largest probability difference 0.00001).
- Speed: about 0.26 s per flat on a desktop CPU with the XNNPACK delegate (`ai-edge-litert`). `TODO`: measure it on a Raspberry Pi.
- **Not yet in RMS.** The small model needs the top-hat channel computed in `AutoMask.py` (cv2 and numpy, which RMS already uses, no new dependency), a new file name, size and checksum.
- File: `unet_1764_plain24_distill_2X_s1_wi8.tflite`, 4,441,904 bytes, SHA-256 `1de086cc677fac65286aa4768415feab2de2e71173f4fff0ad21306fb4c91c60`.

**What the new cameras show.** On the 79 new cameras the shipped model reaches pooled IoU 0.745 (mean per picture 0.634), much closer to the known-camera result than the old unseen number of 0.32 suggested. For the picture mix: object under 5% of the picture (20 pictures) is the hard group, with IoU about 0.5 and about 60% of the object caught by both models; objects of 5% and more are caught at 82 to 89%. In the four worst pictures (IoU 0.00) the object is a bright or dark patch in a corner of a very dark or noisy flat, and both models paint nothing. The labels are tight around the edges and include small patches; the models paint on average about 1% of the picture more than the labeller at the edges, which lowers the IoU even where the object is found.

## 7. Limitations

- **New cameras are harder than known cameras.** With corrected masks the shipped model gets pooled IoU 0.699 on the 15 unseen big-four cameras and 0.745 on the 79 new cameras (section 6.10), against 0.807 on known cameras. The earlier figure of 0.32 on unseen cameras (6.5) was mostly wrong masks, not a model failure. Adding more nights of the same cameras did not help unseen cameras (measured with the old masks; not repeated); what probably helps is **more different cameras**.
- **Under-masking** (missed object, the more harmful mistake): on the 15 unseen big-four cameras the shipped model's recall is 0.76 against a precision of 0.89; on the 79 new cameras the two are about equal (0.85 and 0.86). The recommended cutoff of 0.10 reduces this a little but does not fix it.
- **Weak on small objects** (under 5% of the picture): IoU about 0.5, with about 60% of the object caught, on the 79 new cameras; on known cameras the weak group is objects under 1% of the picture (section 6.3). Objects in a corner of a very dark or noisy flat are often missed completely.
- **The unseen test masks were not trustworthy.** They were archive masks that were not reviewed (one covered 100% of the picture, one marked nothing where there clearly is an object). On 2026-12-17 the masks of 12 of the 15 cameras were corrected by hand; **3 cameras are still unreviewed**. The corrected masks were fixed after model results had been seen.
- **Labelling style.** The 79 new-camera masks were drawn tightly and include small patches; the models paint about 1% of the picture more than the labeller at object edges, which lowers IoU even when the object is found.
- **Small samples.** The unseen test has only 15 cameras (about 12 independent ones: nights of one camera look almost the same). Only the U-Net 1764 and the small models were trained twice (two seeds); the other models were trained once. Run-to-run noise is about 0.01 pooled IoU on known cameras and up to 0.05 on the unseen set; it is not in the intervals.
- **One labeller.** The reviewed masks were made by one person.
- **Only tested on whole-night flats at 1280x720** (and 1920x1080 in a few cases). Not tested on single video frames or FF `avepixel` pictures, moon or cloud pictures, or unusual lenses.
- **The mask is only a first draft.** Pole-like thin objects and fine tree edges are often smoothed away.
- **Pictures that are not 16:9** are stretched to 512x288 before the model sees them.

## 8. Files and how to reproduce

Paths are relative to the project folder.

| Part | File |
|---|---|
| Training script (plain script; same code as the notebook) | `u_net/1764_images/train_unet_1764.py` |
| Same script with `SEED = 1` (second run) | `u_net/1764_images/train_unet_1764_s1.py` |
| Notebook (training + scoring) | `u_net/1764_images/ml_unet_1764.ipynb` |
| Training log | `u_net/1764_images/train_unet_1764.log` |
| Model | `u_net/1764_images/ml_unet_1764/results_pretrained_s0/unet_1764_pretrained_s0.pt` |
| Training curve | `.../results_pretrained_s0/losses_pretrained_s0.npy` |
| Second seed model | `.../results_pretrained_s1/unet_1764_pretrained_s1.pt` |
| Training data | `u_net/1764_images/final_dataset/` |
| Test sets | `test_sets/recent_144_reviewed`, `test_sets/pilot_heldout`, `test_sets/pilot_heldout2`, `test_sets/big4_nov3` |
| Comparison notebook (1649 vs 1764, U-Net and YOLO) | `notebooks/compare_1764_heldout.ipynb` (at the top of the repository) |
| Saved per-picture scores | `comparison/heldout_1649_vs_1764_per_picture.csv` |
| Labelling tools | `check_masks.py`, `maskcore.py`, `mask_editor.py`, `mask_editor.html`, `make_manifest.py`, `make_label_priority.py` |
| Extra-night picking | `pilot_pick.py` (runs on the data server), `make_pilot_review.py`, `make_pilot_trainset.py` |
| Small model: training (distillation, input `12`, base 24) | `u_net/1764_images/train_unet_1764_plain24_distill.py` |
| Small model: training with the input variants `12`, `2X`, `X`, `1X` | `u_net/1764_images/train_unet_1764_plain24_distill_ch.py --inputs 2X --seed 1` |
| Small model: scoring all variants on the four test sets | `u_net/1764_images/score_channels.py` |
| Small model: your masks against the models' masks, per picture | `u_net/1764_images/compare_new_masks.ipynb` |
| Small model: conversion to TFLite (fp32 and int8 weights) and check against PyTorch | `u_net/1764_images/export_tflite_2x.py` (run in the conversion environment) |
| Small model: scoring the TFLite file on the four test sets | `u_net/1764_images/check_tflite_2x.py` |
| Small model files | `.../results_plain24_distill_2X_s1/unet_1764_plain24_distill_2X_s1.pt`, `.../tflite/unet_1764_plain24_distill_2X_s1_{fp32,wi8}.tflite` |
| New test cameras: finding flats on the server (read-only), copying one flat per camera | `count_new_flats.py`, `fetch_new_flats.py` (run on the data server) |
| New test cameras: review set for the mask editor, finished masks | `make_new_review.py`; `test_sets/new_cameras_dec17` |
| Unseen test set with corrected masks (old masks kept as `mask_old.bmp`) | `test_sets/big4_nov3` |

**Model file**

| | |
|---|---|
| File | `unet_1764_pretrained_s0.pt` (a plain PyTorch `state_dict`) |
| Size | 97,959,839 bytes (about 98 MB) |
| SHA-256 | `adfdee724db75c5bb8c8345b214bd46160496f9cfc0d95527a2d502f1debf3e9` |

To train again: put the training pictures in `final_dataset` and the test pictures in `recent_144_reviewed` next to the script, then run `python -u train_unet_1764.py` (about 4 hours on a modern GPU; set `EPOCHS = 2` first to check that everything runs). To rescore: open `compare_1764_heldout.ipynb` and use "Restart and Run All".

Software used: Python 3.11, PyTorch 2.x and torchvision (the saved file loads with `torch.load(..., weights_only=True)`), OpenCV, NumPy.

## 9. Using the model in RMS (SkyFit)

A prototype button **ML Mask** exists in a local copy of the RMS repository (the Mask tab of SkyFit2). It needs **no PyTorch**: it runs the TFLite file on the TFLite runtime that RMS already installs, and it does not change `requirements.txt`.

1. Open a night folder that contains `flat.bmp`.
2. Click **ML Mask**; the model runs on the flat (about 1 second on a desktop CPU, no GPU needed) and the result appears as an editable mask.
3. Fix it with the polygon and brush tools, then save `mask.bmp`.

The prototype uses the cutoff 0.10. The model file (`unet_v1.tflite`, 24.7 MB) is looked for in `share/automask/`, or taken from the path in the environment variable `RMS_AUTOMASK_MODEL`. If it is not found, the code can download it once from a GitHub Release link, with a SHA-256 check and a model version number in the file name. If no TFLite runtime is installed the button is greyed out, and every other problem is shown as a message. See `Guides/AutoMask.md` in the RMS copy.

**A smaller model is a candidate** (section 6.10, `2X` seed 1, 4.4 MB). The RMS copy has **not** been changed for it yet: it needs the black top-hat channel computed in `AutoMask.py` with cv2 (no new dependency), the new file name, checksum and size, and an updated `Guides/AutoMask.md`.

**Not decided yet:** where the model file lives for everyone else: committed to the repository (24.7 MB, about 8% more to clone, and every retrained version would add another 25 MB to the history) or a GitHub Release file downloaded on first use. The download link is empty until the model is published. Both need Denis's agreement.

## 10. Licence, data release, open questions

- **Licence:** `TODO`. RMS itself is GPL-3, so the RMS integration code will be as well. The licence of the model weights and of this project's code has not been decided.
- **Pretrained encoder:** the encoder was initialised from torchvision's ImageNet ResNet34 weights. `TODO`: check what the ImageNet and torchvision terms allow for a released model.
- **Data:** the flats and masks belong to the Global Meteor Network. Permission to release the pictures, the masks or the camera IDs is **not yet decided**; this document therefore gives country groups only and no camera names.
- **YOLO:** Ultralytics YOLO is AGPL-3.0; it is not used in the RMS integration.
- **Decision for Denis (model size):** the shipped file is 24.7 MB; a 4.4 MB model that fits the 10 MB limit loses about 0.004 to 0.04 pooled IoU depending on the test set (6.10). Is that loss acceptable, and which of the two should RMS ship?
- **Open questions:** which model format RMS should ship (PyTorch or TFLite or ONNX), how the model file is distributed (Release file or Git LFS), cameras that upload masks but no flats, and how to get more different cameras for training.

**Authors and acknowledgements:** `TODO`.
