#!/usr/bin/env python3
"""[DISTILLATION + INPUT CHANNELS VERSION] base 24 U-Net trained to copy the current model (distillation), with a choice of input channels.
    --inputs 12   brightness + standardized brightness (the same input as train_unet_1764_plain24_distill.py)
    --inputs 2X   standardized brightness + X
    --inputs X    X only
    --inputs 1X   brightness + X
X = black top-hat: (closing of the picture with a K x K square window) - picture. It is large where a spot is darker than the sky around it.
The teacher (the current model) always gets the original 2 channels. Results go to results_plain24_distill_<inputs>_s<seed>.

    python -u train_unet_1764_plain24_distill_ch.py --inputs 2X --seed 0 2>&1 | tee train_distill_2X_s0.log

Based on train_unet_1764_plain24_distill.py (same data, same settings, same loss).
Made from ml_unet_1764.ipynb (cells 0, 1, 3, 4, 5, 6: the same code, nothing changed). After training, open the notebook,
run cell 0 and the cells below the training, and use "load saved network" (cell 7) to score the model.

    cd ~/gmn_mask/u_net_1764 && /mnt/contrails/asharma/gmn_mask/.venv/bin/python -u train_unet_1764.py 2>&1 | tee train_unet_1764.log
"""


# ======== notebook cell 0 ========
import os, json, time
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# ---------- settings you may change ----------
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--inputs", choices=["12", "2X", "X", "1X"], default="2X")
_ap.add_argument("--seed", type=int, default=0)
_ap.add_argument("--k", type=int, default=121, help="size of the square window of X, in pixels at 512 x 288")
_ap.add_argument("--epochs", type=int, default=500)
_ap.add_argument("--limit", type=int, default=0, help="quick test: train on only the first N pictures")
ARGS = _ap.parse_args()
INPUTS, K_WIN = ARGS.inputs, ARGS.k
MODEL = "plain"        # "pretrained" = U-Net with a ResNet34 encoder already trained on ImageNet | "plain" = the small U-Net learned from scratch
SEED = ARGS.seed       # run once with 0 and once with 1 (run-to-run noise is about 0.02, so one run is not enough to compare)
EPOCHS = ARGS.epochs    
DROP = 0.1      # try 2 first to check that everything works
CUT = 0.2              # decision cutoff used for the masks and the per-country table (a dot is "object" when the chance is at least this)
# ----------------------------------------------

# where the data is: on the GPU server (~/gmn_mask/u_net_1764) or on your own computer
CANDIDATES = [os.path.dirname(os.path.abspath(__file__)), os.path.expanduser("~/gmn_mask/u_net_1764"), "/home/asharma/Desktop/ml_models/u_net/1764_images"]
ROOT = next((p for p in CANDIDATES if os.path.isdir(f"{p}/final_dataset")), None)
if ROOT is None:
    raise SystemExit("final_dataset not found. Unzip training_set_1764.zip into u_net/1764_images (see the README of the repository).")
DATA = f"{ROOT}/final_dataset"                      # 1764 pictures: the 1531 labeled cameras + 233 extra nights of 118 of them (118 from round 1, 115 from round 2) (each extra night has its camera's verified mask)
TEST_CANDIDATES = [f"{ROOT}/recent_144_reviewed", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "test_sets", "recent_144_reviewed"),
                   "/home/asharma/Desktop/ml_models/test_sets/recent_144_reviewed"]
TEST_DIR = next((p for p in TEST_CANDIDATES if os.path.isdir(p)), None)
if TEST_DIR is None:
    raise SystemExit("recent_144_reviewed not found. Unzip test_sets.zip in the repository folder (see the README of the repository).")     # the 144 reviewed newest pictures: NEVER trained on
TAG = f"plain24_distill_{INPUTS}_s{SEED}"       # results go to results_plain24_distill_2X_s0 and so on, so no other model is touched
BASE = f"{ROOT}/ml_unet_1764"                       # this notebook's results are saved here
RES = f"{BASE}/results_{TAG}"
os.makedirs(RES, exist_ok=True)

train_names = sorted(f for f in os.listdir(DATA) if os.path.isdir(f"{DATA}/{f}"))
if ARGS.limit:
    train_names = train_names[:ARGS.limit]
test_names = sorted(f for f in os.listdir(TEST_DIR) if os.path.isdir(f"{TEST_DIR}/{f}"))
assert not set(train_names) & set(test_names), "a test picture is also in the training data"
assert all(os.path.exists(f"{TEST_DIR}/{n}/{x}") for n in test_names for x in ("flat.bmp", "mask.bmp")), "a test picture is missing a file"

# a test picture is named camera_date (for example uk0001_20261004); the camera is UNSEEN when no picture of it is in training
train_cameras = set(train_names)
camera_of = lambda n: n.split("_")[0]
unseen = [n for n in test_names if camera_of(n) not in train_cameras]
seen = [n for n in test_names if camera_of(n) in train_cameras]

device = "cuda" if torch.cuda.is_available() else "cpu"
print("data:", ROOT)
print("model:", MODEL, "| inputs:", INPUTS, "| window:", K_WIN, "| seed:", SEED, "| epochs:", EPOCHS)
print(len(train_names), "pictures to train on,", len(test_names), "test pictures (", len(unseen), "from cameras never seen in training,", len(seen), "from seen cameras )")
print("results will be saved in:", RES)
print("device:", device, "-", torch.cuda.get_device_name(0) if device == "cuda" else "no GPU found, this will be slow")


# ======== notebook cell 1 ========
W, H = 512, 288      # the size the U-Net works at: the same shape as a 1280x720 picture, just smaller

def read(folder, name):
    flat = cv2.imread(f"{folder}/{name}/flat.bmp", cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(f"{folder}/{name}/mask.bmp", cv2.IMREAD_GRAYSCALE)
    return flat, mask < 128                      # True = object, False = sky

def small_flat(flat):
    return cv2.resize(flat, (W, H), interpolation=cv2.INTER_AREA)

def small_mask(is_object):
    return (cv2.resize(is_object.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) >= 0.5).astype(np.uint8)

def make_input(f_small):
    """the 2 original channels (what the teacher gets)"""
    x = f_small.astype(np.float32)
    ch1 = x / 255 - 0.5                                          # plain brightness
    ch2 = np.clip((x - x.mean()) / max(float(x.std()), 8.0), -4, 4) / 2   # brightness relative to this picture
    return np.stack([ch1, ch2])

_SE = cv2.getStructuringElement(cv2.MORPH_RECT, (K_WIN, K_WIN))
def channel_x(f_small):
    """X = black top-hat: closing of the picture with a square window, minus the picture. Large where a spot is darker than the sky around it."""
    x = f_small.astype(np.float32)
    return np.clip((cv2.morphologyEx(x, cv2.MORPH_CLOSE, _SE) - x) / 128, 0, 1.5)

def make_student_input(f_small):
    """the channels the small model gets, chosen by --inputs"""
    c = make_input(f_small)
    parts = {"12": [c[0], c[1]], "2X": [c[1], channel_x(f_small)], "X": [channel_x(f_small)], "1X": [c[0], channel_x(f_small)]}[INPUTS]
    return np.stack(parts)

N_IN = 1 if INPUTS == "X" else 2      # number of channels the small model gets

full = {}                                        # the original-size test pictures, kept for the final score
for name in test_names:
    full[name] = read(TEST_DIR, name)

train_small = []
for n in train_names:
    f, m = read(DATA, n)
    train_small.append((small_flat(f), small_mask(m)))
print(len(train_small), "training pictures prepared; each is", train_small[0][0].shape)


# ======== notebook cell 3 ========
import torchvision

def block(i, o):
    """two filter layers: look for patterns, keep the numbers well-behaved, keep what matters, then dropout"""
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
        nn.Dropout2d(DROP))

class UNet(nn.Module):
    """the plain U-Net, learned from scratch (MODEL = "plain")"""
    def __init__(self, cin=2, base=16):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]            # 16, 32, 64, 128, 256 filters
        self.enc = nn.ModuleList([block(cin, c[0])] + [block(c[i], c[i + 1]) for i in range(4)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, stride=2) for i in range(4)])
        self.dec = nn.ModuleList([block(c[i] * 2, c[i]) for i in range(4)])
        self.out = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):                 # going DOWN the left side
            x = e(x)
            if i < 4:
                skips.append(x)                          # remember this level for later
                x = F.max_pool2d(x, 2)                   # shrink the picture to half size
        for i in (3, 2, 1, 0):                           # going UP the right side
            x = self.up[i](x)                            # enlarge to double size
            x = torch.cat([x, skips[i]], 1)              # join with the remembered detail (the skip connection)
            x = self.dec[i](x)
        return self.out(x)                               # one number per dot

class ResNetUNet(nn.Module):
    """U-Net whose left side (encoder) is a ResNet34 already trained on ImageNet (MODEL = "pretrained")"""
    def __init__(self, pretrained=True):
        super().__init__()
        r = torchvision.models.resnet34(weights="IMAGENET1K_V1" if pretrained else None)
        w = r.conv1.weight.data                                   # (64, 3, 7, 7): the colour filters
        r.conv1 = nn.Conv2d(2, 64, 7, 2, 3, bias=False)           # our picture has 2 channels, not 3
        if pretrained:
            r.conv1.weight.data = w.sum(1, keepdim=True).repeat(1, 2, 1, 1) / 2    # grey version of the colour filters
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2); self.d4 = block(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2); self.d3 = block(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2);  self.d2 = block(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 64, 2, stride=2);   self.d1 = block(128, 64)
        self.up0 = nn.ConvTranspose2d(64, 32, 2, stride=2);   self.d0 = block(32, 32)
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        s0 = self.stem(x)               # 1/2 size
        s1 = self.l1(self.pool(s0))     # 1/4
        s2 = self.l2(s1)                # 1/8
        s3 = self.l3(s2)                # 1/16
        s4 = self.l4(s3)                # 1/32
        x = self.d4(torch.cat([self.up4(s4), s3], 1))
        x = self.d3(torch.cat([self.up3(x), s2], 1))
        x = self.d2(torch.cat([self.up2(x), s1], 1))
        x = self.d1(torch.cat([self.up1(x), s0], 1))
        x = self.d0(self.up0(x))
        return self.out(x)

def build_model(pretrained):
    return ResNetUNet(pretrained=pretrained) if MODEL == "pretrained" else UNet(N_IN, 24)

check_model = build_model(pretrained=False)      # only for this check; the real `model` is created in the training cell
print(f"{MODEL}: {sum(p.numel() for p in check_model.parameters()) / 1e6:.2f} million numbers to learn")
check = torch.randn(1, N_IN, 288, 512)                      # a fake picture, just to test the shapes
print("input:", tuple(check.shape), "-> output:", tuple(check_model(check).shape))


# ======== notebook cell 4 ========
rng = np.random.default_rng(SEED)        # fixed seed so the "random" changes are repeatable

def augment(f, m):
    """a slightly different version of the same picture every round, so the network can't just memorize it"""
    if rng.random() < 0.5:                                   # flip left-right (never upside down: the ground stays at the bottom)
        f, m = np.ascontiguousarray(f[:, ::-1]), np.ascontiguousarray(m[:, ::-1])
    M = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-3, 3), rng.uniform(0.9, 1.1))   # tiny rotation and zoom
    M[:, 2] += (rng.uniform(-0.05, 0.05) * W, rng.uniform(-0.05, 0.05) * H)                   # tiny shift
    f = cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    m = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)  # same change to the mask
    x = np.clip(f.astype(np.float32) / 255, 0, 1) ** rng.uniform(0.7, 1.4)                    # random brightness curve
    x = np.clip((x - 0.5) * rng.uniform(0.7, 1.3) + 0.5 + rng.uniform(-0.1, 0.1), 0, 1)       # random contrast and brightness
    x = x + rng.normal(0, rng.uniform(0, 0.02), x.shape)                                       # a little random noise
    return np.clip(x * 255, 0, 255).astype(np.uint8), m

def loss_fn(logit, y):
    """one number for 'how wrong is the network': smaller is better"""
    bce = F.binary_cross_entropy_with_logits(logit, y)
    p = torch.sigmoid(logit)                                  # turn each output into a 0..1 chance of being an object
    inter = (p * y).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
    return bce + dice.mean()


# ======== notebook cell 5 ========
BATCH = 4            # pictures looked at together before each adjustment
torch.manual_seed(SEED)
torch.set_num_threads(8)

model = build_model(pretrained=True).to(device)
if MODEL == "pretrained":
    is_enc = lambda n_: n_.split(".")[0] in ("stem", "l1", "l2", "l3", "l4")
    enc = [p for n_, p in model.named_parameters() if is_enc(n_)]
    dec = [p for n_, p in model.named_parameters() if not is_enc(n_)]
    opt = torch.optim.AdamW([{"params": enc, "lr": 5e-4}, {"params": dec, "lr": 2e-3}], weight_decay=1e-4)   # the pre-trained half learns more slowly
    max_lr = [5e-4, 2e-3]
else:
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    max_lr = 2e-3
steps = EPOCHS * ((len(train_small) + BATCH - 1) // BATCH)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, total_steps=steps, pct_start=0.15)

# ---- DISTILLATION: the current model (pretrained ResNet34 U-Net) is the TEACHER. The small model is trained on the
# camera's real mask AND to copy the teacher's probabilities (a soft target), so it also learns how the teacher behaves.
ALPHA = 1.0                # weight of "copy the teacher" next to "match the real mask"
TEACHER_PATH = f"{BASE}/results_pretrained_s0/unet_1764_pretrained_s0.pt"
teacher = ResNetUNet(pretrained=False)
teacher.load_state_dict(torch.load(TEACHER_PATH, map_location="cpu", weights_only=True))
teacher = teacher.to(device).eval()
for p_ in teacher.parameters():
    p_.requires_grad_(False)
print("teacher loaded:", TEACHER_PATH, "| ALPHA", ALPHA)

losses = []
t0 = time.time()
for epoch in range(1, EPOCHS + 1):
    model.train()
    order = rng.permutation(len(train_small))             # shuffle the pictures each round
    total, count = 0.0, 0
    for b in range(0, len(order), BATCH):
        xs, xt, ys = [], [], []
        for k in order[b:b + BATCH]:
            f, m = augment(*train_small[k])
            xs.append(make_student_input(f)); xt.append(make_input(f)); ys.append(m[None].astype(np.float32))
        if len(xs) < 2:
            continue                                       # the network needs at least 2 pictures at a time
        x, y = torch.from_numpy(np.stack(xs)).to(device), torch.from_numpy(np.stack(ys)).to(device)
        x_teacher = torch.from_numpy(np.stack(xt)).to(device)
        opt.zero_grad()
        logit = model(x)
        with torch.no_grad():
            t_prob = torch.sigmoid(teacher(x_teacher))                 # what the teacher says for this same (augmented) picture
        loss = loss_fn(logit, y) + ALPHA * F.binary_cross_entropy_with_logits(logit, t_prob)    # 1) wrong against the real mask + different from the teacher
        loss.backward()                                    # 2) work out which numbers to change, and which way
        opt.step(); sched.step()                           # 3) change them a little
        total += loss.item(); count += 1
    losses.append(total / count)
    print(f"epoch {epoch:3d}/{EPOCHS}  loss {losses[-1]:.4f}  [{time.time() - t0:.0f}s]")
    if epoch % 25 == 0:                                    # safety copy on disk, in case the connection drops
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, f"{RES}/unet_1764_{TAG}_ckpt.pt")
        np.save(f"{RES}/losses_{TAG}.npy", np.array(losses))
np.save(f"{RES}/losses_{TAG}.npy", np.array(losses))


# ======== notebook cell 6 ========
torch.save({k: v.cpu() for k, v in model.state_dict().items()}, f"{RES}/unet_1764_{TAG}.pt")
print("saved to", f"{RES}/unet_1764_{TAG}.pt")


print("TRAINING FINISHED: model saved in", RES)
open(f"{RES}/DONE.txt", "w").write("finished\n")
