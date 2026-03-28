# ============================================================
# UNet 3+ — Satellite Change Detection
# Multi-Stage Training Script
#
# HOW TO USE
# ──────────
# 1. Edit the CFG dict below — it is the ONLY place you ever
#    need to change paths, epochs, batch-size, LRs, etc.
# 2. Run:  python unet3plus_multistage.py
#    or upload to a Kaggle notebook and run cell-by-cell.
#
# CHECKPOINTING & RESUME
# ──────────────────────
# Every run saves:
#   • BEST checkpoint  : saved when val_loss improves
#   • PERIODIC checkpoint: saved every CFG["CKPT_FREQ"] epochs
#     (survives session drops — you never lose more than CKPT_FREQ epochs)
# On re-run the script auto-detects the latest available checkpoint
# (best or periodic) and resumes from there automatically.
#
# Stage 1 : with_shift + without_shift  (CFG["EPOCHS_S1"] epochs)
# Stage 2 : Real/subset fine-tuning     (CFG["EPOCHS_S2"] epochs)
# ============================================================


import os, sys, re, json, glob, traceback
from pathlib import Path

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import backend as K
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, concatenate, Conv2DTranspose,
    BatchNormalization, Dropout, Input, Activation)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import load_img, img_to_array

print("Imports OK")
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)
    print(f"GPU(s) ready: {len(gpus)}")
else:
    print("No GPU — running on CPU")


# ╔══════════════════════════════════════════════════════════════╗
# ║              SINGLE POINT OF CONTROL                         ║
# ║  Change ONLY this dict to reconfigure everything.            ║
# ╚══════════════════════════════════════════════════════════════╝
CFG = {
    # ── Paths ──────────────────────────────────────────────────────
    # Root of the unzipped ChangeDetectionDataset on Kaggle:
    "DATASET_ROOT": "/kaggle/input/satellitechangedetectiondataset/ChangeDetectionDataset",

    # Where checkpoints, logs and plots are saved:
    "CKPT_DIR":     "/kaggle/working",

    # Sub-dataset names (relative to DATASET_ROOT):
    "DS_WITH_SHIFT":    "with_shift",
    "DS_WITHOUT_SHIFT": "without_shift",
    "DS_REAL":          "Real/subset",

    # Subfolder names inside every split  (A / B / OUT):
    "IMAGE_SUB":  "A",
    "CHANGE_SUB": "B",
    "MASK_SUB":   "OUT",

    # Recognised image extensions:
    "EXTS": {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"},

    # ── Image ──────────────────────────────────────────────────────
    "IMG_H": 256,
    "IMG_W": 256,
    "IN_CHANNELS": 6,   # A(3) + B(3) — do not change unless you change the model

    # ── Training ───────────────────────────────────────────────────
    "EPOCHS_S1":   50,          # Stage 1: synthetic pre-training
    "EPOCHS_S2":   100,         # Stage 2: real data fine-tuning
    "BATCH_SIZE":  8,
    "LR_S1":       1e-4,        # initial learning rate for Stage 1
    "LR_S2":       3e-5,        # lower LR for Stage 2 (avoid catastrophic forgetting)
    "SEED":        1998,

    # ── Checkpointing ──────────────────────────────────────────────
    # Save a periodic checkpoint every CKPT_FREQ epochs.
    # If a session drops you lose at most CKPT_FREQ epochs of work.
    # Lower = safer, more disk usage.
    "CKPT_FREQ":   5,

    # ── Callbacks ──────────────────────────────────────────────────
    "ES_PATIENCE_S1":  10,      # EarlyStopping patience, Stage 1
    "ES_PATIENCE_S2":  15,      # EarlyStopping patience, Stage 2
    "RLR_PATIENCE_S1": 5,       # ReduceLROnPlateau patience, Stage 1
    "RLR_PATIENCE_S2": 7,       # ReduceLROnPlateau patience, Stage 2
    "RLR_FACTOR":      0.5,     # LR reduction factor
    "MIN_LR_S1":       1e-7,
    "MIN_LR_S2":       1e-8,

    "CAT_CHANNELS":  64,
    "CAT_BLOCKS":    5,
    "EVAL_PRED_IDX": 0,   # out_d1 = index 0 = full-res primary

    # ── Evaluation ─────────────────────────────────────────────────
    "THRESH":  0.5,             # binarisation threshold for predictions
    "NUM_VIS": 6,               # qualitative samples to visualise
}

# ── Derived constants (do NOT edit below this line) ───────────────
import numpy as _np; import tensorflow as _tf
_np.random.seed(CFG["SEED"]); _tf.random.set_seed(CFG["SEED"])

DATASET_ROOT  = Path(CFG["DATASET_ROOT"])
DS_WITH_SHIFT = DATASET_ROOT / CFG["DS_WITH_SHIFT"]
DS_WITHOUT_SHIFT = DATASET_ROOT / CFG["DS_WITHOUT_SHIFT"]
DS_REAL       = DATASET_ROOT / CFG["DS_REAL"]
CKPT_DIR      = Path(CFG["CKPT_DIR"]); CKPT_DIR.mkdir(parents=True, exist_ok=True)

IMG_H       = CFG["IMG_H"];  IMG_W      = CFG["IMG_W"]
IN_CHANNELS = CFG["IN_CHANNELS"]
INPUT_SHAPE = (IMG_H, IMG_W, IN_CHANNELS)
BATCH_SIZE  = CFG["BATCH_SIZE"]
THRESH      = CFG["THRESH"]
NUM_VIS     = CFG["NUM_VIS"]
AUTOTUNE    = _tf.data.AUTOTUNE
IMAGE_SUB   = CFG["IMAGE_SUB"];  CHANGE_SUB = CFG["CHANGE_SUB"]
MASK_SUB    = CFG["MASK_SUB"];   EXTS       = CFG["EXTS"]

# Per-stage checkpoint stems — used by the checkpoint manager
S1_BEST    = str(CKPT_DIR / "unet3p_s1_best.h5")
S1_HIST    = str(CKPT_DIR / "unet3p_s1_history.json")
S1_LOG     = str(CKPT_DIR / "unet3p_s1_log.csv")
S1_PERIOD  = str(CKPT_DIR / "unet3p_s1_ep{epoch:04d}.weights.h5")   # keras format-str

S2_BEST    = str(CKPT_DIR / "unet3p_s2_best.h5")
S2_HIST    = str(CKPT_DIR / "unet3p_s2_history.json")
S2_LOG     = str(CKPT_DIR / "unet3p_s2_log.csv")
S2_PERIOD  = str(CKPT_DIR / "unet3p_s2_ep{epoch:04d}.weights.h5")

CAT_CHANNELS  = CFG["CAT_CHANNELS"]
CAT_BLOCKS    = CFG["CAT_BLOCKS"]
UP_CHANNELS   = CAT_CHANNELS * CAT_BLOCKS
EVAL_PRED_IDX = CFG["EVAL_PRED_IDX"]

print("=" * 60)
print("CFG summary")
print(f"  Dataset root : {DATASET_ROOT}")
print(f"  Checkpoint   : {CKPT_DIR}")
print(f"  Stage 1      : {CFG['EPOCHS_S1']} epochs  LR={CFG['LR_S1']}")
print(f"  Stage 2      : {CFG['EPOCHS_S2']} epochs  LR={CFG['LR_S2']}")
print(f"  Batch size   : {BATCH_SIZE}")
print(f"  Ckpt freq    : every {CFG['CKPT_FREQ']} epochs + best")
print("=" * 60)


# ── Loss functions ────────────────────────────────────────────────────────────
def dice_coef(y_true, y_pred, smooth=1.0):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    yf = K.flatten(y_true); pf = K.flatten(y_pred)
    i  = K.sum(yf * pf)
    return (2.0 * i + smooth) / (K.sum(yf) + K.sum(pf) + smooth)

def dice_loss(y_true, y_pred):
    return 1.0 - dice_coef(y_true, y_pred)

def bce_dice_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    beta   = tf.reduce_mean(1.0 - y_true)
    bce    = K.binary_crossentropy(y_true, y_pred)
    w_bce  = K.mean(bce * beta * y_true + bce * (1.0 - beta) * (1.0 - y_true))
    return w_bce + 0.559 * dice_loss(y_true, y_pred)

CUSTOM_OBJECTS = {"bce_dice_loss": bce_dice_loss, "dice_coef": dice_coef}
print("Loss functions ready")


# ── Data pipeline ─────────────────────────────────────────────────────────────
def apply_clahe(img):
    """CLAHE. Handles both numpy arrays and EagerTensors from tf.py_function."""
    if hasattr(img, "numpy"):
        img = img.numpy()
    img = np.asarray(img, dtype=np.uint8)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2Lab)
    l, a, b = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_Lab2RGB).astype(np.uint8)


@tf.function
def tf_clahe(img):
    shape = img.shape
    [img] = tf.py_function(apply_clahe, [img], [tf.uint8])
    img.set_shape(shape)
    return img


def read_img_rgb(path):
    """Read as 3-ch RGB. Works for JPEG/PNG/BMP/TIFF."""
    raw = tf.io.read_file(path)
    return tf.image.decode_image(raw, channels=3, expand_animations=False)


def read_mask(path):
    """
    Read mask as single-channel for ANY image format.
    BMP only accepts channels in {0,3,4} — channels=1 crashes.
    Fix: read with channels=0 (auto, accepted by all formats), then
    dispatch with tf.cond (graph-safe; works at trace time):
      1-ch  → keep   |  3-ch → rgb_to_grayscale   |  4-ch → take first channel
    """
    raw = tf.io.read_file(path)
    img = tf.image.decode_image(raw, channels=0, expand_animations=False)
    n   = tf.shape(img)[2]
    img = tf.cond(
        tf.equal(n, 1),
        true_fn=lambda: img,
        false_fn=lambda: tf.cond(
            tf.equal(n, 3),
            true_fn=lambda: tf.image.rgb_to_grayscale(img),
            false_fn=lambda: img[..., :1]
        )
    )
    return img


def preprocess(a_p, b_p, m_p, augment=False):
    au = read_img_rgb(a_p)
    bu = read_img_rgb(b_p)
    mu = read_mask(m_p)            # guaranteed single-channel

    a = tf.cast(tf_clahe(au), tf.float32) / 255.0
    b = tf.cast(tf_clahe(bu), tf.float32) / 255.0
    m = tf.cast(mu, tf.float32)   / 255.0

    a = tf.image.resize(a, (IMG_H, IMG_W))
    b = tf.image.resize(b, (IMG_H, IMG_W))
    m = tf.image.resize(m, (IMG_H, IMG_W), method="nearest")

    # Binarise mask (handles JPEG lossy artifacts, lossless PNG/BMP, anti-aliased edges)
    m = tf.where(m >= THRESH, 1.0, 0.0)

    inp   = tf.concat([a, b], axis=-1)
    combo = tf.concat([inp, m], axis=-1)

    if augment:
        combo = tf.image.random_flip_left_right(combo)
        combo = tf.image.random_flip_up_down(combo)
        k     = tf.random.uniform([], 0, 4, dtype=tf.int32)
        combo = tf.image.rot90(combo, k=k)
        imgs  = combo[..., :IN_CHANNELS]
        msk   = combo[..., IN_CHANNELS:]
        imgs  = tf.image.random_brightness(imgs, 0.08)
        imgs  = tf.clip_by_value(imgs, 0.0, 1.0)   # brightness can push outside [0,1]
        combo = tf.concat([imgs, msk], axis=-1)

    inp = tf.clip_by_value(combo[..., :IN_CHANNELS], 0.0, 1.0)  # belt-and-suspenders
    msk = combo[..., IN_CHANNELS:]
    inp = tf.ensure_shape(inp, (IMG_H, IMG_W, IN_CHANNELS))
    msk = tf.ensure_shape(msk, (IMG_H, IMG_W, 1))
    return inp, msk


# ── File helpers ──────────────────────────────────────────────────────────────
def list_files(folder):
    p = Path(folder)
    return sorted(
        [f for f in p.iterdir() if f.is_file() and f.suffix.lower() in EXTS]
    ) if p.exists() else []


def pair_split(split_dir):
    af = list_files(Path(split_dir) / IMAGE_SUB)
    bf = list_files(Path(split_dir) / CHANGE_SUB)
    mf = list_files(Path(split_dir) / MASK_SUB)
    if not (af and bf and mf):
        return [], [], []
    bm = {f.stem: str(f) for f in bf}
    mm = {f.stem: str(f) for f in mf}
    pa, pb, pm = [], [], []
    for f in af:
        if f.stem in bm and f.stem in mm:
            pa.append(str(f)); pb.append(bm[f.stem]); pm.append(mm[f.stem])
    return pa, pb, pm


def gather_paths(base_dir):
    out = {}
    for split in ("train", "val", "test"):
        sp = Path(base_dir) / split
        out[split] = pair_split(sp) if sp.exists() else ([], [], [])
    return out


def combine_splits(*dicts):
    combined = {"train": ([], [], []), "val": ([], [], []), "test": ([], [], [])}
    for d in dicts:
        for split in combined:
            for i in range(3):
                combined[split][i].extend(d[split][i])
    return combined


def make_ds(a, b, m, shuffle=True, augment=False, outputs=1):
    if not a:
        return None
    ds = tf.data.Dataset.from_tensor_slices((a, b, m))
    if shuffle:
        ds = ds.shuffle(len(a), seed=CFG["SEED"])
    ds = ds.map(
        lambda x, y, z: preprocess(x, y, z, augment),
        num_parallel_calls=AUTOTUNE
    )
    if outputs > 1:
        ds = ds.map(
            lambda x, y: (x, tuple([y] * outputs)),
            num_parallel_calls=AUTOTUNE
        )
    return ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)


def morph_pp(mask, ks=(3, 3)):
    m = mask.squeeze().astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, ks)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,  k, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=1)
    return m


print("Pipeline ready")


\
# ── Checkpoint manager ────────────────────────────────────────────────────────
def _epoch_from_periodic(path):
    """Extract epoch number from a periodic checkpoint filename.
    Expects the pattern  *_s{stage}_ep{NNNN}.weights.h5
    Returns -1 if not parseable.
    """
    m = re.search(r"_ep(\d{4})\.weights\.h5$", Path(path).name)
    return int(m.group(1)) if m else -1


def find_best_resume(stage, best_path, period_glob):
    """
    Scan all available checkpoints for a stage and return
    (checkpoint_path, start_epoch) for the most advanced one.

    Priority:
      1. Periodic checkpoint with the highest epoch number
         (most training captured, even if not the best val_loss)
      2. Best checkpoint (may be from an earlier epoch)
      3. None  → fresh start

    We prefer the periodic checkpoint because it always reflects the
    latest training state; the 'best' checkpoint may be many epochs behind
    if the model was still improving but the session dropped.
    """
    candidates = []

    # Collect periodic checkpoints
    for p in glob.glob(period_glob):
        ep = _epoch_from_periodic(p)
        if ep > 0:
            candidates.append((ep, p, "periodic"))

    # Best checkpoint — read epoch count from history
    if Path(best_path).exists():
        hist_path = best_path.replace("_best.h5", "_history.json")
        ep_best = 0
        if Path(hist_path).exists():
            try:
                with open(hist_path) as fh:
                    h = json.load(fh)
                ep_best = len(h.get("loss", []))
            except Exception:
                pass
        candidates.append((ep_best, best_path, "best"))

    if not candidates:
        return None, 0

    candidates.sort(key=lambda x: x[0], reverse=True)
    ep, path, kind = candidates[0]
    return path, ep


def print_checkpoint_inventory(stage, best_path, period_glob):
    """Print a table of all available checkpoints for a stage."""
    print(f"\n  Checkpoint inventory — Stage {stage}")
    print(f"  {'File':<55} {'Epoch':>6}  {'Type'}")
    print("  " + "-" * 72)

    rows = []
    for p in glob.glob(period_glob):
        ep = _epoch_from_periodic(p)
        if ep > 0:
            rows.append((ep, Path(p).name, "periodic"))
    if Path(best_path).exists():
        hist = best_path.replace("_best.h5", "_history.json")
        ep_b = 0
        if Path(hist).exists():
            try:
                with open(hist) as fh:
                    ep_b = len(json.load(fh).get("loss", []))
            except Exception:
                pass
        rows.append((ep_b, Path(best_path).name, "best"))

    if not rows:
        print("  (none found)")
    else:
        for ep, name, kind in sorted(rows, key=lambda x: x[0], reverse=True):
            print(f"  {name:<55} {ep:>6}  {kind}")
    print()


print("Checkpoint manager ready")


# ── Smoke Test 1 — Dataset structure ─────────────────────────────────────────
def _smoke_dataset(name, base_dir):
    errors = []
    base = Path(base_dir)
    if not base.exists():
        return [f"[{name}] Root not found: {base}"]
    for split in ("train", "val", "test"):
        sp = base / split
        if not sp.exists():
            errors.append(f"[{name}/{split}] Missing split folder")
            continue
        for sub in (IMAGE_SUB, CHANGE_SUB, MASK_SUB):
            if not (sp / sub).exists():
                errors.append(f"[{name}/{split}] Missing subfolder: {sub}")
        af = list_files(sp / IMAGE_SUB)
        bf = list_files(sp / CHANGE_SUB)
        mf = list_files(sp / MASK_SUB)
        if not af:
            errors.append(f"[{name}/{split}/A] No files")
        if len(af) != len(bf):
            errors.append(f"[{name}/{split}] A({len(af)}) vs B({len(bf)}) mismatch")
        if len(af) != len(mf):
            errors.append(f"[{name}/{split}] A({len(af)}) vs OUT({len(mf)}) mismatch")
        pa, _, _ = pair_split(sp)
        if af and len(pa) < len(af) * 0.9:
            errors.append(f"[{name}/{split}] Only {len(pa)}/{len(af)} files paired")
    return errors


print("=" * 60)
print("SMOKE TEST 1 — Dataset Structure")
print("=" * 60)

_all_errors = []
_summary = {}
for _ds_name, _ds_path in [
    ("with_shift",    DS_WITH_SHIFT),
    ("without_shift", DS_WITHOUT_SHIFT),
    ("Real/subset",   DS_REAL),
]:
    _errs = _smoke_dataset(_ds_name, _ds_path)
    _all_errors.extend(_errs)
    _summary[_ds_name] = {s: len(pair_split(Path(_ds_path) / s)[0])
                          for s in ("train", "val", "test")}

print(f"\n  {'Dataset':<22} {'train':>8} {'val':>8} {'test':>8}")
print("  " + "-" * 50)
for _n, _r in _summary.items():
    print(f"  {_n:<22} {_r['train']:>8} {_r['val']:>8} {_r['test']:>8}")
print()
if _all_errors:
    print("SMOKE TEST 1 FAILED:")
    for _e in _all_errors:
        print(f"  * {_e}")
    raise RuntimeError(f"Smoke 1 failed ({len(_all_errors)} issues)")
print("SMOKE TEST 1 PASSED")


# ── UNet 3+ architecture ──────────────────────────────────────────────────────
from tensorflow.keras.layers import UpSampling2D
def _enc3(x, f, drop=0.0):
    x=Conv2D(f,3,padding="same",use_bias=False)(x); x=BatchNormalization()(x); x=Activation("relu")(x)
    x=Conv2D(f,3,padding="same",use_bias=False)(x); x=BatchNormalization()(x); x=Activation("relu")(x)
    if drop>0: x=Dropout(drop)(x)
    return x
def _rch(x):
    x=Conv2D(CAT_CHANNELS,3,padding="same",use_bias=False)(x)
    x=BatchNormalization()(x); return Activation("relu")(x)
def _agg(x):
    x=Conv2D(UP_CHANNELS,3,padding="same",use_bias=False)(x)
    x=BatchNormalization()(x); return Activation("relu")(x)
def build_model(input_shape):
    inp=Input(shape=input_shape); f=[64,128,256,512,1024]
    e1=_enc3(inp,f[0]); e2=_enc3(MaxPooling2D(2)(e1),f[1])
    e3=_enc3(MaxPooling2D(2)(e2),f[2]); e4=_enc3(MaxPooling2D(2)(e3),f[3],drop=0.3)
    e5=_enc3(MaxPooling2D(2)(e4),f[4],drop=0.5)
    UP=lambda x,s: UpSampling2D(s,interpolation="bilinear")(x)
    d4=_agg(concatenate([_rch(MaxPooling2D(8)(e1)),_rch(MaxPooling2D(4)(e2)),
        _rch(MaxPooling2D(2)(e3)),_rch(e4),_rch(UP(e5,2))]))
    d3=_agg(concatenate([_rch(MaxPooling2D(4)(e1)),_rch(MaxPooling2D(2)(e2)),
        _rch(e3),_rch(UP(d4,2)),_rch(UP(e5,4))]))
    d2=_agg(concatenate([_rch(MaxPooling2D(2)(e1)),_rch(e2),
        _rch(UP(d3,2)),_rch(UP(d4,4)),_rch(UP(e5,8))]))
    d1=_agg(concatenate([_rch(e1),_rch(UP(d2,2)),_rch(UP(d3,4)),
        _rch(UP(d4,8)),_rch(UP(e5,16))]))
    def _side(x, sc, nm):
        x=Conv2D(1,3,padding="same")(x)
        if sc>1: x=UP(x,sc)
        return Activation("sigmoid",name=nm)(x)
    return Model(inp,[_side(d1,1,"out_d1"),_side(d2,2,"out_d2"),
                      _side(d3,4,"out_d3"),_side(d4,8,"out_d4")],name="UNet3Plus")
try:
    model = build_model(INPUT_SHAPE)
    model.summary()
    print(f"UNet3+  params: {model.count_params():,}  primary: out_d1 (index 0)")
except Exception as exc:
    traceback.print_exc(); raise


# ── Smoke Test 2 — Model forward pass ────────────────────────────────────────
print("=" * 60)
print("SMOKE TEST 2 — Model Forward Pass")
print("=" * 60)
try:
    _dx    = np.random.rand(2, IMG_H, IMG_W, IN_CHANNELS).astype(np.float32)
    _dy    = model(_dx, training=False)
    _prim  = _dy[-1] if isinstance(_dy, (list, tuple)) else _dy
    assert tuple(_prim.shape) == (2, IMG_H, IMG_W, 1),         f"Bad output shape {tuple(_prim.shape)}"
    _mn, _mx = float(_prim.numpy().min()), float(_prim.numpy().max())
    assert 0.0 <= _mn and _mx <= 1.0, f"Output [{_mn:.4f},{_mx:.4f}] not in [0,1]"
    _dm  = (_dx[..., :1] > 0.5).astype(np.float32)
    _lv  = float(bce_dice_loss(_dm, _prim.numpy()))
    assert np.isfinite(_lv), f"Non-finite loss: {_lv}"
    print(f"  shape={tuple(_prim.shape)}  range=[{_mn:.4f},{_mx:.4f}]  loss={_lv:.4f}")
    print("SMOKE TEST 2 PASSED")
except Exception as _exc:
    print(f"SMOKE TEST 2 FAILED: {_exc}"); traceback.print_exc(); raise
finally:
    del _dx, _dm


# ── Stage 1 data ──────────────────────────────────────────────────────────────
try:
    _s1w = gather_paths(DS_WITH_SHIFT)
    _s1o = gather_paths(DS_WITHOUT_SHIFT)
    _s1a = combine_splits(_s1w, _s1o)
    tr_a, tr_b, tr_m = _s1a["train"]
    va_a, va_b, va_m = _s1a["val"]
    te_a, te_b, te_m = _s1a["test"]
    print(f"  with_shift   : train={len(_s1w['train'][0])} val={len(_s1w['val'][0])} test={len(_s1w['test'][0])}")
    print(f"  without_shift: train={len(_s1o['train'][0])} val={len(_s1o['val'][0])} test={len(_s1o['test'][0])}")
    print(f"  COMBINED     : train={len(tr_a)} val={len(va_a)} test={len(te_a)}")
    if not tr_a:
        raise RuntimeError("Stage 1 train set empty")
    N_OUT = 4   # out_d1, out_d2, out_d3, out_d4
    s1_train_ds = make_ds(tr_a, tr_b, tr_m, shuffle=True,  augment=True,  outputs=N_OUT)
    s1_val_ds   = make_ds(va_a, va_b, va_m, shuffle=False, augment=False, outputs=N_OUT)
    print(f"  Stage 1 datasets ready  |  outputs={N_OUT}")
except Exception as exc:
    traceback.print_exc(); raise


# ── _check_batch (used by Smoke Tests 3 and 5) ───────────────────────────────
def _check_batch(ds, name):
    """Pull one real batch; verify shapes, dtype, value range, mask binarisation."""
    try:
        xb, yb = next(iter(ds))
    except StopIteration:
        return [f"[{name}] dataset is empty"]
    except Exception as exc:
        return [f"[{name}] batch pull error: {exc}\n{traceback.format_exc()}"]

    if isinstance(yb, (tuple, list)):   # multi-output: unwrap
        yb = yb[0]

    errs = []
    if xb.shape[1:] != (IMG_H, IMG_W, IN_CHANNELS):
        errs.append(f"[{name}] X shape {xb.shape[1:]} != ({IMG_H},{IMG_W},{IN_CHANNELS})")
    if yb.shape[1:] != (IMG_H, IMG_W, 1):
        errs.append(f"[{name}] Y shape {yb.shape[1:]} != ({IMG_H},{IMG_W},1)")
    xn = xb.numpy(); yn = yb.numpy()
    if xn.dtype != np.float32:
        errs.append(f"[{name}] X dtype {xn.dtype}")
    if xn.min() < -1e-4 or xn.max() > 1.0 + 1e-4:
        errs.append(f"[{name}] X range [{xn.min():.5f},{xn.max():.5f}]")
    if yn.min() < -1e-4 or yn.max() > 1.0 + 1e-4:
        errs.append(f"[{name}] Y range [{yn.min():.5f},{yn.max():.5f}]")
    uniq = np.unique(yn)
    if not np.all(np.isin(uniq, [0.0, 1.0])):
        errs.append(f"[{name}] mask not binary — unique values: {uniq[:8]}")
    if not np.all(np.isfinite(xn)):
        errs.append(f"[{name}] X has NaN/Inf")
    if not np.all(np.isfinite(yn)):
        errs.append(f"[{name}] Y has NaN/Inf")

    if not errs:
        fig, axs = plt.subplots(1, 3, figsize=(12, 4))
        fig.suptitle(f"Batch sample — {name}", fontweight="bold")
        axs[0].imshow(xn[0, ..., :3]); axs[0].set_title("A (CLAHE)"); axs[0].axis("off")
        axs[1].imshow(xn[0, ..., 3:]); axs[1].set_title("B (CLAHE)"); axs[1].axis("off")
        axs[2].imshow(yn[0, ..., 0], cmap="gray"); axs[2].set_title("Mask"); axs[2].axis("off")
        plt.tight_layout()
        plt.savefig(f"smoke_batch_{name.replace('/','_').replace(' ','_')}.png", dpi=100)
        plt.close(fig)
    return errs


# ── Smoke Test 3 — Stage 1 batches ───────────────────────────────────────────
print("=" * 60)
print("SMOKE TEST 3 — Stage 1 Batch Check")
print("=" * 60)
_errs3 = []
for _ds_obj, _ds_lbl in [(s1_train_ds, "s1_train"), (s1_val_ds, "s1_val")]:
    if _ds_obj is None:
        print(f"  WARNING  {_ds_lbl} is None — skipping"); continue
    _e = _check_batch(_ds_obj, _ds_lbl)
    _errs3.extend(_e)
    print(f"  {'OK' if not _e else 'FAIL'}  {_ds_lbl}: {len(_e)} issue(s)")
    for _m in _e: print(f"       * {_m}")
if _errs3:
    raise RuntimeError(f"SMOKE TEST 3 FAILED ({len(_errs3)} issues)")
print("SMOKE TEST 3 PASSED")


# ── Stage 1 training ───────────────────────────────────────────────────────
print("=" * 60)
print("STAGE 1 — Synthetic Pre-training (UNet 3+)")
print("=" * 60)

print_checkpoint_inventory(1, S1_BEST, str(CKPT_DIR / "unet3p_s1_ep*.weights.h5"))
_resume_ckpt, _resume_ep = find_best_resume(1, S1_BEST, str(CKPT_DIR / "unet3p_s1_ep*.weights.h5"))

if _resume_ckpt:
    print(f"  Resuming from: {_resume_ckpt}  (epoch {_resume_ep})")
    try:
        model = keras.models.load_model(_resume_ckpt,
            custom_objects=CUSTOM_OBJECTS, compile=False)
        
        s1_initial_epoch = _resume_ep
    except Exception as _exc:
        print(f"  WARNING  Cannot load checkpoint ({_exc}) — starting fresh")
        model = build_model(INPUT_SHAPE)
        s1_initial_epoch = 0
else:
    model = build_model(INPUT_SHAPE)
    s1_initial_epoch = 0

model.compile(optimizer=Adam(CFG["LR_S1"]),
    loss=[bce_dice_loss]*4,
    loss_weights=[1.3, 1.0, 1.0, 1.0],
    metrics=["accuracy"]*4)
_s1_monitor = "val_out_d1_loss" if s1_val_ds else "out_d1_loss"
_s1_cbs = [
    keras.callbacks.ModelCheckpoint(
        S1_BEST, save_best_only=True,
        monitor=_s1_monitor, mode="min", verbose=1),
    # Periodic checkpoint: save weights every CFG["CKPT_FREQ"] epochs
    keras.callbacks.LambdaCallback(
        on_epoch_end=lambda epoch, logs: (
            model.save_weights(
                S1_PERIOD.format(epoch=epoch + 1))
            if (epoch + 1) % CFG["CKPT_FREQ"] == 0 else None
        )
    ),
    keras.callbacks.EarlyStopping(
        patience=CFG["ES_PATIENCE_S1"], restore_best_weights=True,
        monitor=_s1_monitor, mode="min", verbose=1),
    keras.callbacks.ReduceLROnPlateau(
        monitor=_s1_monitor, factor=CFG["RLR_FACTOR"],
        patience=CFG["RLR_PATIENCE_S1"], min_lr=CFG["MIN_LR_S1"], verbose=1),
    keras.callbacks.CSVLogger(S1_LOG, append=True),
]
try:
    if s1_initial_epoch >= CFG["EPOCHS_S1"]:
        print(f"  Stage 1 already done ({s1_initial_epoch} epochs). Skipping.")
    else:
        _s1_h = model.fit(
            s1_train_ds, validation_data=s1_val_ds,
            epochs=CFG["EPOCHS_S1"], initial_epoch=s1_initial_epoch,
            callbacks=_s1_cbs, verbose=1)
        _s1_new = _s1_h.history
        if Path(S1_HIST).exists():
            with open(S1_HIST) as _fh: _old = json.load(_fh)
            for _k in _s1_new: _old.setdefault(_k,[]).extend(_s1_new[_k])
            _s1_new = _old
        with open(S1_HIST,"w") as _fh: json.dump(_s1_new,_fh)
        print("Stage 1 complete — history saved")
except KeyboardInterrupt:
    print("Stage 1 interrupted. Checkpoints saved."); raise
except Exception as _exc:
    print(f"Stage 1 error: {_exc}"); traceback.print_exc(); raise


# ── History plot — Stage 1 ─────────────────────────────────────────────────
try:
    with open(S1_HIST) as _fh: _hist = json.load(_fh)
    _lk  = next((k for k in _hist if "out_d1_loss" in k and "val" not in k), "loss")
    _vlk = ("val_" + _lk) if ("val_" + _lk) in _hist else None
    _ak  = next((k for k in _hist if "out_d1" in k and "accuracy" in k and "val" not in k), None)
    _vak = ("val_" + _ak) if (_ak and "val_" + _ak in _hist) else None
    _ep  = range(1, len(_hist[_lk]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle("Stage 1 — Synthetic Pre-training (UNet 3+)", fontsize=14, fontweight="bold")
    ax1.plot(_ep, _hist[_lk], "b-", lw=2, label="Train Loss")
    if _vlk: ax1.plot(_ep, _hist[_vlk], "r-", lw=2, label="Val Loss")
    ax1.set_title("Loss"); ax1.set_xlabel("Epoch"); ax1.legend(); ax1.grid(True, alpha=0.3)
    if _ak:
        ax2.plot(_ep, _hist[_ak], "b-", lw=2, label="Train Acc")
        if _vak: ax2.plot(_ep, _hist[_vak], "r-", lw=2, label="Val Acc")
    ax2.set_title("Accuracy"); ax2.set_xlabel("Epoch"); ax2.legend(); ax2.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig("stage1_history.png", dpi=150); plt.close(fig)
    print("Stage 1 history -> stage1_history.png")
except FileNotFoundError:
    print("WARNING  Stage 1 history file not found — skipping plot")
except KeyError as _ke:
    print(f"WARNING  History key not found: {{_ke}}")


# ── Smoke Test 4 — Post Stage-1 sanity ───────────────────────────────────────
print("=" * 60)
print("SMOKE TEST 4 — Post Stage-1 Sanity (UNet 3+)")
print("=" * 60)
_s4m = None
try:
    assert Path(S1_BEST).exists(), f"Stage 1 best ckpt missing: {{S1_BEST}}"
    _s4m = keras.models.load_model(S1_BEST, custom_objects=CUSTOM_OBJECTS, compile=False)
    _s4a = (va_a or te_a)[:30]; _s4b = (va_b or te_b)[:30]; _s4mk = (va_m or te_m)[:30]
    if not _s4a:
        print("  WARNING  No val/test files — skipping metric check")
    else:
        _Xs, _Ys = [], []
        for _ap, _bp, _mp in zip(_s4a, _s4b, _s4mk):
            _a = np.clip(apply_clahe(img_to_array(load_img(
                _ap, target_size=(IMG_H, IMG_W))).astype(np.uint8)
                ).astype(np.float32) / 255.0, 0.0, 1.0)
            _b = np.clip(apply_clahe(img_to_array(load_img(
                _bp, target_size=(IMG_H, IMG_W))).astype(np.uint8)
                ).astype(np.float32) / 255.0, 0.0, 1.0)
            _msk = img_to_array(load_img(_mp, color_mode="grayscale",
                                         target_size=(IMG_H, IMG_W)))
            _Xs.append(np.concatenate([_a, _b], axis=-1))
            _Ys.append(np.where(_msk.astype(np.float32) / 255.0 >= THRESH, 1.0, 0.0))
        _Xs = np.array(_Xs); _Ys = np.array(_Ys)
        _preds = _s4m.predict(_Xs, batch_size=BATCH_SIZE, verbose=0)
        if isinstance(_preds, (list, tuple)): _preds = _preds[EVAL_PRED_IDX]
        _pb = (_preds >= THRESH).astype(np.uint8)
        _f1 = float(f1_score(_Ys.flatten(), _pb.flatten(), zero_division=0))
        _iou = (np.sum((_Ys.flatten()==1)&(_pb.flatten()==1))
                / (np.sum((_Ys.flatten()==1)|(_pb.flatten()==1)) + 1e-7))
        print(f"  n={len(_Xs)}  F1={_f1:.4f}  IoU={_iou:.4f}")
        if _f1 < 0.01:
            print("  WARNING  F1 < 0.01 — model may not have converged")
        else:
            print("  Model learned a meaningful signal")
    print("SMOKE TEST 4 PASSED")
except AssertionError as _ae:
    print(f"SMOKE TEST 4 FAILED: {{_ae}}"); raise
except Exception as _exc:
    print(f"SMOKE TEST 4 ERROR: {{_exc}}"); traceback.print_exc(); raise
finally:
    if _s4m is not None: del _s4m


# ── Stage 2 data ──────────────────────────────────────────────────────────────
try:
    _s2 = gather_paths(DS_REAL)
    s2_tr_a, s2_tr_b, s2_tr_m = _s2["train"]
    s2_va_a, s2_va_b, s2_va_m = _s2["val"]
    s2_te_a, s2_te_b, s2_te_m = _s2["test"]
    print(f"  Real/subset: train={len(s2_tr_a)} val={len(s2_va_a)} test={len(s2_te_a)}")
    if not s2_tr_a:
        raise RuntimeError("Stage 2 train set empty")
    N_OUT = 4
    s2_train_ds = make_ds(s2_tr_a, s2_tr_b, s2_tr_m, shuffle=True,  augment=True,  outputs=N_OUT)
    s2_val_ds   = make_ds(s2_va_a, s2_va_b, s2_va_m, shuffle=False, augment=False, outputs=N_OUT)
    print(f"  Stage 2 datasets ready  |  outputs={N_OUT}")
except Exception as exc:
    traceback.print_exc(); raise


# ── Smoke Test 5 — Stage 2 batches ───────────────────────────────────────────
print("=" * 60)
print("SMOKE TEST 5 — Stage 2 Batch Check")
print("=" * 60)
_errs5 = []
for _ds_obj, _ds_lbl in [(s2_train_ds, "s2_train"), (s2_val_ds, "s2_val")]:
    if _ds_obj is None:
        print(f"  WARNING  {_ds_lbl} is None — skipping"); continue
    _e = _check_batch(_ds_obj, _ds_lbl)
    _errs5.extend(_e)
    print(f"  {'OK' if not _e else 'FAIL'}  {_ds_lbl}: {len(_e)} issue(s)")
    for _m in _e: print(f"       * {_m}")
if _errs5:
    raise RuntimeError(f"SMOKE TEST 5 FAILED ({len(_errs5)} issues)")
print("SMOKE TEST 5 PASSED")


# ── Stage 2 training ───────────────────────────────────────────────────────
print("=" * 60)
print("STAGE 2 — Real Data Fine-tuning (UNet 3+)")
print("=" * 60)

print_checkpoint_inventory(2, S2_BEST, str(CKPT_DIR / "unet3p_s2_ep*.weights.h5"))
_resume_ckpt, _resume_ep = find_best_resume(2, S2_BEST, str(CKPT_DIR / "unet3p_s2_ep*.weights.h5"))

if _resume_ckpt:
    print(f"  Resuming from: {_resume_ckpt}  (epoch {_resume_ep})")
    try:
        model = keras.models.load_model(_resume_ckpt,
            custom_objects=CUSTOM_OBJECTS, compile=False)
        
        s2_initial_epoch = _resume_ep
    except Exception as _exc:
        print(f"  WARNING  Cannot load checkpoint ({_exc}) — starting fresh")
        model = build_model(INPUT_SHAPE)
        s2_initial_epoch = 0
else:
    if Path(S1_BEST).exists():
        print(f"  Loading Stage 1 weights: {S1_BEST}")
        model = keras.models.load_model(S1_BEST,
            custom_objects=CUSTOM_OBJECTS, compile=False)
    else:
        raise FileNotFoundError(
            f"No Stage 1 checkpoint at {S1_BEST}. Run Stage 1 first.")
    s2_initial_epoch = 0

model.compile(optimizer=Adam(CFG["LR_S2"]),
    loss=[bce_dice_loss]*4,
    loss_weights=[1.3, 1.0, 1.0, 1.0],
    metrics=["accuracy"]*4)
_s2_monitor = "val_out_d1_loss" if s2_val_ds else "out_d1_loss"
_s2_cbs = [
    keras.callbacks.ModelCheckpoint(
        S2_BEST, save_best_only=True,
        monitor=_s2_monitor, mode="min", verbose=1),
    # Periodic checkpoint: save weights every CFG["CKPT_FREQ"] epochs
    keras.callbacks.LambdaCallback(
        on_epoch_end=lambda epoch, logs: (
            model.save_weights(
                S2_PERIOD.format(epoch=epoch + 1))
            if (epoch + 1) % CFG["CKPT_FREQ"] == 0 else None
        )
    ),
    keras.callbacks.EarlyStopping(
        patience=CFG["ES_PATIENCE_S2"], restore_best_weights=True,
        monitor=_s2_monitor, mode="min", verbose=1),
    keras.callbacks.ReduceLROnPlateau(
        monitor=_s2_monitor, factor=CFG["RLR_FACTOR"],
        patience=CFG["RLR_PATIENCE_S2"], min_lr=CFG["MIN_LR_S2"], verbose=1),
    keras.callbacks.CSVLogger(S2_LOG, append=True),
]
try:
    if s2_initial_epoch >= CFG["EPOCHS_S2"]:
        print(f"  Stage 2 already done ({s2_initial_epoch} epochs). Skipping.")
    else:
        _s2_h = model.fit(
            s2_train_ds, validation_data=s2_val_ds,
            epochs=CFG["EPOCHS_S2"], initial_epoch=s2_initial_epoch,
            callbacks=_s2_cbs, verbose=1)
        _s2_new = _s2_h.history
        if Path(S2_HIST).exists():
            with open(S2_HIST) as _fh: _old = json.load(_fh)
            for _k in _s2_new: _old.setdefault(_k,[]).extend(_s2_new[_k])
            _s2_new = _old
        with open(S2_HIST,"w") as _fh: json.dump(_s2_new,_fh)
        print("Stage 2 complete — history saved")
except KeyboardInterrupt:
    print("Stage 2 interrupted. Checkpoints saved."); raise
except Exception as _exc:
    print(f"Stage 2 error: {_exc}"); traceback.print_exc(); raise


# ── History plot — Stage 2 ─────────────────────────────────────────────────
try:
    with open(S2_HIST) as _fh: _hist = json.load(_fh)
    _lk  = next((k for k in _hist if "out_d1_loss" in k and "val" not in k), "loss")
    _vlk = ("val_" + _lk) if ("val_" + _lk) in _hist else None
    _ak  = next((k for k in _hist if "out_d1" in k and "accuracy" in k and "val" not in k), None)
    _vak = ("val_" + _ak) if (_ak and "val_" + _ak in _hist) else None
    _ep  = range(1, len(_hist[_lk]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle("Stage 2 — Real Data Fine-tuning (UNet 3+)", fontsize=14, fontweight="bold")
    ax1.plot(_ep, _hist[_lk], "b-", lw=2, label="Train Loss")
    if _vlk: ax1.plot(_ep, _hist[_vlk], "r-", lw=2, label="Val Loss")
    ax1.set_title("Loss"); ax1.set_xlabel("Epoch"); ax1.legend(); ax1.grid(True, alpha=0.3)
    if _ak:
        ax2.plot(_ep, _hist[_ak], "b-", lw=2, label="Train Acc")
        if _vak: ax2.plot(_ep, _hist[_vak], "r-", lw=2, label="Val Acc")
    ax2.set_title("Accuracy"); ax2.set_xlabel("Epoch"); ax2.legend(); ax2.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig("stage2_history.png", dpi=150); plt.close(fig)
    print("Stage 2 history -> stage2_history.png")
except FileNotFoundError:
    print("WARNING  Stage 2 history file not found — skipping plot")
except KeyError as _ke:
    print(f"WARNING  History key not found: {{_ke}}")


# ── Combined training curve ───────────────────────────────────────────────────
try:
    with open(S1_HIST) as _fh: _h1 = json.load(_fh)
    with open(S2_HIST) as _fh: _h2 = json.load(_fh)
    _lk1 = next((k for k in _h1 if "out_d1_loss" in k and "val" not in k), "loss"); _vlk1 = ("val_"+_lk1) if ("val_"+_lk1) in _h1 else None
    _lk2 = next((k for k in _h2 if "out_d1_loss" in k and "val" not in k), "loss"); _vlk2 = ("val_"+_lk2) if ("val_"+_lk2) in _h2 else None
    _n1  = len(_h1[_lk1])
    _ep1 = list(range(1, _n1+1)); _ep2 = list(range(_n1+1, _n1+len(_h2[_lk2])+1))
    fig, ax = plt.subplots(figsize=(18, 5))
    ax.plot(_ep1, _h1[_lk1], "b-",  lw=2, label="Stage 1 Train")
    if _vlk1: ax.plot(_ep1, _h1[_vlk1], "b--", lw=1.5, alpha=0.6, label="Stage 1 Val")
    ax.plot(_ep2, _h2[_lk2], "r-",  lw=2, label="Stage 2 Train")
    if _vlk2: ax.plot(_ep2, _h2[_vlk2], "r--", lw=1.5, alpha=0.6, label="Stage 2 Val")
    ax.axvline(_n1+0.5, color="gray", ls=":", lw=2.5,
               label=f"Stage boundary (ep {{_n1}})")
    ax.set_title("Full Training Curve — Stage 1 + Stage 2  (UNet 3+)",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig("combined_history.png", dpi=150); plt.close(fig)
    print("Combined history -> combined_history.png")
except FileNotFoundError as _fe:
    print(f"WARNING  Cannot plot combined history: {{_fe}}")
except KeyError as _ke:
    print(f"WARNING  History key not found: {{_ke}}")


# ── Final evaluation ──────────────────────────────────────────────────────────
print("=" * 60)
print("FINAL EVALUATION — Stage 2 Best Model (UNet 3+)")
print("=" * 60)
_evm = None
try:
    assert Path(S2_BEST).exists(), f"Stage 2 best ckpt missing: {{S2_BEST}}"
    _evm = keras.models.load_model(S2_BEST, custom_objects=CUSTOM_OBJECTS, compile=False)
    print("Stage 2 best model loaded")
    eval_a = s2_te_a if s2_te_a else s2_va_a
    eval_b = s2_te_b if s2_te_b else s2_va_b
    eval_m = s2_te_m if s2_te_m else s2_va_m
    print(f"  Split: {{'test' if s2_te_a else 'val'}}  |  n={len(eval_a)}")
    print(f"  Primary output: out_d1 (index 0, 256x256 full-res, best boundary quality)")
    if not eval_a:
        raise RuntimeError("No evaluation samples found")
    X_ev, Y_ev = [], []
    for _ap, _bp, _mp in zip(eval_a, eval_b, eval_m):
        _a = np.clip(apply_clahe(img_to_array(load_img(
            _ap, target_size=(IMG_H,IMG_W))).astype(np.uint8)
            ).astype(np.float32)/255.0, 0.0, 1.0)
        _b = np.clip(apply_clahe(img_to_array(load_img(
            _bp, target_size=(IMG_H,IMG_W))).astype(np.uint8)
            ).astype(np.float32)/255.0, 0.0, 1.0)
        _msk = img_to_array(load_img(_mp, color_mode="grayscale",
                                     target_size=(IMG_H,IMG_W)))
        X_ev.append(np.concatenate([_a, _b], axis=-1))
        Y_ev.append(np.where(_msk.astype(np.float32)/255.0 >= THRESH, 1.0, 0.0))
    X_ev = np.array(X_ev); Y_ev = np.array(Y_ev)
    preds = _evm.predict(X_ev, batch_size=BATCH_SIZE, verbose=1)
    _all_preds = preds if isinstance(preds, (list, tuple)) else [preds]
    preds = _all_preds[EVAL_PRED_IDX]   # out_d1 (full-res)
    pb = (preds >= THRESH).astype(np.uint8)
    pp = np.array([morph_pp(p) for p in pb])
    def _metrics(gt, pr):
        ft=gt.flatten(); fp=pr.flatten()
        return {{"Accuracy":accuracy_score(ft,fp),
                "Precision":precision_score(ft,fp,zero_division=0),
                "Recall":recall_score(ft,fp,zero_division=0),
                "F1-Score":f1_score(ft,fp,zero_division=0),
                "IoU":np.sum((ft==1)&(fp==1))/(np.sum((ft==1)|(fp==1))+1e-7)}}
    raw_m = _metrics(Y_ev, pb); pp_m = _metrics(Y_ev, pp)
    print("\n--- Raw ---")
    for _k,_v in raw_m.items(): print(f"  {{_k:12s}}: {{_v:.4f}}")
    print("\n--- Post-Processed ---")
    for _k,_v in pp_m.items():  print(f"  {{_k:12s}}: {{_v:.4f}}")
    
    # Cross-scale IoU (UNet 3+ specific)
    _cs_labels = ["d1 (256x256)", "d2 (->256)", "d3 (->256)", "d4 (->256)"]
    print("\n--- Cross-scale IoU ---")
    for _ci, (_pred_i, _lbl) in enumerate(zip(_all_preds, _cs_labels)):
        _pb_i = (np.asarray(_pred_i) >= THRESH).astype(np.uint8)
        _iou_cs = (np.sum((Y_ev.flatten()==1)&(_pb_i.flatten()==1))
                   / (np.sum((Y_ev.flatten()==1)|(_pb_i.flatten()==1))+1e-7))
        print(f"  {_lbl}: IoU = {_iou_cs:.4f}")

except AssertionError as _ae:
    print(f"Eval pre-check failed: {{_ae}}"); raise
except Exception as _exc:
    print(f"Eval error: {{_exc}}"); traceback.print_exc(); raise
finally:
    if _evm is not None: del _evm


# ── Metrics chart ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 6))
_nm = list(raw_m.keys()); _x = np.arange(len(_nm)); _w = 0.35
_b1 = ax.bar(_x-_w/2, list(raw_m.values()), _w, label="Raw",
             color="steelblue", edgecolor="navy")
_b2 = ax.bar(_x+_w/2, list(pp_m.values()),  _w, label="Post-Processed",
             color="tomato", edgecolor="darkred")
ax.set_xticks(_x); ax.set_xticklabels(_nm, fontsize=11)
ax.set_ylim(0, 1.1); ax.set_ylabel("Score", fontsize=12)
ax.set_title("Final Metrics — Stage 2 Best", fontsize=14, fontweight="bold")
ax.legend(fontsize=11); ax.grid(True, alpha=0.3, axis="y")
ax.bar_label(_b1, fmt="%.3f", padding=3, fontsize=9)
ax.bar_label(_b2, fmt="%.3f", padding=3, fontsize=9)
plt.tight_layout(); plt.savefig("final_metrics.png", dpi=150); plt.close(fig)
print("Metrics chart -> final_metrics.png")


# ── Per-sample statistics ─────────────────────────────────────────────────────
_accs, _f1s, _ious = [], [], []
for _i in range(len(Y_ev)):
    _gt=Y_ev[_i].flatten(); _pr=pp[_i].flatten()
    _accs.append(accuracy_score(_gt,_pr))
    _f1s.append(f1_score(_gt,_pr,zero_division=0))
    _ious.append(np.sum((_gt==1)&(_pr==1))/(np.sum((_gt==1)|(_pr==1))+1e-7))
_accs=np.array(_accs); _f1s=np.array(_f1s); _ious=np.array(_ious)
for _nm,_arr in [("Accuracy",_accs),("F1",_f1s),("IoU",_ious)]:
    print(f"{_nm:10s}  mean={_arr.mean():.4f}  std={_arr.std():.4f}"
          f"  min={_arr.min():.4f}  max={_arr.max():.4f}")
fig, axes = plt.subplots(1, 3, figsize=(18,5))
fig.suptitle("Per-Sample Distributions", fontweight="bold")
for _ax,_arr,_nm,_c in zip(axes,[_accs,_f1s,_ious],
    ["Accuracy","F1-Score","IoU"],["steelblue","tomato","seagreen"]):
    _ax.hist(_arr, bins=20, color=_c, edgecolor="black")
    _ax.axvline(_arr.mean(), color="red", ls="--", lw=2,
                label=f"Mean {_arr.mean():.3f}")
    _ax.set_title(_nm,fontweight="bold"); _ax.legend(); _ax.grid(True,alpha=0.3)
plt.tight_layout(); plt.savefig("distributions.png", dpi=150); plt.close(fig)
print("Distributions -> distributions.png")


# ── Qualitative results ───────────────────────────────────────────────────────
_idxs = np.random.choice(len(eval_a), min(NUM_VIS, len(eval_a)), replace=False)
for _i, _idx in enumerate(_idxs):
    _ia=img_to_array(load_img(eval_a[_idx])).astype(np.uint8)
    _ib=img_to_array(load_img(eval_b[_idx])).astype(np.uint8)
    _acl=apply_clahe(_ia); _bcl=apply_clahe(_ib)
    _gt=Y_ev[_idx].squeeze(); _raw=pb[_idx].squeeze(); _proc=pp[_idx].squeeze()
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle(f"Sample {_i+1} (idx {_idx})", fontsize=14, fontweight="bold")
    for _ax,_im,_tt in zip(axes[0],[_ia,_acl,_ib,_bcl],
        ["Orig A","CLAHE A","Orig B","CLAHE B"]):
        _ax.imshow(_im); _ax.set_title(_tt); _ax.axis("off")
    axes[1][0].imshow(_gt,   cmap="gray"); axes[1][0].set_title("GT");        axes[1][0].axis("off")
    axes[1][1].imshow(_raw,  cmap="gray"); axes[1][1].set_title("Raw Pred");  axes[1][1].axis("off")
    axes[1][2].imshow(_proc, cmap="gray"); axes[1][2].set_title("Post-Proc"); axes[1][2].axis("off")
    axes[1][3].imshow(np.abs(_gt.astype(float)-_proc.astype(float)),cmap="hot")
    axes[1][3].set_title("Error Map"); axes[1][3].axis("off")
    plt.tight_layout(); plt.savefig(f"sample_{_i+1}.png",dpi=120); plt.close(fig)
for _i, _idx in enumerate(_idxs[:3]):
    _ib=img_to_array(load_img(eval_b[_idx])).astype(np.uint8)
    _gt=Y_ev[_idx].squeeze(); _pred=pp[_idx].squeeze(); _ov=_ib.copy()
    _ov[(_gt==1)&(_pred==1)]=[0,255,0]
    _ov[(_gt==0)&(_pred==1)]=[255,0,0]
    _ov[(_gt==1)&(_pred==0)]=[255,255,0]
    _bl=cv2.addWeighted(_ib,0.5,_ov,0.5,0)
    fig, axes = plt.subplots(1,4,figsize=(20,5))
    fig.suptitle(f"Overlay (Green=TP Red=FP Yellow=FN) — Sample {_i+1}",fontweight="bold")
    for _ax,_im,_tt in zip(axes,[_ib,_gt,_pred,_bl],
        ["Image B","GT","Prediction","Overlay"]):
        _ax.imshow(_im, cmap="gray" if _im.ndim==2 else None)
        _ax.set_title(_tt); _ax.axis("off")
    plt.tight_layout(); plt.savefig(f"overlay_{_i+1}.png",dpi=120); plt.close(fig)
print("All visualisations saved")
