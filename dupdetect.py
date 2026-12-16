"""Duplicate / near-duplicate image detection: SHA-256, pHash, grayscale pixel vector, MobileNetV3-Small.

Usage:
  python dupdetect.py build      # build dataset, manifest and family split
  python dupdetect.py evaluate   # extract features, choose thresholds on dev, score frozen test
  python dupdetect.py measure M  # time + peak RSS for one method M in a fresh process
  python dupdetect.py compare A B   # score two images with the saved CNN threshold
"""
import hashlib, itertools, json, os, random, resource, shutil, statistics, sys, time
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
ORIG = os.path.join(ROOT, "data", "orig")
DER = os.path.join(ROOT, "data", "derived")
OUT = os.path.join(ROOT, "results")
WEIGHTS = os.path.join(ROOT, "mnv3s.pth")
SEED = 42
TRANSFORMS = ["exact_copy", "resize50", "jpeg30", "bright40", "crop70area", "rot15"]


# ---------------------------------------------------------------- dataset
def make_variants(src_path, stem):
    """Create the six derivatives of one original. Every derivative is made from the original."""
    img = cv2.imread(src_path, cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    out = {}
    p = os.path.join(DER, f"{stem}__exact_copy" + os.path.splitext(src_path)[1])
    shutil.copyfile(src_path, p)                                   # byte-identical copy
    out["exact_copy"] = (p, "byte copy")
    p = os.path.join(DER, f"{stem}__resize50.png")
    cv2.imwrite(p, cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA))
    out["resize50"] = (p, "50% each side, INTER_AREA, PNG")
    p = os.path.join(DER, f"{stem}__jpeg30.jpg")
    cv2.imwrite(p, img, [cv2.IMWRITE_JPEG_QUALITY, 30])
    out["jpeg30"] = (p, "JPEG quality 30")
    p = os.path.join(DER, f"{stem}__bright40.png")
    cv2.imwrite(p, np.clip(img.astype(np.int16) + 40, 0, 255).astype(np.uint8))
    out["bright40"] = (p, "additive +40 per channel, clipped at 255")
    p = os.path.join(DER, f"{stem}__crop70area.png")
    s = 0.70 ** 0.5                                                 # keep 70 % of area, centred
    ch, cw = int(round(h * s)), int(round(w * s))
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    cv2.imwrite(p, img[y0:y0 + ch, x0:x0 + cw])
    out["crop70area"] = (p, "centred crop keeping 70% of area (83.7% per side), no resize")
    p = os.path.join(DER, f"{stem}__rot15.png")
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 15, 1.0)
    cv2.imwrite(p, cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)))
    out["rot15"] = (p, "15 deg about centre, same canvas, bilinear, black fill")
    return out


def build():
    os.makedirs(DER, exist_ok=True)
    srcs = sorted(f for f in os.listdir(ORIG) if f.endswith(".png"))
    fam_ids = [f"F{i:03d}" for i in range(len(srcs))]
    rng = random.Random(SEED)
    order = fam_ids[:]
    rng.shuffle(order)
    n_dev = round(0.6 * len(order))
    split = {f: ("dev" if i < n_dev else "test") for i, f in enumerate(order)}
    rows = []
    for fam, f in zip(fam_ids, srcs):
        sp = os.path.join(ORIG, f)
        stem = os.path.splitext(f)[0]
        rows.append(dict(file=sp, family=fam, source=f, transform="original", params="-", split=split[fam]))
        for t, (p, par) in make_variants(sp, stem).items():
            rows.append(dict(file=p, family=fam, source=f, transform=t, params=par, split=split[fam]))
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(seed=SEED, rows=rows), open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
    print(len(srcs), "families,", len(rows), "files; dev", n_dev, "test", len(order) - n_dev)


# ---------------------------------------------------------------- representations
def sha256_file(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def phash_img(p):
    import imagehash
    from PIL import Image
    with Image.open(p) as im:
        return imagehash.phash(im.convert("RGB"), hash_size=8)   # 64-bit DCT perceptual hash


def pixel_vec(p):
    img = cv2.imread(p, cv2.IMREAD_COLOR)
    if img is None:
        return None
    v = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (64, 64)).flatten().astype("float32")
    n = np.linalg.norm(v)
    return None if n == 0 else v / n


class CNN:
    """MobileNetV3-Small (ImageNet weights): conv feature maps -> global average pool -> L2 norm (576-d)."""
    def __init__(self):
        import torch, timm
        torch.set_num_threads(1)
        self.torch = torch
        self.m = timm.create_model("mobilenetv3_small_100", pretrained=False)
        self.m.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
        self.m.eval()
        cfg = timm.data.resolve_data_config({}, model=self.m)
        self.tf = timm.data.create_transform(**cfg)
        self.cfg = cfg

    def __call__(self, p):
        from PIL import Image
        with Image.open(p) as im:
            x = self.tf(im.convert("RGB")).unsqueeze(0)
        with self.torch.no_grad():
            f = self.m.forward_features(x)               # 1 x 576 x 7 x 7
            v = f.mean(dim=(2, 3)).squeeze(0).numpy().astype("float32")
        assert np.isfinite(v).all() and v.shape == (576,)
        n = np.linalg.norm(v)
        return None if n == 0 else v / n


# ---------------------------------------------------------------- evaluation helpers
def conf(pred, y):
    pred, y = np.asarray(pred, bool), np.asarray(y, bool)
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
    P = tp / (tp + fp) if tp + fp else float("nan")
    R = tp / (tp + fn) if tp + fn else float("nan")
    F = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else float("nan")
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, precision=P, recall=R, F1=F, accuracy=(tp + tn) / len(y))


def pick_threshold(scores, y, higher_is_dup, grid):
    """Max development F1; ties -> higher precision; further ties -> stricter threshold."""
    best = None
    for t in grid:
        pred = scores >= t if higher_is_dup else scores <= t
        c = conf(pred, y)
        F = 0 if np.isnan(c["F1"]) else c["F1"]
        P = 0 if np.isnan(c["precision"]) else c["precision"]
        key = (round(F, 12), round(P, 12), t if higher_is_dup else -t)
        if best is None or key > best[0]:
            best = (key, t, c)
    return best[1], best[2]


def auc(scores, y, higher_is_dup=True):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, scores if higher_is_dup else -scores))


def evaluate():
    man = json.load(open(os.path.join(ROOT, "results", "manifest.json")))["rows"]
    files = [r["file"] for r in man]
    t0 = time.time()
    sha = {f: sha256_file(f) for f in files}
    ph = {f: phash_img(f) for f in files}
    px = {f: pixel_vec(f) for f in files}
    cnn = CNN()
    cv = {f: cnn(f) for f in files}
    print("extraction", round(time.time() - t0, 1), "s")
    preds = []
    thr = {}
    summary = {}
    for split in ("dev", "test"):
        idx = [i for i, r in enumerate(man) if r["split"] == split]
        pairs = [(a, b) for a, b in itertools.combinations(idx, 2)]
        y = np.array([man[a]["family"] == man[b]["family"] for a, b in pairs])
        sc = {}
        sc["sha256"] = np.array([1.0 if sha[files[a]] == sha[files[b]] else 0.0 for a, b in pairs])
        sc["phash"] = np.array([float(ph[files[a]] - ph[files[b]]) for a, b in pairs])
        sc["pixel"] = np.array([float(px[files[a]] @ px[files[b]]) for a, b in pairs])
        sc["cnn_cosine"] = np.array([float(cv[files[a]] @ cv[files[b]]) for a, b in pairs])
        sc["cnn_euclid"] = np.array([float(np.linalg.norm(cv[files[a]] - cv[files[b]])) for a, b in pairs])
        meta = dict(pairs=pairs, y=y, sc=sc)
        summary[split] = meta
    # ---- thresholds from development data only
    dv = summary["dev"]
    grids = dict(sha256=[1.0], phash=list(range(0, 33)), pixel=list(np.round(np.arange(0.60, 1.0001, 0.001), 3)),
                 cnn_cosine=list(np.round(np.arange(0.20, 1.0001, 0.001), 3)),
                 cnn_euclid=list(np.round(np.arange(0.0, 1.5001, 0.001), 3)))
    hi = dict(sha256=True, phash=False, pixel=True, cnn_cosine=True, cnn_euclid=False)
    dev_res = {}
    for m, g in grids.items():
        t, c = pick_threshold(dv["sc"][m], dv["y"], hi[m], g)
        thr[m] = float(t)
        dev_res[m] = c
    thr["pixel_historic_0.90"] = 0.90
    json.dump(thr, open(os.path.join(OUT, "thresholds_frozen.json"), "w"), indent=1)   # frozen BEFORE test scoring
    # ---- final test
    te = summary["test"]
    res = {}
    for m in list(thr):
        key = "pixel" if m == "pixel_historic_0.90" else m
        h = hi[key]
        s = te["sc"][key]
        pred = s >= thr[m] if h else s <= thr[m]
        res[m] = conf(pred, te["y"])
        res[m]["threshold"] = thr[m]
        res[m]["AUC"] = None if key == "sha256" else auc(s, te["y"], h)
        # per-transformation recall (original-vs-derivative pairs only)
        per = {}
        for t in TRANSFORMS:
            sel = [k for k, (a, b) in enumerate(te["pairs"])
                   if man[a]["family"] == man[b]["family"]
                   and {man[a]["transform"], man[b]["transform"]} == {"original", t}]
            per[t] = float(pred[sel].mean()) if sel else None
            per[t + "_n"] = len(sel)
        res[m]["per_transform_recall_orig_vs_deriv"] = per
        # error profile of false positives
        fp = [k for k in range(len(pred)) if pred[k] and not te["y"][k]]
        res[m]["FP_examples"] = [(man[te["pairs"][k][0]]["source"], man[te["pairs"][k][1]]["source"],
                                  man[te["pairs"][k][0]]["transform"], man[te["pairs"][k][1]]["transform"],
                                  float(s[k])) for k in sorted(fp, key=lambda k: -s[k] if h else s[k])[:8]]
        fn = [k for k in range(len(pred)) if not pred[k] and te["y"][k]]
        res[m]["FN_by_pair_type"] = {}
        for k in fn:
            a, b = te["pairs"][k]
            tt = "|".join(sorted([man[a]["transform"], man[b]["transform"]]))
            res[m]["FN_by_pair_type"][tt] = res[m]["FN_by_pair_type"].get(tt, 0) + 1
    # cosine vs euclid rank equivalence on test
    from scipy.stats import spearmanr
    res["_rank_check_cos_vs_euclid_spearman"] = float(spearmanr(te["sc"]["cnn_cosine"], -te["sc"]["cnn_euclid"])[0])
    res["_n"] = dict(dev_pairs=len(dv["y"]), dev_pos=int(dv["y"].sum()), test_pairs=len(te["y"]),
                     test_pos=int(te["y"].sum()), test_neg=int((~te["y"]).sum()),
                     dev_families=len({r["family"] for r in man if r["split"] == "dev"}),
                     test_families=len({r["family"] for r in man if r["split"] == "test"}),
                     files=len(man), abstentions={m: 0 for m in thr})
    res["_dev"] = dev_res
    # hard-negative check: score distribution of cnn on test negatives
    neg = te["sc"]["cnn_cosine"][~te["y"]]
    pos = te["sc"]["cnn_cosine"][te["y"]]
    res["_cnn_score_stats"] = dict(neg_max=float(neg.max()), neg_p99=float(np.percentile(neg, 99)),
                                   neg_mean=float(neg.mean()), pos_min=float(pos.min()),
                                   pos_p5=float(np.percentile(pos, 5)), pos_mean=float(pos.mean()))
    px_ = te["sc"]["pixel"]
    res["_pixel_score_stats"] = dict(neg_max=float(px_[~te["y"]].max()), neg_mean=float(px_[~te["y"]].mean()),
                                     pos_min=float(px_[te["y"]].min()), pos_mean=float(px_[te["y"]].mean()))
    json.dump(res, open(os.path.join(OUT, "test_results.json"), "w"), indent=1, default=str)
    # full prediction records (dev + test) for traceability
    import csv
    with open(os.path.join(OUT, "predictions_test.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file_a", "file_b", "family_a", "family_b", "transform_a", "transform_b", "label",
                    "sha256_equal", "phash_dist", "pixel_cos", "cnn_cos", "cnn_euclid"])
        for k, (a, b) in enumerate(te["pairs"]):
            w.writerow([man[a]["file"].split("data/")[-1], man[b]["file"].split("data/")[-1], man[a]["family"],
                        man[b]["family"], man[a]["transform"], man[b]["transform"], int(te["y"][k]),
                        int(te["sc"]["sha256"][k]), int(te["sc"]["phash"][k]), round(float(te["sc"]["pixel"][k]), 6),
                        round(float(te["sc"]["cnn_cosine"][k]), 6), round(float(te["sc"]["cnn_euclid"][k]), 6)])
    np.save(os.path.join(OUT, "cnn_embeddings.npy"), np.stack([cv[f] for f in files]))
    print(json.dumps({m: {k: v for k, v in res[m].items() if k in ("TP", "FP", "FN", "TN", "precision", "recall", "F1", "AUC", "threshold")}
                      for m in thr}, indent=1, default=str))


# ---------------------------------------------------------------- resource measurement (fresh process per method)
def measure(method):
    man = json.load(open(os.path.join(ROOT, "results", "manifest.json")))["rows"]
    files = [r["file"] for r in man]
    t_imp = time.time()
    fn = {"sha256": sha256_file, "phash": phash_img, "pixel": pixel_vec}.get(method)
    if method == "cnn":
        c = CNN(); fn = c
        fn(files[0])                                     # warm-up
    else:
        import imagehash  # noqa: F401  (import cost counted for every method for parity)
    setup = time.time() - t_imp
    runs = []
    for _ in range(3):
        t = time.perf_counter()
        for f in files:
            fn(f)
        runs.append(time.perf_counter() - t)
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(json.dumps(dict(method=method, images=len(files), setup_s=round(setup, 2),
                          run_s=[round(r, 3) for r in runs], median_s=round(statistics.median(runs), 3),
                          ms_per_image=round(1000 * statistics.median(runs) / len(files), 2),
                          peak_rss_mb=round(peak_mb, 1))))


def compare(a, b):
    thr = json.load(open(os.path.join(OUT, "thresholds_frozen.json")))["cnn_cosine"]
    c = CNN()
    va, vb = c(a), c(b)
    if va is None or vb is None:
        print("ABSTAIN: invalid (zero-norm) embedding"); return
    s = float(va @ vb)
    print(f"cosine={s:.4f} threshold={thr:.3f} ->", "DUPLICATE (candidate, review)" if s >= thr else "DIFFERENT")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build": build()
    elif cmd == "evaluate": evaluate()
    elif cmd == "measure": measure(sys.argv[2])
    elif cmd == "compare": compare(sys.argv[2], sys.argv[3])
