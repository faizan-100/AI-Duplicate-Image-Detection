"""Validation checks from Appendix B. Run: python tests_validate.py"""
import json, numpy as np, torch, cv2, os, tempfile
import dupdetect as D
res = {}
c = D.CNN()
# 1 pretrained weights really loaded (random init differs; ImageNet top-1 on a cat photo is a cat class)
import timm, skimage.data as sd
rnd = timm.create_model("mobilenetv3_small_100", pretrained=False)
diff = max(float((p - q).abs().max()) for p, q in zip(c.m.parameters(), rnd.parameters()))
cat = cv2.cvtColor(sd.chelsea(), cv2.COLOR_RGB2BGR); tmp = tempfile.mkdtemp(); cp = os.path.join(tmp, "cat.png"); cv2.imwrite(cp, cat)
from PIL import Image
x = c.tf(Image.open(cp).convert("RGB")).unsqueeze(0)
with torch.no_grad(): top = int(c.m(x).argmax())
res["weights_differ_from_random_init"] = diff > 0.01
res["imagenet_top1_class_index_for_cat_photo"] = top  # 281-285 = domestic cats
res["top1_is_cat_class"] = 281 <= top <= 285
# 2 determinism / consistency
res["identical_input_identical_embedding"] = bool(np.array_equal(c(cp), c(cp)))
res["embedding_shape_and_unit_norm"] = (c(cp).shape == (576,), abs(float(np.linalg.norm(c(cp))) - 1) < 1e-5)
# 3 unreadable path / invalid representation
bad = os.path.join(tmp, "x.png"); open(bad, "wb").write(b"not an image")
res["unreadable_file_pixel_returns_None"] = D.pixel_vec(bad) is None
try: c(bad); res["unreadable_file_cnn_raises"] = False
except Exception as e: res["unreadable_file_cnn_raises"] = True
black = os.path.join(tmp, "b.png"); cv2.imwrite(black, np.zeros((64, 64, 3), np.uint8))
res["all_black_pixel_abstains"] = D.pixel_vec(black) is None
# 4 deterministic family split
import subprocess
m1 = json.load(open("results/manifest.json"))["rows"]
import importlib; D.build(); m2 = json.load(open("results/manifest.json"))["rows"]
res["family_split_deterministic"] = [(r["family"], r["split"]) for r in m1] == [(r["family"], r["split"]) for r in m2]
fams = {}
for r in m2: fams.setdefault(r["family"], set()).add(r["split"])
res["no_family_in_both_splits"] = all(len(v) == 1 for v in fams.values())
# 5 metrics vs hand count: pred=[1,1,0,0,1], y=[1,0,0,1,1] -> TP2 FP1 FN1 TN1 P=2/3 R=2/3 F1=2/3 acc=3/5
k = D.conf([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
res["metrics_match_hand_count"] = (k["TP"], k["FP"], k["FN"], k["TN"]) == (2, 1, 1, 1) and abs(k["F1"] - 2 / 3) < 1e-9 and abs(k["accuracy"] - 0.6) < 1e-9
# 6 cosine vs euclidean on unit vectors: d^2 = 2 - 2cos
a, b = c(cp), D.CNN.__call__(c, os.path.join(D.DER, os.listdir(D.DER)[0]))
res["euclid_sq_equals_2_minus_2cos"] = abs(float(np.sum((a - b) ** 2)) - (2 - 2 * float(a @ b))) < 1e-5
# 7 exact copy has equal SHA, edited copy does not
o = [r for r in m2 if r["transform"] == "original"][0]; e = [r for r in m2 if r["family"] == o["family"] and r["transform"] == "exact_copy"][0]
j = [r for r in m2 if r["family"] == o["family"] and r["transform"] == "jpeg30"][0]
res["sha_equal_for_exact_copy"] = D.sha256_file(o["file"]) == D.sha256_file(e["file"])
res["sha_differs_for_jpeg"] = D.sha256_file(o["file"]) != D.sha256_file(j["file"])
print(json.dumps(res, indent=1)); json.dump(res, open("results/validation_checks.json", "w"), indent=1)
