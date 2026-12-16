# AI-Based Duplicate and Near-Duplicate Image Detection

A final-year computing project comparing exact hashing, perceptual hashing, greyscale pixel vectors and pretrained MobileNetV3-Small features for identifying exact and modified copies of the same source photograph. The project is a command-line research prototype, not a file manager or an automatic deletion tool.

## Run the project in Google Colab (recommended)

No photographs or checkpoint files are included in this repository. Choose at least 10 distinct, readable JPG or PNG photographs you have permission to process. Avoid fully black images, very dark/blank crops and tiny images. A small collection is sufficient to demonstrate the workflow but is not a reliable performance benchmark.

1. Open [Google Colab](https://colab.research.google.com/). Choose **File → Open notebook → GitHub** (or the GitHub tab in the opening dialog).
2. Paste the URL of this repository and select `run_project.ipynb`. Alternatively, download that notebook from GitHub and upload it to Colab.
3. Use a CPU runtime. Run the notebook cells in order (Shift+Enter). When asked, paste the public repository URL (the page containing this README). The notebook clones the project into a fresh temporary Colab directory and installs its dependencies.
4. Download the pretrained weights in the notebook. Upload your own images into the Colab runtime; they will be converted to RGB PNGs. They are not committed or sent to GitHub by the notebook. Google Colab is a cloud environment, so only upload images you are permitted to process there.
5. Build the image families and run the evaluation. View the metrics table and example comparisons. Run the optional validation and resource measurements, then download your new results ZIP. Do not publish your photographs or private data.

The program imports the Linux `resource` module, so standard Windows Python is not supported by the unchanged implementation. Colab or Linux is recommended. Internet access is required to install packages and obtain pretrained weights. Package versions are not pinned because the original environment versions were not supplied; a new run records the installed versions and the downloaded checkpoint checksum. Results may vary with images, weights, versions and hardware.

## Repository contents

| File or directory | Purpose |
| --- | --- |
| `dupdetect.py` | Original main implementation (unchanged) |
| `tests_validate.py` | Original validation script (unchanged) |
| `baseline.py` | Preliminary pixel comparator from the report's Appendix A; only the two input paths have been adapted to the example dataset |
| `requirements.txt` | Dependencies for the supplied code and notebook |
| `run_project.ipynb` | Executable Colab instructions adapted from the project running guide |
| `results_supplied/` | Saved historical experiment records, copied unchanged from the original archive |
| `data/`, `results/`, `mnv3s.pth` | Created during a new run; intentionally not supplied |

## Methodology

Each original is accompanied by six derivatives: exact byte copy, resizing to 50% per side, JPEG quality 30, brightness +40 (clipped), centred crop retaining 70% of area, and 15-degree rotation. A source family remains together in the development (approximately 60%) or test (approximately 40%) partition, with seed 42. Within each partition, every unordered pair is evaluated. The ground truth is same-source membership, not semantic similarity. The pretrained CNN is a fixed feature extractor; no neural network is trained on these photographs. Thresholds maximise development F1, with higher precision and then stricter threshold breaking ties; the frozen thresholds are applied to the held-out test set. SHA-256 uses digest equality. Candidate matches require human review.

## Commands (Linux / Colab terminal)

Run from the repository root after installing `requirements.txt`, downloading `mnv3s.pth`, and preparing lowercase `.png` originals in `data/orig/`. The notebook performs these prerequisites.

```bash
python dupdetect.py build
python dupdetect.py evaluate
python dupdetect.py compare data/orig/photo_001.png data/derived/photo_001__resize50.png
python dupdetect.py compare data/orig/photo_001.png data/orig/photo_002.png
python tests_validate.py
python dupdetect.py measure sha256
python dupdetect.py measure phash
python dupdetect.py measure pixel
python dupdetect.py measure cnn
```

The two compare examples assume the notebook naming convention. For other images use their actual paths. The `compare` command uses the CNN cosine threshold from the new run. `tests_validate.py` rebuilds the manifest; run it only with the same dataset. Inspect the returned validation values; a completed script is not necessarily a passing check. The resource commands print feature-extraction measurements, not full pairwise evaluation timings. The notebook captures these lines into `results/resources.jsonl`. The optional `python baseline.py` compares the first original with its byte copy using the preliminary fixed threshold of 0.90 (strictly greater than).

## Historical experimental evidence

The six files in `results_supplied/` describe a previously recorded experiment, not the output of running the notebook on a new collection. They are preserved byte-for-byte, including historical filenames and paths. They are not used as inputs to the new run. Original images and the exact original checkpoint are not included, so the historical numbers cannot be independently reproduced exactly from this repository alone. The new procedure evaluates the same methods on a different dataset. The original dataset's names alone do not establish image provenance.

The saved run records 58 source families, 406 image files and 12,880 test pairs (483 positives). Its recorded metrics are:

| Method | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| SHA-256 | 100.00% | 4.76% | 9.09% |
| pHash | 92.08% | 57.76% | 70.99% |
| Tuned pixel cosine | 81.10% | 48.86% | 60.98% |
| CNN cosine | 100.00% | 79.50% | 88.58% |
| CNN Euclidean | 100.00% | 79.50% | 88.58% |

`manifest.json` records the split, `thresholds_frozen.json` the thresholds, `predictions_test.csv` the held-out pair scores, `test_results.json` the metrics and error profiles, `resources.jsonl` the recorded extraction costs, and `validation_checks.json` the saved checks. The full evaluation assumes valid representations and may fail on zero-norm or unreadable images. The notebook includes an input check to catch invalid pixel vectors before evaluation.

## Troubleshooting

- Missing `resource`: use Colab or Linux.
- Missing package: run the dependency installation cell. If Colab requires a restart, reconnect and rerun the setup in a fresh workspace.
- Missing weights: rerun the model download cell.
- Missing image path from a previous computer: run the new dataset build before evaluation; do not reuse the historical manifest.
- Invalid image or zero-norm vector: start a fresh workspace and select readable, non-blank images.
- Colab files disappear after disconnecting: download the results before ending the session.

The execution guide and notebook have been prepared from the supplied source and running guide; a fresh end-to-end run has not been verified in this packaging step.
