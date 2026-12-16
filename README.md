AI-Based Duplicate and Near Duplicate Image Detection

This project was developed as part of my final year project at the University of West London. The aim of the project is to investigate whether AI-based feature extraction improves duplicate and near-duplicate image detection compared to traditional methods.

This guide explains how to run the project in Google Colab, upload images, evaluate the methods, compare individual images and download the results.

What the project does

The project identifies exact and near-duplicate images using the following methods:

- SHA-256 checks for identical file bytes.
- Perceptual hashing (pHash) compares image appearance.
- The pixel method compares normalised greyscale images.
- MobileNetV3-Small extracts image features which are compared using cosine similarity and Euclidean distance.

What is included

| File | Purpose |
|---|---|
| `dupdetect.py` | Main program |
| `tests_validate.py` | Validation checks |
| `baseline.py` | Preliminary pixel comparison method |
| `requirements.txt` | Required Python libraries |
| `run_project.ipynb` | Google Colab notebook |
| `results_supplied` | Original experimental results |

The original images and pretrained model weights are not included in this repository. Users must supply their own images. The model weights can be downloaded during setup.

Why Google Colab is used

The code imports the resource module, which is unavailable in standard Windows Python. Google Colab runs Linux and can be opened from a Windows browser. A CPU runtime is sufficient and no local Python installation is required.

Before starting

Choose at least 10 distinct photos for the experiment. Use readable JPG or PNG files with different scenes. Avoid fully black images and very small images.

More images can be used, but this will increase the number of comparisons and processing time.

Running using the supplied notebook

Visit https://colab.research.google.com/

Select File, Open notebook and then GitHub. Paste the URL of this repository and open `run_project.ipynb`.

Run the cells in order using Shift + Enter. When asked for the repository URL, paste the URL of this GitHub repository.

The notebook contains the setup, evaluation, comparison and validation commands.

Alternatively, the project can be run manually by following the steps below.

---

1. Open and prepare the project

Step 1 – Open a notebook

Visit https://colab.research.google.com/ and select New notebook.

Rename it Duplicate Image Detection. Click + Code for each new cell. Paste one code block into each cell and press Shift + Enter. Wait until the cell finishes before continuing.

Code beginning with `!` is a shell command. Code beginning with `%` is a notebook command. Keep these symbols when using Colab.

Step 2 – Download the project from GitHub

```python
from pathlib import Path
import subprocess
import os
import tempfile

repo = input('Enter the GitHub repository URL: ').strip()

workspace = Path(tempfile.mkdtemp(
    prefix='duplicate_run_', dir='/content'
))

project = workspace / 'duplicate_project'

subprocess.run(
    ['git', 'clone', '--', repo, str(project)],
    check=True
)

os.chdir(project)
!ls
```

Paste the URL of this GitHub repository when asked.

You should see `dupdetect.py`, `tests_validate.py`, `baseline.py`, `requirements.txt` and the `results_supplied` folder.

Step 3 – Original experimental results

The `results_supplied` folder contains the results from the original experiment.

Any new evaluation will generate a separate folder called `results`. This prevents the original experimental results from being overwritten.

Step 4 – Install the required packages

```python
!pip -q install -r requirements.txt
```

Wait for the installation to finish. If Colab asks for a session restart, restart the session and begin the setup again.

---

2. Add the model and original images

Step 5 – Download the model weights

```python
import torch
import timm

model = timm.create_model(
    'mobilenetv3_small_100',
    pretrained=True
)

torch.save(model.state_dict(), 'mnv3s.pth')
del model

print('Model weights saved')
```

This downloads pretrained ImageNet weights and saves them under the filename required by `dupdetect.py`.

The model is already pretrained, meaning that no additional training is required. The download requires internet access.

Step 6 – Upload and prepare your photos

Use a fresh workspace for a different dataset. The following cell prevents new images from being mixed with existing images.

```python
from google.colab import files
from PIL import Image
from pathlib import Path
import io
import numpy as np

originals = Path('data/orig')
originals.mkdir(parents=True, exist_ok=True)

assert not list(originals.iterdir()), 'Use a fresh dataset folder'

photos = files.upload()

assert len(photos) >= 10, 'Select at least 10 distinct photos'

prepared = []

for name, content in photos.items():
    with Image.open(io.BytesIO(content)) as image:
        image = image.convert('RGB')

        assert min(image.size) >= 32, 'Choose larger photos'
        assert np.asarray(image.convert('L')).any(), 'Avoid fully black images'

        prepared.append(image.copy())

for i, image in enumerate(prepared, start=1):
    image.save(originals / f'photo_{i:03d}.png')

print('Original images:', len(list(originals.glob('*.png'))))
```

Click Choose files and select all your original photos together.

The cell converts the images to PNG because the build command searches for filenames ending in lowercase `.png`.

The images are renamed to `photo_001.png`, `photo_002.png` and so on.

These images are stored in the Google Colab session and are not uploaded to GitHub. Only upload images that you have permission to use.

Step 7 – Build the dataset

```python
!python dupdetect.py build
```

The program generates six variations of each original image:

- Exact copy
- 50% resize
- JPEG compression with a quality of 30
- Brightness increased by 40
- Centred crop retaining 70% of the image area
- Rotation by 15 degrees

Each original image and its variations form one image family.

Approximately 60% of the families are used for development and 40% are used for testing, using seed 42.

Images belonging to the same family are kept together to prevent data leakage.

For example:

| Dataset | Number |
|---|---:|
| Original images | 10 |
| Generated images | 60 |
| Total images | 70 |
| Development families | 6 |
| Testing families | 4 |

The manifest is generated using the file paths for the current session.

---

3. Run and open the outputs

Step 8 – Run the evaluation

```python
!python dupdetect.py evaluate
```

The program extracts features, selects thresholds using development data and evaluates those thresholds on the testing data.

Every pair within each split is compared, including comparisons between the modified versions.

Larger datasets take longer because the number of pairs increases.

Step 9 – Display the score table

```python
import json
import pandas as pd

with open('results/test_results.json') as f:
    scores = json.load(f)

methods = [
    'sha256',
    'phash',
    'pixel',
    'cnn_cosine',
    'cnn_euclid'
]

metrics = ['precision', 'recall', 'F1', 'accuracy']

display(pd.DataFrame({
    m: {k: scores[m][k] for k in metrics}
    for m in methods
}).T.round(4))
```

This displays the precision, recall, F1 score and accuracy for each method.

Step 10 – Open individual files

Click the folder icon on the left side of Google Colab.

Open the newly created project folder and then open the `results` folder. Refresh the file list if needed.

The following files contain the experimental outputs:

| Output file | What it contains |
|---|---|
| `manifest.json` | Image paths, family IDs, transformations and split |
| `thresholds_frozen.json` | Thresholds selected using development data |
| `test_results.json` | Evaluation metrics, error examples and transformation recall |
| `predictions_test.csv` | Image pair labels and similarity or distance scores |
| `cnn_embeddings.npy` | CNN feature vectors |
| `validation_checks.json` | Validation results after running the validation script |

The original resource measurements are available in `results_supplied/resources.jsonl`.

The manual measure commands print new resource measurements to the console. The supplied Colab notebook also saves these measurements to the new results folder.

Step 11 – View the first seven images

```python
from PIL import Image
from pathlib import Path
from IPython.display import display

paths = [Path('data/orig/photo_001.png')]

paths += sorted(
    Path('data/derived').glob('photo_001__*')
)

for path in paths:
    print(path.name)

    with Image.open(path) as image:
        image.thumbnail((350, 250))
        display(image)
```

This displays the first original image and its six modified versions.

---

4. Compare images and save your work

Step 12 – Compare an original with its resized copy

```python
!python dupdetect.py compare "data/orig/photo_001.png" \
  "data/derived/photo_001__resize50.png"
```

The output shows the cosine similarity score, saved threshold and predicted decision.

A score at or above the threshold gives DUPLICATE (candidate, review). A lower score gives DIFFERENT.

These are predictions made by the model and can be incorrect.

Step 13 – Compare two different originals

```python
!python dupdetect.py compare "data/orig/photo_001.png" \
  "data/orig/photo_002.png"
```

To compare other images, replace both file paths with the paths of the images you want to compare.

The filenames and capitalisation must match.

The program identifies potential duplicates without automatically deleting or modifying the original images.

Step 14 – Run the preliminary pixel method (optional)

```python
!python baseline.py
```

This runs the preliminary pixel-based comparison method discussed in the project report.

The method uses normalised greyscale pixel vectors, cosine similarity and a fixed threshold of 0.90.

Step 15 – Run the validation checks

```python
!python tests_validate.py
```

Run this after building and evaluating the dataset.

The validation script checks model loading, feature extraction, deterministic splitting, metric calculations and exact-copy hashing.

It also rebuilds the manifest, so the same dataset should be used.

Inspect each reported check rather than assuming that a completed command means all checks have passed.

Step 16 – Measure speed and memory

```python
!python dupdetect.py measure sha256
!python dupdetect.py measure phash
!python dupdetect.py measure pixel
!python dupdetect.py measure cnn
```

Each command prints the setup time, three feature extraction timings, median time, milliseconds per image and peak process memory.

These measurements are for feature extraction and not the full pairwise evaluation.

Step 17 – Download the results

```python
import shutil
from google.colab import files

shutil.make_archive(
    '/content/my_results',
    'zip',
    'results'
)

files.download('/content/my_results.zip')
```

Download the results before closing Google Colab, as the session files are temporary.

The downloaded ZIP contains the newly generated experimental results.

The notebook can also be saved by selecting File, Download and Download .ipynb.

---

5. Understanding the results

Original experimental results

The original experiment consisted of 58 source image families, resulting in 406 image files.

The testing dataset consisted of 12,880 image pairs, including 483 positive pairs.

The following results are taken from the original experimental records.

| Method | Precision | Recall | F1 score |
|---|---:|---:|---:|
| SHA-256 | 100.00% | 4.76% | 9.09% |
| pHash | 92.08% | 57.76% | 70.99% |
| Pixel comparison | 81.10% | 48.86% | 60.98% |
| CNN cosine similarity | 100.00% | 79.50% | 88.58% |
| CNN Euclidean distance | 100.00% | 79.50% | 88.58% |

CNN cosine similarity and CNN Euclidean distance achieved the highest F1 score in the original experiment.

SHA-256 successfully identified exact byte copies but was unable to identify edited versions. The CNN-based methods required more processing time and memory compared to the traditional methods.

The original experimental records are available in the `results_supplied` folder.

Results from new experiments may differ depending on the images supplied, software versions, pretrained weights and computing resources.

The original dataset and checkpoint are not included, meaning that users can repeat the experimental procedure but cannot exactly reproduce the original results using the supplied files alone.

What the metrics mean

- Precision: The proportion of predicted duplicate pairs that are actual duplicates.
- Recall: The proportion of actual duplicate pairs correctly identified.
- F1 score: The harmonic mean of precision and recall.
- Accuracy: The proportion of all correct classifications.
- TP: A duplicate correctly identified.
- FP: Different images incorrectly classified as duplicates.
- FN: A duplicate that was not identified.
- TN: Different images correctly classified as different.

Accuracy can appear high when most image pairs are different. Therefore, precision, recall and F1 should be considered together.

A cosine similarity score is not a percentage probability of duplication.

Common errors and solutions

| Error or symptom | Solution |
|---|---|
| No module named resource | Use Google Colab or Linux |
| No module named cv2 or timm | Run the package installation cell |
| mnv3s.pth not found | Run the model download cell |
| Missing image paths | Upload originals and run build before evaluate |
| Zero families or empty dataset | Check that lowercase PNG files are in data/orig |
| Error involving None or matrix multiplication | Check for unreadable or fully black images and rebuild |
| Model download fails | Check internet access and retry |
| Files disappear after reconnecting | Repeat setup and upload the images again |

Project information

This repository contains the implementation and supporting experimental evidence for my final year project on AI-based duplicate and near-duplicate image detection.

The original implementation was tested using Google Colab. The GitHub-based setup follows the same experimental procedure.
