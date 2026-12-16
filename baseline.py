import cv2
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import os
 
def preprocess(image_path):
    print(f"\nChecking: {image_path}")
 
    if not os.path.exists(image_path):
        print(f"File NOT found: {image_path}")
        return None
 
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
 
    if img is None:
        print(f"OpenCV cannot read file: {image_path}")
        return None
 
    print("Image loaded successfully")
 
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64, 64))
 
    vector = resized.flatten().astype("float32")
 
    norm = np.linalg.norm(vector)
    if norm == 0:
        print("Normalization failed")
        return None
 
    return vector / norm
 
# Reference image paths
img1_path = "data/orig/photo_001.png"
img2_path = "data/derived/photo_001__exact_copy.png"
 
print("\n--- DEBUG PATH CHECK ---")
print("Img1 exists:", os.path.exists(img1_path))
print("Img2 exists:", os.path.exists(img2_path))
 
img1 = preprocess(img1_path)
img2 = preprocess(img2_path)
 
if img1 is None or img2 is None:
    print("\nCannot compare images due to loading issue.")
else:
    score = cosine_similarity([img1], [img2])[0][0]
    print("\nSimilarity Score:", score)
 
    if score > 0.9:
        print("Duplicate")
    else:
        print("Different")
