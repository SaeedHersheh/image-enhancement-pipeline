import os
import shutil
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Using relative paths makes it work on any computer
BASE_DIR   = "DataSet/unsorted/" 
SORTED_DIR = "DataSet/sorted/"
OUTPUT_DIR = "DataSet/output/"
TARGET_SIZE = (512, 512)

def detect_noise(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    smoothed = cv2.medianBlur(gray, 5)
    lap_smooth = float(cv2.Laplacian(smoothed, cv2.CV_64F).var())
    noise_ratio = lap_var / (lap_smooth + 1e-5)
    return lap_var > 150 and noise_ratio > 1.2

def detect_low_light(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(gray.mean()) < 105

def detect_low_contrast(img, is_noisy):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    threshold = 60 if is_noisy else 50
    return float(gray.std()) < threshold

def detect_blur(img, is_noisy):
    if is_noisy: return False
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var()) < 110

def fix_noise(img):
    return cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)

def fix_blur(img):
    gaussian = cv2.GaussianBlur(img, (0, 0), 5.0)
    sharpened = cv2.addWeighted(img, 2.5, gaussian, -1.5, 0)
    kernel = np.array([[-0.1, -0.1, -0.1], [-0.1, 1.8, -0.1], [-0.1, -0.1, -0.1]])
    return np.clip(cv2.filter2D(sharpened, -1, kernel), 0, 255).astype(np.uint8)

def fix_light(img):
    gamma = 0.40
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(img, table)

def fix_contrast(img):
    f = img.astype(np.float32)
    min_v, max_v = np.percentile(f, [2, 98])
    f = (f - min_v) * (255 / (max_v - min_v + 1e-5))
    return np.clip(f, 0, 255).astype(np.uint8)

def main_pipeline():
    # Helper to create folders if they don't exist
    for d in [SORTED_DIR, OUTPUT_DIR]:
        if os.path.exists(d): shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)

    if not os.path.exists(BASE_DIR):
        print(f"Error: {BASE_DIR} directory not found.")
        return

    all_imgs = [f for f in os.listdir(BASE_DIR) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    if not all_imgs:
        print("No images found to process.")
        return

    for filename in all_imgs:
        img = cv2.imread(os.path.join(BASE_DIR, filename))
        if img is None: continue
        img = cv2.resize(img, TARGET_SIZE)
        
        problems = []
        is_noisy = detect_noise(img)
        if is_noisy: problems.append(3)
        if detect_blur(img, is_noisy): problems.append(4)
        if detect_low_light(img): problems.append(1)
        if detect_low_contrast(img, is_noisy): problems.append(2)
        
        label = ",".join(str(p) for p in sorted(problems)) if problems else "clean"
        os.makedirs(os.path.join(SORTED_DIR, label), exist_ok=True)
        shutil.copy2(os.path.join(BASE_DIR, filename), os.path.join(SORTED_DIR, label, filename))

    FIX_MAP = {1: ("Light fix", fix_light), 2: ("Contrast fix", fix_contrast), 
               3: ("Noise fix", fix_noise), 4: ("Blur fix", fix_blur)}
    ORDER = [3, 4, 1, 2]

    for folder in sorted(os.listdir(SORTED_DIR)):
        f_path = os.path.join(SORTED_DIR, folder)
        if not os.path.isdir(f_path): continue
        out_folder = os.path.join(OUTPUT_DIR, folder)
        os.makedirs(out_folder, exist_ok=True)

        for img_name in os.listdir(f_path):
            orig = cv2.imread(os.path.join(f_path, img_name))
            orig = cv2.resize(orig, TARGET_SIZE)
            fixed = orig.copy()
            print(f"\nProcessing: {img_name} | Class: {folder}")

            if folder != "clean":
                p_ids = [int(x) for x in folder.split(",")]
                for pid in ORDER:
                    name, func = FIX_MAP[pid]
                    if pid in p_ids:
                        print(f"Applying: {name}")
                        fixed = func(fixed)
            
            cv2.imwrite(os.path.join(out_folder, img_name), fixed)
            
            
            fig, ax = plt.subplots(1, 2, figsize=(10, 4))
            ax[0].imshow(cv2.cvtColor(orig, cv2.COLOR_BGR2RGB))
            ax[0].set_title("BEFORE")
            ax[0].axis('off')
            ax[1].imshow(cv2.cvtColor(fixed, cv2.COLOR_BGR2RGB))
            ax[1].set_title("AFTER")
            ax[1].axis('off')
            plt.show()

if __name__ == "__main__":
    main_pipeline()