# Airport Drone Detection System - Complete Datasets Guide

## Overview
This guide provides all the datasets needed for training the AI-Based Airport Drone Threat Detection System.

**Total Dataset Size**: ~60,000+ images and 31,000+ thermal frames
**Estimated Download Size**: ~150 GB
**Training Time**: 20-40 hours (depends on GPU)

---

## TABLE OF CONTENTS
1. [Dataset Overview](#overview)
2. [Kaggle Datasets](#kaggle)
3. [Roboflow Datasets](#roboflow)
4. [Specialized Thermal Datasets](#thermal)
5. [Dataset Structure](#structure)
6. [Download & Setup Instructions](#setup)
7. [Data Preprocessing](#preprocessing)
8. [Create YOLO Format](#yolo-format)

---

## 1. DATASET OVERVIEW {#overview}

### What You Need

| Dataset | Size | Purpose | Format |
|---------|------|---------|--------|
| MAV-Vid Drone | 12,000 imgs | Detection baseline | RGB JPG |
| Thermal Drone (UAV) | 8,500 frames | Night detection | PNG/TIFF |
| Bird vs Drone | 6,200 samples | Classification | JPG by folder |
| Roboflow UAV | 15,000 imgs | Pre-annotated YOLO | YOLO txt |
| Anti-UAV Challenge | 23,000 frames | Thermal IR | Video sequences |
| FLIR Thermal | 14,452 images | Transfer learning | PNG thermal |

### For Quick Start (minimum)
Use these datasets to get started immediately:
- **MAV-Vid Drone Detection** (must have)
- **Bird vs Drone Classifier** (must have)
- **Roboflow UAV Detection** (must have)

Estimated time: 3-5 days of training

---

## 2. KAGGLE DATASETS {#kaggle}

### 2.1 MAV-Vid Drone Detection Dataset
**Perfect for**: YOLOv8 object detection training

- **Kaggle Link**: https://www.kaggle.com/datasets/andrewmvd/drone-detection
- **Size**: ~2 GB (12,000 images)
- **Format**: JPG images + YOLO annotations
- **Classes**: Drone, Sky, Building
- **Resolution**: 640×480 to 1920×1080 pixels
- **Train/Val/Test Split**: 70/15/15

**Download**:
```bash
# Install Kaggle CLI
pip install kaggle

# Download (requires kaggle.json in ~/.kaggle/)
kaggle datasets download -d andrewmvd/drone-detection -p ./data/mav_vid/

# Extract
cd data/mav_vid
unzip drone-detection.zip
cd ../..
```

**Files Inside**:
```
images/
├── train/
│   ├── 0001.jpg
│   ├── 0002.jpg
│   └── ...
├── val/
└── test/
labels/
├── train/
│   ├── 0001.txt
│   └── ...
├── val/
└── test/
```

---

### 2.2 Thermal Drone Dataset (UAV Detection)
**Perfect for**: Thermal image detection and nighttime operations

- **Kaggle Link**: https://www.kaggle.com/datasets/dasmehdixtr/drone-dataset-uav
- **Size**: ~3 GB (8,500 thermal frames)
- **Format**: PNG thermal images
- **Resolution**: 640×512 pixels
- **Temperature Range**: -40°C to +550°C
- **Camera**: FLIR infrared sensor

**Download**:
```bash
kaggle datasets download -d dasmehdixtr/drone-dataset-uav -p ./data/thermal/
cd data/thermal
unzip drone-dataset-uav.zip
cd ../..
```

**Content**:
```
thermal_data/
├── drone_thermal_001.png
├── drone_thermal_002.png
├── bird_thermal_001.png
├── bird_thermal_002.png
└── ... (8,500 total)
```

**Note**: Thermal images are single-channel (grayscale intensity). Values represent temperature.

---

### 2.3 Bird vs Drone Classification Dataset
**Perfect for**: Object type classification (drone vs bird)

- **Kaggle Link**: https://www.kaggle.com/datasets/imeditechnic/drones-birds-and-insects
- **Size**: ~1.5 GB (6,200 samples)
- **Format**: JPG images organized by class
- **Classes**: 
  - Drones
  - Birds
  - Insects
  - Background
- **Resolution**: 224×224 to 512×512 pixels

**Download**:
```bash
kaggle datasets download -d imeditechnic/drones-birds-and-insects -p ./data/bird_vs_drone/
cd data/bird_vs_drone
unzip drones-birds-and-insects.zip
cd ../..
```

**Directory Structure**:
```
bird_vs_drone/
├── drones/
│   ├── drone_001.jpg
│   ├── drone_002.jpg
│   └── ...
├── birds/
│   ├── bird_001.jpg
│   ├── bird_002.jpg
│   └── ...
├── insects/
│   └── ...
└── background/
    └── ...
```

---

### 2.4 Drone Specifications Dataset
**For reference**: Drone models and specifications

- **Kaggle Link**: https://www.kaggle.com/datasets/keshavprabhu/drone-specifications
- **Size**: ~50 MB
- **Format**: CSV with drone specs
- **Useful For**: Understanding drone characteristics for anomaly detection

---

## 3. ROBOFLOW DATASETS {#roboflow}

### Roboflow UAV Detection (Pre-Annotated YOLO Format)
**Perfect for**: Immediate YOLO training (no annotation needed)

- **Roboflow Link**: https://universe.roboflow.com/drone-detection-datasets
- **Size**: ~4 GB (15,000 images)
- **Format**: YOLO v5/v8 (perfect for ultralytics)
- **Annotations**: XML + YOLO txt format
- **Resolution**: 416×416 to 1920×1080

**Download**:
```bash
# Visit: https://universe.roboflow.com/drone-detection-datasets
# Click "Download" → Select "YOLO v8" → Download with code

# Or use roboflow python library:
pip install roboflow

from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("drone-detection").project("drone-detection")
dataset = project.versions(1).download("yolov8")
```

**Format**:
```
roboflow_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
```

**data.yaml** (ready for YOLO):
```yaml
path: /path/to/roboflow_dataset
train: images/train
val: images/val
test: images/test

nc: 1  # number of classes
names: ['drone']
```

---

## 4. SPECIALIZED THERMAL DATASETS {#thermal}

### 4.1 Anti-UAV Challenge 2023
**For advanced thermal detection**

- **Official Link**: https://www.anti-uav.com/dataset/
- **Size**: ~25 GB (23,000 IR frames)
- **Format**: Video sequences + extracted frames
- **Bands**: Long-wave (LWIR) + visible spectrum
- **Resolution**: 480×360 to 1280×960

**Download**:
```bash
# Register at: https://www.anti-uav.com/dataset/
# Download via their website
# Includes training and testing sets

mkdir -p data/anti_uav
# Extract downloaded files
```

---

### 4.2 FLIR Thermal Infrared Dataset
**For thermal transfer learning**

- **Official Link**: https://www.flir.com/oem/adas/adas-dataset-form/
- **Size**: ~150 MB (14,452 images, free tier)
- **Format**: PNG thermal + annotations
- **Objects**: Persons, cars, bikes, dogs, etc.
- **Use Case**: Transfer learning for small object detection

**Download**:
```bash
# Fill form at: https://www.flir.com/oem/adas/adas-dataset-form/
# Download the dataset

mkdir -p data/flir
# Extract and organize
```

---

## 5. DATASET STRUCTURE {#structure}

### Recommended Project Directory Structure

```
airport_drone_detection/
├── data/
│   ├── raw/                          # Original downloaded data
│   │   ├── mav_vid/
│   │   │   ├── images/
│   │   │   │   ├── train/
│   │   │   │   ├── val/
│   │   │   │   └── test/
│   │   │   └── labels/
│   │   ├── thermal/
│   │   │   └── *.png
│   │   ├── bird_vs_drone/
│   │   │   ├── drones/
│   │   │   ├── birds/
│   │   │   ├── insects/
│   │   │   └── background/
│   │   ├── roboflow/
│   │   │   ├── images/
│   │   │   └── labels/
│   │   └── anti_uav/
│   │       └── ...
│   │
│   ├── processed/                    # Processed for training
│   │   ├── train/
│   │   │   ├── images/
│   │   │   └── labels/
│   │   ├── val/
│   │   │   ├── images/
│   │   │   └── labels/
│   │   └── test/
│   │       ├── images/
│   │       └── labels/
│   │
│   └── datasets.yaml                 # YOLO configuration
│
├── models/                           # Trained models
│   ├── yolov8_detector.pt
│   ├── drone_classifier.pth
│   └── anomaly_model.pkl
│
└── src/                              # Source code
    ├── preprocessing.py
    ├── training.py
    └── inference.py
```

---

## 6. DOWNLOAD & SETUP INSTRUCTIONS {#setup}

### Step-by-Step Setup

#### Step 1: Create Project Structure
```bash
mkdir -p airport_drone_detection
cd airport_drone_detection

# Create directories
mkdir -p data/raw/{mav_vid,thermal,bird_vs_drone,roboflow,anti_uav}
mkdir -p data/processed/{train,val,test}/{images,labels}
mkdir -p models
```

#### Step 2: Setup Kaggle CLI
```bash
# Install
pip install kaggle

# Add credentials
# Download kaggle.json from: https://www.kaggle.com/settings/account
# Place in ~/.kaggle/
# chmod 600 ~/.kaggle/kaggle.json (Linux/Mac)
```

#### Step 3: Download Datasets (in order of priority)

**Priority 1 - Download immediately**:
```bash
# MAV-Vid Drone (must have)
kaggle datasets download -d andrewmvd/drone-detection -p ./data/raw/mav_vid/

# Bird vs Drone (must have)
kaggle datasets download -d imeditechnic/drones-birds-and-insects -p ./data/raw/bird_vs_drone/

# Roboflow UAV (recommended)
# Download from: https://universe.roboflow.com/drone-detection-datasets
```

**Priority 2 - If you have storage/time**:
```bash
# Thermal Dataset
kaggle datasets download -d dasmehdixtr/drone-dataset-uav -p ./data/raw/thermal/

# Anti-UAV Challenge
# Register and download from: https://www.anti-uav.com/dataset/
```

#### Step 4: Extract All Files
```bash
# Extract all downloads
cd data/raw/mav_vid && unzip -q *.zip; cd ../../..
cd data/raw/bird_vs_drone && unzip -q *.zip; cd ../../..
cd data/raw/thermal && unzip -q *.zip; cd ../../..
# ... etc for other datasets
```

#### Step 5: Verify Downloads
```bash
# Check what was downloaded
ls -lh data/raw/*/

# Count images
find data/raw -name "*.jpg" -o -name "*.png" | wc -l
```

---

## 7. DATA PREPROCESSING {#preprocessing}

### Python Script for Data Organization

```python
import os
import shutil
import cv2
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

def organize_drone_dataset():
    """Organize all datasets into unified structure"""
    
    source_dirs = {
        'mav_vid': 'data/raw/mav_vid/images',
        'roboflow': 'data/raw/roboflow/images',
        'bird_vs_drone_drones': 'data/raw/bird_vs_drone/drones',
        'bird_vs_drone_birds': 'data/raw/bird_vs_drone/birds',
    }
    
    target_base = 'data/processed'
    
    # Create training set
    all_images = []
    all_labels = []
    
    for source_name, source_path in source_dirs.items():
        if not os.path.exists(source_path):
            print(f"Skipping {source_path} - not found")
            continue
        
        print(f"Processing {source_name}...")
        
        # Determine label based on source
        if 'bird' in source_name:
            label = 'bird'
        else:
            label = 'drone'
        
        # Get all images
        for img_file in os.listdir(source_path):
            if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                all_images.append(os.path.join(source_path, img_file))
                all_labels.append(label)
    
    # Split data
    train_imgs, temp_imgs, train_labels, temp_labels = train_test_split(
        all_images, all_labels, test_size=0.30, random_state=42, stratify=all_labels
    )
    
    val_imgs, test_imgs, val_labels, test_labels = train_test_split(
        temp_imgs, temp_labels, test_size=0.50, random_state=42, stratify=temp_labels
    )
    
    # Copy files
    for split, imgs, labels in [
        ('train', train_imgs, train_labels),
        ('val', val_imgs, val_labels),
        ('test', test_imgs, test_labels)
    ]:
        for img_path, label in zip(imgs, labels):
            target_dir = f"{target_base}/{split}/images/{label}"
            os.makedirs(target_dir, exist_ok=True)
            shutil.copy(img_path, target_dir)
    
    print("Dataset organization complete!")


def preprocess_images(input_dir, output_dir, size=(640, 640)):
    """Resize and normalize images"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    for img_file in os.listdir(input_dir):
        if not img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        
        img = cv2.imread(os.path.join(input_dir, img_file))
        if img is None:
            continue
        
        # Resize while maintaining aspect ratio
        h, w = img.shape[:2]
        scale = min(size[0] / w, size[1] / h)
        new_w, new_h = int(w * scale), int(h * scale)
        img = cv2.resize(img, (new_w, new_h))
        
        # Pad to desired size
        top = (size[1] - new_h) // 2
        left = (size[0] - new_w) // 2
        img = cv2.copyMakeBorder(img, top, size[1]-new_h-top, left, 
                                 size[0]-new_w-left, cv2.BORDER_CONSTANT, 
                                 value=(114, 114, 114))
        
        # Save
        cv2.imwrite(os.path.join(output_dir, img_file), img)
    
    print(f"Preprocessing complete: {output_dir}")


if __name__ == '__main__':
    organize_drone_dataset()
```

---

## 8. CREATE YOLO FORMAT {#yolo-format}

### Generate datasets.yaml for YOLO

```python
import yaml

yolo_config = {
    'path': '/absolute/path/to/data/processed',
    'train': 'train/images',
    'val': 'val/images',
    'test': 'test/images',
    'nc': 1,  # number of classes
    'names': ['drone']  # class names
}

with open('data/datasets.yaml', 'w') as f:
    yaml.dump(yolo_config, f)

print("YOLO config created at data/datasets.yaml")
```

### File Structure for YOLO Training

```
data/processed/
├── train/
│   ├── images/
│   │   ├── drone_001.jpg
│   │   ├── drone_002.jpg
│   │   └── ...
│   └── labels/
│       ├── drone_001.txt  (if you have annotations)
│       └── ...
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/

# Each .txt label file contains:
# <class_id> <x_center> <y_center> <width> <height>
# (normalized 0-1)
```

---

## 9. QUICK START DATASETS (for testing)

If you want to test immediately without downloading everything:

### Minimal Dataset (500 MB)
```bash
# Download just the bird vs drone dataset
kaggle datasets download -d imeditechnic/drones-birds-and-insects

# This alone is enough to test the pipeline
python scripts/preprocess.py
python scripts/train_classifier.py
```

### Complete Training (50 GB)
Download all datasets listed above for best results.

---

## 10. DATASET STATISTICS

After downloading and organizing:

```bash
# Count images per class
find data/processed/train/images -type f | wc -l    # Total train
find data/processed/val/images -type f | wc -l      # Total val
find data/processed/test/images -type f | wc -l     # Total test

# Check image sizes
identify data/processed/train/images/*.jpg | head -20

# Check dataset balance
for class in drone bird background; do 
  echo "$class: $(find data/processed -name "*$class*" | wc -l)"
done
```

---

## 11. TROUBLESHOOTING

### Kaggle Download Issues
```bash
# If kaggle datasets command fails:
pip install --upgrade kaggle

# Make sure kaggle.json exists:
ls ~/.kaggle/kaggle.json
```

### Unzip Issues
```bash
# Some datasets may use different compression
# Try 7z:
pip install pylzma py7zr

# Or use system unzip:
unzip -t file.zip  # Test before extracting
```

### Out of Memory During Processing
```python
# Process in batches instead of all at once
for batch in batch_images(all_images, batch_size=100):
    process_batch(batch)
```

---

## 12. NEXT STEPS AFTER DOWNLOADING

1. ✅ Download datasets (follow section 6)
2. ✅ Extract and organize (follow section 5)
3. ✅ Preprocess images (follow section 7)
4. ✅ Create YOLO format (follow section 8)
5. ✅ Run training scripts (see main project guide)
6. ✅ Evaluate models on test set

---

## DATASET SOURCES SUMMARY

| Dataset | Source | Size | Type | Priority |
|---------|--------|------|------|----------|
| MAV-Vid | Kaggle | 2GB | Object Detection | ⭐⭐⭐ |
| Thermal UAV | Kaggle | 3GB | Thermal IR | ⭐⭐ |
| Bird vs Drone | Kaggle | 1.5GB | Classification | ⭐⭐⭐ |
| Roboflow UAV | Roboflow | 4GB | Pre-annotated YOLO | ⭐⭐ |
| Anti-UAV | Official | 25GB | Advanced Thermal | ⭐ |
| FLIR Thermal | Official | 150MB | Thermal Transfer | ⭐ |

**Recommended Total**: 10-20 GB minimum, 50+ GB if you want comprehensive training

---

**Questions?** Refer to individual dataset websites or the main project guide.

