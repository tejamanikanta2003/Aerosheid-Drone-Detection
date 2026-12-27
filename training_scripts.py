"""
Training Scripts for Airport Drone Detection System
Includes YOLOv8, Drone Classifier, and Anomaly Detection
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from torchvision import models
from ultralytics import YOLO
import numpy as np
import pandas as pd
from pathlib import Path
import json
import logging
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================================
# SCRIPT 1: YOLO DETECTOR TRAINING
# ============================================================================

def train_yolo_detector(data_yaml_path='data/datasets.yaml',
                       epochs=100,
                       batch_size=32,
                       img_size=640,
                       device='cuda'):
    """
    Train YOLOv8 drone detector
    
    Args:
        data_yaml_path: Path to YOLO dataset.yaml
        epochs: Number of training epochs
        batch_size: Training batch size
        img_size: Input image size
        device: 'cuda' or 'cpu'
    """
    logger.info("Starting YOLOv8 Drone Detector Training")
    
    # Load model
    model = YOLO('yolov8n.pt')  # nano, small, medium, large, xlarge
    
    # Train
    results = model.train(
        data=data_yaml_path,
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        patience=20,  # Early stopping
        device=device,
        workers=4,
        cache=True,
        augment=True,
        mosaic=1.0,
        degrees=10,
        translate=0.1,
        scale=0.5,
        flipud=0.5,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        save=True,
        save_period=10,
        name='yolov8_drone_detector',
        exist_ok=False,
    )
    
    logger.info(f"Training complete. Results saved to {results.save_dir}")
    
    # Save model
    best_model_path = 'models/yolov8_detector_best.pt'
    model.save(best_model_path)
    logger.info(f"Model saved to {best_model_path}")
    
    return results


# ============================================================================
# SCRIPT 2: CUSTOM DRONE CLASSIFIER
# ============================================================================

class DroneDataset(Dataset):
    """Custom dataset for drone classification"""
    
    def __init__(self, img_dir, annotations_file, transform=None):
        """
        Args:
            img_dir: Directory with images
            annotations_file: JSON file with annotations
            transform: Image transformations
        """
        self.img_dir = Path(img_dir)
        self.transform = transform
        
        with open(annotations_file, 'r') as f:
            self.annotations = json.load(f)
    
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, idx):
        ann = self.annotations[idx]
        img_path = self.img_dir / ann['image']
        
        # Load image
        import cv2
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Label: 0=drone, 1=bird
        label = torch.tensor(ann['label'], dtype=torch.long)
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        
        return image, label


class DroneClassifier(nn.Module):
    """ResNet-50 based drone/bird classifier"""
    
    def __init__(self, pretrained=True, num_classes=2):
        super(DroneClassifier, self).__init__()
        
        # Load pretrained ResNet-50
        self.backbone = models.resnet50(pretrained=pretrained)
        
        # Modify final layer
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)
    
    def forward(self, x):
        return self.backbone(x)


def train_drone_classifier(train_dir,
                          train_annotations,
                          val_dir,
                          val_annotations,
                          epochs=50,
                          batch_size=64,
                          learning_rate=1e-4,
                          device='cuda'):
    """
    Train drone/bird classifier
    
    Args:
        train_dir: Training images directory
        train_annotations: Training annotations JSON
        val_dir: Validation images directory
        val_annotations: Validation annotations JSON
        epochs: Number of epochs
        batch_size: Batch size
        learning_rate: Learning rate
        device: 'cuda' or 'cpu'
    """
    logger.info("Starting Drone Classifier Training")
    
    # Data transforms
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224)),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Datasets
    train_dataset = DroneDataset(train_dir, train_annotations, train_transform)
    val_dataset = DroneDataset(val_dir, val_annotations, val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    # Model
    model = DroneClassifier(pretrained=True, num_classes=2).to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # Training loop
    best_acc = 0.0
    patience = 10
    patience_counter = 0
    
    for epoch in range(epochs):
        # Train phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            # Metrics
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
        
        train_loss /= len(train_loader)
        train_acc = 100. * train_correct / train_total
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_loss /= len(val_loader)
        val_acc = 100. * val_correct / val_total
        
        logger.info(f"Epoch {epoch+1}/{epochs} - "
                   f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | "
                   f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), 'models/drone_classifier_best.pth')
            logger.info(f"Best model saved with accuracy: {val_acc:.2f}%")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info("Early stopping triggered")
                break
        
        scheduler.step()
    
    logger.info(f"Training complete. Best accuracy: {best_acc:.2f}%")
    
    return model


# ============================================================================
# SCRIPT 3: ANOMALY DETECTION MODEL
# ============================================================================

def train_anomaly_detector(trajectory_data_file,
                          contamination=0.1,
                          n_estimators=100,
                          output_path='models/anomaly_detector.pkl'):
    """
    Train Isolation Forest anomaly detector
    
    Args:
        trajectory_data_file: CSV/JSON with trajectory features
        contamination: Proportion of outliers
        n_estimators: Number of isolation trees
        output_path: Where to save model
    """
    logger.info("Training Anomaly Detection Model")
    
    # Load trajectory data
    if trajectory_data_file.endswith('.csv'):
        data = pd.read_csv(trajectory_data_file)
    else:
        with open(trajectory_data_file, 'r') as f:
            data = json.load(f)
        data = pd.DataFrame(data)
    
    # Features for anomaly detection
    feature_cols = ['speed', 'acceleration', 'altitude_change', 
                   'direction_change', 'altitude', 'heading_change']
    
    X = data[feature_cols].values
    
    # Handle missing values
    X = np.nan_to_num(X, nan=0.0)
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train Isolation Forest
    model = IsolationForest(
        contamination=contamination,
        n_estimators=n_estimators,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    
    model.fit(X_scaled)
    
    # Save model and scaler
    Path(output_path).parent.mkdir(exist_ok=True)
    with open(output_path, 'wb') as f:
        pickle.dump({'model': model, 'scaler': scaler}, f)
    
    logger.info(f"Anomaly detector saved to {output_path}")
    
    # Evaluate on training data
    predictions = model.predict(X_scaled)
    anomaly_count = (predictions == -1).sum()
    logger.info(f"Detected {anomaly_count} anomalies out of {len(X)} trajectories")
    
    return model, scaler


# ============================================================================
# SCRIPT 4: DRONE MODEL CLASSIFIER
# ============================================================================

class DroneModelClassifier(nn.Module):
    """ResNet-50 for drone model classification (8 classes)"""
    
    def __init__(self, num_models=8, pretrained=True):
        super(DroneModelClassifier, self).__init__()
        
        self.backbone = models.resnet50(pretrained=pretrained)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_models)
    
    def forward(self, x):
        return self.backbone(x)


def train_drone_model_classifier(train_dir,
                                 train_annotations,
                                 val_dir,
                                 val_annotations,
                                 epochs=50,
                                 batch_size=64,
                                 device='cuda'):
    """
    Train classifier for drone models
    
    Args:
        train_dir: Training images directory
        train_annotations: Training annotations JSON
        val_dir: Validation images directory
        val_annotations: Validation annotations JSON
        epochs: Number of epochs
        batch_size: Batch size
        device: 'cuda' or 'cpu'
    """
    logger.info("Starting Drone Model Classifier Training")
    
    # Drone models to classify
    drone_models = [
        'DJI Phantom 4',
        'DJI Mavic 3',
        'Parrot Anafi',
        'Autel EVO II',
        'Skydio 2',
        'FPV Racing Quad',
        'Military UAV',
        'Unknown Drone'
    ]
    
    # Data transforms
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.8, 1.2)),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224)),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Datasets
    train_dataset = DroneDataset(train_dir, train_annotations, train_transform)
    val_dataset = DroneDataset(val_dir, val_annotations, val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    # Model
    model = DroneModelClassifier(num_models=len(drone_models), pretrained=True).to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    # Training loop
    best_acc = 0.0
    
    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
        
        train_loss /= len(train_loader)
        train_acc = 100. * train_correct / train_total
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                
                outputs = model(images)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_acc = 100. * val_correct / val_total
        
        logger.info(f"Epoch {epoch+1}/{epochs} - "
                   f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | "
                   f"Val Acc: {val_acc:.2f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'models/drone_model_classifier_best.pth')
            logger.info(f"Best model saved: {val_acc:.2f}%")
        
        scheduler.step()
    
    return model


# ============================================================================
# MAIN: RUN ALL TRAINING SCRIPTS
# ============================================================================

def main():
    """Run all training scripts"""
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")
    
    # 1. Train YOLOv8 Detector
    logger.info("\n" + "="*60)
    logger.info("STEP 1: TRAINING YOLO DETECTOR")
    logger.info("="*60)
    train_yolo_detector(
        data_yaml_path='data/datasets.yaml',
        epochs=100,
        batch_size=32,
        device=device
    )
    
    # 2. Train Drone Classifier
    logger.info("\n" + "="*60)
    logger.info("STEP 2: TRAINING DRONE CLASSIFIER")
    logger.info("="*60)
    train_drone_classifier(
        train_dir='data/train/images',
        train_annotations='data/train/annotations.json',
        val_dir='data/val/images',
        val_annotations='data/val/annotations.json',
        epochs=50,
        batch_size=64,
        device=device
    )
    
    # 3. Train Anomaly Detector
    logger.info("\n" + "="*60)
    logger.info("STEP 3: TRAINING ANOMALY DETECTOR")
    logger.info("="*60)
    train_anomaly_detector(
        trajectory_data_file='data/trajectory_features.csv',
        contamination=0.1,
        n_estimators=100
    )
    
    # 4. Train Drone Model Classifier
    logger.info("\n" + "="*60)
    logger.info("STEP 4: TRAINING DRONE MODEL CLASSIFIER")
    logger.info("="*60)
    train_drone_model_classifier(
        train_dir='data/train/images',
        train_annotations='data/train/drone_models.json',
        val_dir='data/val/images',
        val_annotations='data/val/drone_models.json',
        epochs=50,
        batch_size=64,
        device=device
    )
    
    logger.info("\n" + "="*60)
    logger.info("ALL TRAINING COMPLETE!")
    logger.info("="*60)


if __name__ == '__main__':
    main()
