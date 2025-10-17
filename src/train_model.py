"""
YOLOv8 Training Script for Football Player Detection
"""

import os
import yaml
from pathlib import Path
from ultralytics import YOLO
import torch

class FootballPlayerDetector:
    def __init__(self, config_path=None):
        self.project_root = Path(__file__).parent.parent
        self.config_path = config_path or self.project_root / 'dataset.yaml'
        self.model = None
        
    def setup_model(self, model_size='n'):
        """Initialize YOLOv8 model"""
        model_variants = {
            'n': 'yolov8n.pt',  # nano
            's': 'yolov8s.pt',  # small
            'm': 'yolov8m.pt',  # medium
            'l': 'yolov8l.pt',  # large
            'x': 'yolov8x.pt'   # extra large
        }
        
        model_path = model_variants.get(model_size, 'yolov8n.pt')
        self.model = YOLO(model_path)
        print(f"Initialized YOLOv8{model_size} model")
        
    def train(self, epochs=100, imgsz=640, batch_size=16, lr0=0.01, patience=50):
        """Train the model"""
        if self.model is None:
            raise ValueError("Model not initialized. Call setup_model() first.")
            
        # Training parameters - only valid YOLO training arguments
        train_params = {
            'data': str(self.config_path),
            'epochs': epochs,
            'imgsz': imgsz,
            'batch': batch_size,
            'lr0': lr0,
            'patience': patience,
            'save': True,
            'save_period': 10,
            'cache': False,
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
            'workers': 8,
            'project': str(self.project_root / 'runs'),
            'name': 'football_detection',
            'exist_ok': True,
            'pretrained': True,
            'optimizer': 'SGD',
            'verbose': True,
            'seed': 42,
            'deterministic': True,
            'single_cls': False,
            'rect': False,
            'cos_lr': False,
            'close_mosaic': 10,
            'resume': False,
            'amp': True,
            'fraction': 1.0,
            'profile': False,
            'overlap_mask': True,
            'mask_ratio': 4,
            'dropout': 0.0,
            'val': True,
            'split': 'val',
            'save_json': False,
            'save_hybrid': False,
            'conf': None,
            'iou': 0.7,
            'max_det': 300,
            'half': False,
            'dnn': False,
            'plots': True,
        }
        
        print("Starting training...")
        print(f"Device: {train_params['device']}")
        print(f"Batch size: {batch_size}")
        print(f"Image size: {imgsz}")
        print(f"Epochs: {epochs}")
        
        # Start training
        results = self.model.train(**train_params)
        
        print("Training completed!")
        return results
    
    def validate(self, model_path=None):
        """Validate the trained model"""
        if model_path:
            self.model = YOLO(model_path)
        
        if self.model is None:
            raise ValueError("No model available for validation")
            
        print("Starting validation...")
        results = self.model.val(
            data=str(self.config_path),
            imgsz=640,
            batch=16,
            conf=0.001,
            iou=0.6,
            device='cuda' if torch.cuda.is_available() else 'cpu',
            half=False,
            save_json=True,
            save_hybrid=False,
            plots=True,
            verbose=True
        )
        
        print("Validation completed!")
        return results
    
    def export_model(self, model_path, format='onnx'):
        """Export trained model to different formats"""
        model = YOLO(model_path)
        
        print(f"Exporting model to {format} format...")
        model.export(format=format, imgsz=640, half=False, int8=False)
        print("Model export completed!")

def main():
    # Initialize detector
    detector = FootballPlayerDetector()
    
    # Setup model (you can change 's' to 'n', 'm', 'l', or 'x' for different model sizes)
    detector.setup_model('s')  # Using small model for balance of speed and accuracy
    
    # Train the model
    results = detector.train(
        epochs=100,
        imgsz=640,
        batch_size=16,
        lr0=0.01,
        patience=50
    )
    
    # Validate the model
    print("\nValidating the trained model...")
    val_results = detector.validate()
    
    # Print results summary
    print("\n" + "="*50)
    print("TRAINING SUMMARY")
    print("="*50)
    print(f"Best mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
    print(f"Best mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A')}")
    print(f"Final loss: {results.results_dict.get('train/box_loss', 'N/A')}")
    
    # Export model
    best_model_path = results.save_dir / 'weights' / 'best.pt'
    if best_model_path.exists():
        detector.export_model(str(best_model_path), 'onnx')

if __name__ == "__main__":
    main()