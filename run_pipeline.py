"""
Complete pipeline script for Football Player Detection project
This script runs the entire workflow from data preprocessing to model evaluation
"""

import argparse
import subprocess
import sys
from pathlib import Path
import time

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n{'='*60}")
    print(f"STEP: {description}")
    print(f"{'='*60}")
    print(f"Running: {command}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print("✅ SUCCESS")
        if result.stdout:
            print("Output:", result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print("❌ FAILED")
        print("Error:", e.stderr)
        return False

def main():
    parser = argparse.ArgumentParser(description='Run Football Player Detection Pipeline')
    parser.add_argument('--skip-preprocessing', action='store_true', 
                       help='Skip data preprocessing step')
    parser.add_argument('--skip-training', action='store_true', 
                       help='Skip model training step')
    parser.add_argument('--skip-evaluation', action='store_true', 
                       help='Skip model evaluation step')
    parser.add_argument('--epochs', type=int, default=50, 
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=16, 
                       help='Training batch size')
    parser.add_argument('--model-size', type=str, default='yolov8n', 
                       choices=['yolov8n', 'yolov8s', 'yolov8m', 'yolov8l', 'yolov8x'],
                       help='YOLOv8 model size')
    parser.add_argument('--visualize-dataset', action='store_true',
                       help='Run dataset visualization')
    
    args = parser.parse_args()
    
    print("🏈 FOOTBALL PLAYER DETECTION PIPELINE")
    print("="*60)
    
    start_time = time.time()
    
    # Step 1: Dataset Visualization (optional)
    if args.visualize_dataset:
        if not run_command(
            "python src/visualize.py --dataset . --analysis stats samples",
            "Dataset Visualization and Analysis"
        ):
            print("⚠️  Dataset visualization failed, but continuing...")
    
    # Step 2: Data Preprocessing
    if not args.skip_preprocessing:
        if not run_command(
            "python src/data_preprocessing.py",
            "Data Preprocessing - Converting CSV to YOLO format"
        ):
            print("❌ Data preprocessing failed. Exiting.")
            sys.exit(1)
    else:
        print("⏭️  Skipping data preprocessing")
    
    # Step 3: Model Training
    if not args.skip_training:
        training_command = (
            f"python src/train_model.py "
            f"--epochs {args.epochs} "
            f"--batch-size {args.batch_size} "
            f"--model {args.model_size}"
        )
        
        if not run_command(
            training_command,
            f"Model Training - {args.epochs} epochs with {args.model_size}"
        ):
            print("❌ Model training failed. Exiting.")
            sys.exit(1)
    else:
        print("⏭️  Skipping model training")
    
    # Step 4: Model Evaluation
    if not args.skip_evaluation:
        # Find the latest training run
        runs_dir = Path("runs/detect")
        if runs_dir.exists():
            train_dirs = [d for d in runs_dir.iterdir() if d.is_dir() and d.name.startswith('train')]
            if train_dirs:
                latest_run = max(train_dirs, key=lambda x: x.stat().st_mtime)
                model_path = latest_run / "weights" / "best.pt"
                
                if model_path.exists():
                    evaluation_command = (
                        f"python src/evaluate.py "
                        f"--model {model_path} "
                        f"--data dataset.yaml "
                        f"--results-dir {latest_run} "
                        f"--output evaluation_results"
                    )
                    
                    if not run_command(
                        evaluation_command,
                        "Model Evaluation and Performance Analysis"
                    ):
                        print("⚠️  Model evaluation failed, but training completed successfully")
                else:
                    print("⚠️  Best model weights not found, skipping evaluation")
            else:
                print("⚠️  No training runs found, skipping evaluation")
        else:
            print("⚠️  Runs directory not found, skipping evaluation")
    else:
        print("⏭️  Skipping model evaluation")
    
    # Pipeline Summary
    end_time = time.time()
    duration = end_time - start_time
    
    print(f"\n{'='*60}")
    print("🎉 PIPELINE COMPLETED!")
    print(f"{'='*60}")
    print(f"Total execution time: {duration/60:.1f} minutes")
    
    # Provide next steps
    print(f"\n📋 NEXT STEPS:")
    print("1. Check training results in 'runs/detect/train*/' directory")
    print("2. Review evaluation metrics in 'evaluation_results/' directory")
    print("3. Run inference on new images:")
    print("   python src/inference.py --model runs/detect/train/weights/best.pt --source your_image.jpg")
    print("4. Process videos:")
    print("   python src/inference.py --model runs/detect/train/weights/best.pt --source your_video.mp4")
    
    # Check if model exists and provide quick test command
    runs_dir = Path("runs/detect")
    if runs_dir.exists():
        train_dirs = [d for d in runs_dir.iterdir() if d.is_dir() and d.name.startswith('train')]
        if train_dirs:
            latest_run = max(train_dirs, key=lambda x: x.stat().st_mtime)
            model_path = latest_run / "weights" / "best.pt"
            if model_path.exists():
                print(f"\n🚀 QUICK TEST:")
                print(f"python src/inference.py --model {model_path} --source test/ --save-viz")

if __name__ == "__main__":
    main()