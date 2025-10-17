"""
Evaluation script for Football Player Detection model
"""

import pandas as pd
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import json
import argparse

class FootballPlayerEvaluator:
    def __init__(self, model_path, data_yaml_path):
        self.model = YOLO(model_path)
        self.data_yaml_path = data_yaml_path
        self.class_names = {
            0: 'player',
            1: 'referee', 
            2: 'goalkeeper',
            3: 'ball'
        }
    
    def evaluate_model(self, split='val', conf_threshold=0.25, iou_threshold=0.45):
        """Evaluate model on validation or test set"""
        print(f"Evaluating model on {split} set...")
        
        # Run validation
        results = self.model.val(
            data=self.data_yaml_path,
            split=split,
            conf=conf_threshold,
            iou=iou_threshold,
            verbose=True
        )
        
        return results
    
    def generate_detailed_metrics(self, results):
        """Generate detailed evaluation metrics"""
        metrics = {}
        
        # Overall metrics
        metrics['mAP50'] = float(results.box.map50)
        metrics['mAP50-95'] = float(results.box.map)
        metrics['precision'] = float(results.box.mp)
        metrics['recall'] = float(results.box.mr)
        
        # Per-class metrics
        class_metrics = {}
        for i, class_name in self.class_names.items():
            if i < len(results.box.ap50):
                class_metrics[class_name] = {
                    'AP50': float(results.box.ap50[i]),
                    'AP50-95': float(results.box.ap[i]) if i < len(results.box.ap) else 0.0
                }
        
        metrics['class_metrics'] = class_metrics
        
        return metrics
    
    def plot_training_curves(self, results_dir):
        """Plot training curves from results"""
        results_dir = Path(results_dir)
        results_csv = results_dir / 'results.csv'
        
        if not results_csv.exists():
            print(f"Results CSV not found at {results_csv}")
            return
        
        # Read training results
        df = pd.read_csv(results_csv)
        df.columns = df.columns.str.strip()  # Remove whitespace
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training Curves', fontsize=16)
        
        # Loss curves
        if 'train/box_loss' in df.columns and 'val/box_loss' in df.columns:
            axes[0, 0].plot(df['epoch'], df['train/box_loss'], label='Train Box Loss', color='blue')
            axes[0, 0].plot(df['epoch'], df['val/box_loss'], label='Val Box Loss', color='red')
            axes[0, 0].set_title('Box Loss')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].legend()
            axes[0, 0].grid(True)
        
        # Class loss
        if 'train/cls_loss' in df.columns and 'val/cls_loss' in df.columns:
            axes[0, 1].plot(df['epoch'], df['train/cls_loss'], label='Train Cls Loss', color='blue')
            axes[0, 1].plot(df['epoch'], df['val/cls_loss'], label='Val Cls Loss', color='red')
            axes[0, 1].set_title('Classification Loss')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Loss')
            axes[0, 1].legend()
            axes[0, 1].grid(True)
        
        # mAP curves
        if 'metrics/mAP50(B)' in df.columns:
            axes[1, 0].plot(df['epoch'], df['metrics/mAP50(B)'], label='mAP@0.5', color='green')
            if 'metrics/mAP50-95(B)' in df.columns:
                axes[1, 0].plot(df['epoch'], df['metrics/mAP50-95(B)'], label='mAP@0.5:0.95', color='orange')
            axes[1, 0].set_title('Mean Average Precision')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('mAP')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Precision and Recall
        if 'metrics/precision(B)' in df.columns and 'metrics/recall(B)' in df.columns:
            axes[1, 1].plot(df['epoch'], df['metrics/precision(B)'], label='Precision', color='purple')
            axes[1, 1].plot(df['epoch'], df['metrics/recall(B)'], label='Recall', color='brown')
            axes[1, 1].set_title('Precision and Recall')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Score')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = results_dir / 'training_curves.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to: {plot_path}")
        plt.show()
    
    def plot_confusion_matrix(self, results_dir):
        """Plot confusion matrix if available"""
        results_dir = Path(results_dir)
        confusion_matrix_path = results_dir / 'confusion_matrix.png'
        
        if confusion_matrix_path.exists():
            print(f"Confusion matrix found at: {confusion_matrix_path}")
            # Display the existing confusion matrix
            img = plt.imread(confusion_matrix_path)
            plt.figure(figsize=(10, 8))
            plt.imshow(img)
            plt.axis('off')
            plt.title('Confusion Matrix')
            plt.show()
        else:
            print("Confusion matrix not found in results directory")
    
    def analyze_class_performance(self, metrics):
        """Analyze per-class performance"""
        print("\n" + "="*50)
        print("CLASS PERFORMANCE ANALYSIS")
        print("="*50)
        
        class_metrics = metrics['class_metrics']
        
        # Create DataFrame for better visualization
        df_classes = pd.DataFrame(class_metrics).T
        df_classes = df_classes.round(3)
        
        print("\nPer-Class Average Precision:")
        print(df_classes.to_string())
        
        # Plot class performance
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # AP@0.5 bar plot
        classes = list(class_metrics.keys())
        ap50_values = [class_metrics[cls]['AP50'] for cls in classes]
        
        bars1 = ax1.bar(classes, ap50_values, color=['green', 'yellow', 'red', 'blue'], alpha=0.7)
        ax1.set_title('Average Precision @ IoU=0.5')
        ax1.set_ylabel('AP@0.5')
        ax1.set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, value in zip(bars1, ap50_values):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom')
        
        # AP@0.5:0.95 bar plot
        ap50_95_values = [class_metrics[cls]['AP50-95'] for cls in classes]
        
        bars2 = ax2.bar(classes, ap50_95_values, color=['green', 'yellow', 'red', 'blue'], alpha=0.7)
        ax2.set_title('Average Precision @ IoU=0.5:0.95')
        ax2.set_ylabel('AP@0.5:0.95')
        ax2.set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, value in zip(bars2, ap50_95_values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
        
        # Identify best and worst performing classes
        best_class = max(class_metrics.keys(), key=lambda x: class_metrics[x]['AP50'])
        worst_class = min(class_metrics.keys(), key=lambda x: class_metrics[x]['AP50'])
        
        print(f"\nBest performing class: {best_class} (AP@0.5: {class_metrics[best_class]['AP50']:.3f})")
        print(f"Worst performing class: {worst_class} (AP@0.5: {class_metrics[worst_class]['AP50']:.3f})")
    
    def generate_evaluation_report(self, metrics, output_dir):
        """Generate comprehensive evaluation report"""
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        # Save metrics to JSON
        metrics_path = output_dir / 'evaluation_metrics.json'
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        # Generate text report
        report_path = output_dir / 'evaluation_report.txt'
        with open(report_path, 'w') as f:
            f.write("FOOTBALL PLAYER DETECTION MODEL - EVALUATION REPORT\n")
            f.write("="*60 + "\n\n")
            
            f.write("OVERALL PERFORMANCE METRICS:\n")
            f.write("-" * 30 + "\n")
            f.write(f"mAP@0.5: {metrics['mAP50']:.3f}\n")
            f.write(f"mAP@0.5:0.95: {metrics['mAP50-95']:.3f}\n")
            f.write(f"Precision: {metrics['precision']:.3f}\n")
            f.write(f"Recall: {metrics['recall']:.3f}\n\n")
            
            f.write("PER-CLASS PERFORMANCE:\n")
            f.write("-" * 25 + "\n")
            for class_name, class_metrics in metrics['class_metrics'].items():
                f.write(f"{class_name.upper()}:\n")
                f.write(f"  AP@0.5: {class_metrics['AP50']:.3f}\n")
                f.write(f"  AP@0.5:0.95: {class_metrics['AP50-95']:.3f}\n\n")
            
            # Performance analysis
            class_ap50 = {k: v['AP50'] for k, v in metrics['class_metrics'].items()}
            best_class = max(class_ap50.keys(), key=lambda x: class_ap50[x])
            worst_class = min(class_ap50.keys(), key=lambda x: class_ap50[x])
            
            f.write("PERFORMANCE ANALYSIS:\n")
            f.write("-" * 20 + "\n")
            f.write(f"Best performing class: {best_class} (AP@0.5: {class_ap50[best_class]:.3f})\n")
            f.write(f"Worst performing class: {worst_class} (AP@0.5: {class_ap50[worst_class]:.3f})\n\n")
            
            # Recommendations
            f.write("RECOMMENDATIONS:\n")
            f.write("-" * 15 + "\n")
            if metrics['mAP50'] < 0.5:
                f.write("- Consider training for more epochs\n")
                f.write("- Try data augmentation techniques\n")
                f.write("- Check annotation quality\n")
            elif metrics['mAP50'] < 0.7:
                f.write("- Fine-tune hyperparameters\n")
                f.write("- Consider ensemble methods\n")
            else:
                f.write("- Model performance is good!\n")
                f.write("- Consider deployment optimization\n")
        
        print(f"Evaluation report saved to: {report_path}")
        print(f"Metrics JSON saved to: {metrics_path}")

def main():
    parser = argparse.ArgumentParser(description='Evaluate Football Player Detection Model')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--data', type=str, required=True, help='Path to dataset.yaml')
    parser.add_argument('--split', type=str, default='val', choices=['val', 'test'], help='Dataset split to evaluate')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.45, help='IoU threshold')
    parser.add_argument('--output', type=str, help='Output directory for evaluation results')
    parser.add_argument('--results-dir', type=str, help='Training results directory for plotting curves')
    
    args = parser.parse_args()
    
    # Initialize evaluator
    evaluator = FootballPlayerEvaluator(args.model, args.data)
    
    # Run evaluation
    results = evaluator.evaluate_model(args.split, args.conf, args.iou)
    
    # Generate detailed metrics
    metrics = evaluator.generate_detailed_metrics(results)
    
    # Print overall results
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"mAP@0.5: {metrics['mAP50']:.3f}")
    print(f"mAP@0.5:0.95: {metrics['mAP50-95']:.3f}")
    print(f"Precision: {metrics['precision']:.3f}")
    print(f"Recall: {metrics['recall']:.3f}")
    
    # Analyze class performance
    evaluator.analyze_class_performance(metrics)
    
    # Plot training curves if results directory provided
    if args.results_dir:
        evaluator.plot_training_curves(args.results_dir)
        evaluator.plot_confusion_matrix(args.results_dir)
    
    # Generate evaluation report
    if args.output:
        evaluator.generate_evaluation_report(metrics, args.output)

if __name__ == "__main__":
    main()