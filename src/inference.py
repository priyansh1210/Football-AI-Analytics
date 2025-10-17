"""
Inference script for Football Player Detection using trained YOLOv8 model
"""

import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import argparse

class FootballPlayerInference:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self.class_names = {
            0: 'player',
            1: 'referee', 
            2: 'goalkeeper',
            3: 'ball'
        }
        self.colors = {
            0: (0, 255, 0),    # Green for players
            1: (255, 255, 0),  # Yellow for referees
            2: (255, 0, 0),    # Red for goalkeepers
            3: (0, 0, 255)     # Blue for ball
        }
    
    def predict_image(self, image_path, conf_threshold=0.25, iou_threshold=0.45):
        """Make predictions on a single image"""
        results = self.model(
            image_path,
            conf=conf_threshold,
            iou=iou_threshold,
            verbose=False
        )
        return results[0]
    
    def predict_batch(self, image_dir, conf_threshold=0.25, iou_threshold=0.45):
        """Make predictions on a batch of images"""
        image_dir = Path(image_dir)
        image_files = list(image_dir.glob('*.jpg')) + list(image_dir.glob('*.png'))
        
        results = []
        for img_path in image_files:
            result = self.predict_image(img_path, conf_threshold, iou_threshold)
            results.append((img_path, result))
        
        return results
    
    def visualize_predictions(self, image_path, result, save_path=None, show=True):
        """Visualize predictions on an image"""
        # Load image
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        ax.imshow(image)
        ax.set_title(f'Football Player Detection - {Path(image_path).name}')
        ax.axis('off')
        
        # Draw predictions
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)
            
            for box, conf, cls in zip(boxes, confidences, classes):
                x1, y1, x2, y2 = box
                width = x2 - x1
                height = y2 - y1
                
                # Get color for class
                color = np.array(self.colors[cls]) / 255.0
                
                # Draw bounding box
                rect = patches.Rectangle(
                    (x1, y1), width, height,
                    linewidth=2, edgecolor=color, facecolor='none'
                )
                ax.add_patch(rect)
                
                # Add label
                label = f'{self.class_names[cls]}: {conf:.2f}'
                ax.text(
                    x1, y1 - 5, label,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.7),
                    fontsize=10, color='white', weight='bold'
                )
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def analyze_predictions(self, result):
        """Analyze predictions and return statistics"""
        if result.boxes is None:
            return {
                'total_detections': 0,
                'class_counts': {},
                'avg_confidence': 0,
                'high_conf_detections': 0
            }
        
        classes = result.boxes.cls.cpu().numpy().astype(int)
        confidences = result.boxes.conf.cpu().numpy()
        
        # Count detections per class
        class_counts = {}
        for cls in classes:
            class_name = self.class_names[cls]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        # Calculate statistics
        stats = {
            'total_detections': len(classes),
            'class_counts': class_counts,
            'avg_confidence': float(np.mean(confidences)) if len(confidences) > 0 else 0,
            'high_conf_detections': int(np.sum(confidences > 0.5))
        }
        
        return stats
    
    def process_video(self, video_path, output_path, conf_threshold=0.25, iou_threshold=0.45):
        """Process video file and create annotated output"""
        cap = cv2.VideoCapture(str(video_path))
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Setup video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Make prediction
            results = self.model(frame, conf=conf_threshold, iou=iou_threshold, verbose=False)
            
            # Draw annotations
            annotated_frame = results[0].plot()
            
            # Write frame
            out.write(annotated_frame)
            frame_count += 1
            
            if frame_count % 30 == 0:
                print(f"Processed {frame_count} frames...")
        
        cap.release()
        out.release()
        print(f"Video processing completed. Output saved to: {output_path}")

def main():
    parser = argparse.ArgumentParser(description='Football Player Detection Inference')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--source', type=str, required=True, help='Path to image/video/directory')
    parser.add_argument('--output', type=str, help='Output directory for results')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.45, help='IoU threshold')
    parser.add_argument('--save-viz', action='store_true', help='Save visualization images')
    
    args = parser.parse_args()
    
    # Initialize inference
    inference = FootballPlayerInference(args.model)
    
    source_path = Path(args.source)
    output_dir = Path(args.output) if args.output else source_path.parent / 'results'
    output_dir.mkdir(exist_ok=True)
    
    if source_path.is_file():
        if source_path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
            # Single image
            print(f"Processing image: {source_path}")
            result = inference.predict_image(source_path, args.conf, args.iou)
            
            # Analyze predictions
            stats = inference.analyze_predictions(result)
            print(f"Detection Statistics: {stats}")
            
            # Visualize
            if args.save_viz:
                save_path = output_dir / f"{source_path.stem}_detected{source_path.suffix}"
                inference.visualize_predictions(source_path, result, save_path, show=False)
            else:
                inference.visualize_predictions(source_path, result)
                
        elif source_path.suffix.lower() in ['.mp4', '.avi', '.mov']:
            # Video file
            print(f"Processing video: {source_path}")
            output_path = output_dir / f"{source_path.stem}_detected.mp4"
            inference.process_video(source_path, output_path, args.conf, args.iou)
            
    elif source_path.is_dir():
        # Directory of images
        print(f"Processing directory: {source_path}")
        results = inference.predict_batch(source_path, args.conf, args.iou)
        
        total_stats = {'total_detections': 0, 'class_counts': {}}
        
        for img_path, result in results:
            stats = inference.analyze_predictions(result)
            total_stats['total_detections'] += stats['total_detections']
            
            for class_name, count in stats['class_counts'].items():
                total_stats['class_counts'][class_name] = total_stats['class_counts'].get(class_name, 0) + count
            
            if args.save_viz:
                save_path = output_dir / f"{img_path.stem}_detected{img_path.suffix}"
                inference.visualize_predictions(img_path, result, save_path, show=False)
        
        print(f"Batch Processing Complete!")
        print(f"Total Statistics: {total_stats}")

if __name__ == "__main__":
    main()