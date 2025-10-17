"""
Real-time Football Player Detection using trained YOLOv8 model
Supports webcam and video file input with live visualization
"""

import cv2
import numpy as np
import time
from pathlib import Path
from ultralytics import YOLO
import argparse

class RealTimeFootballDetection:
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
        
        # Performance tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
        # Detection statistics
        self.frame_stats = {'players': 0, 'referees': 0, 'goalkeepers': 0, 'balls': 0}
    
    def update_fps(self):
        """Update FPS calculation"""
        self.fps_counter += 1
        if self.fps_counter >= 30:  # Update every 30 frames
            end_time = time.time()
            self.current_fps = self.fps_counter / (end_time - self.fps_start_time)
            self.fps_counter = 0
            self.fps_start_time = time.time()
    
    def analyze_frame(self, results):
        """Analyze detection results for current frame"""
        stats = {'players': 0, 'referees': 0, 'goalkeepers': 0, 'balls': 0}
        
        if results.boxes is not None:
            for box in results.boxes:
                class_id = int(box.cls[0])
                if class_id == 0:
                    stats['players'] += 1
                elif class_id == 1:
                    stats['referees'] += 1
                elif class_id == 2:
                    stats['goalkeepers'] += 1
                elif class_id == 3:
                    stats['balls'] += 1
        
        self.frame_stats = stats
        return stats
    
    def draw_detections(self, frame, results):
        """Draw detection boxes and labels with smaller, cleaner annotations"""
        if results.boxes is not None:
            for box in results.boxes:
                # Get box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # Get class and confidence
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                
                # Get color and label
                color = self.colors.get(class_id, (255, 255, 255))
                label = self.class_names.get(class_id, 'unknown')
                
                # Draw bounding box with thinner lines
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
                
                # Create smaller label
                label_text = f"{label} {confidence:.2f}"
                
                # Calculate text size for smaller font
                font_scale = 0.4
                thickness = 1
                (text_width, text_height), baseline = cv2.getTextSize(
                    label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
                )
                
                # Draw label background (smaller)
                label_y = y1 - 5 if y1 - 5 > text_height else y1 + text_height + 5
                cv2.rectangle(frame, 
                            (x1, label_y - text_height - 2), 
                            (x1 + text_width + 4, label_y + 2), 
                            color, -1)
                
                # Draw label text (smaller)
                cv2.putText(frame, label_text, (x1 + 2, label_y - 2), 
                           cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness)
        
        return frame
    
    def draw_info_overlay(self, frame):
        """Draw information overlay on frame"""
        height, width = frame.shape[:2]
        
        # Create semi-transparent overlay (smaller)
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (300, 120), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Draw text information (smaller font)
        y_offset = 30
        cv2.putText(frame, f"FPS: {self.current_fps:.1f}", (20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        y_offset += 20
        cv2.putText(frame, f"Players: {self.frame_stats['players']}", (20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        
        y_offset += 18
        cv2.putText(frame, f"Referees: {self.frame_stats['referees']}", (20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        
        y_offset += 18
        cv2.putText(frame, f"Goalkeepers: {self.frame_stats['goalkeepers']}", (20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
        
        y_offset += 18
        cv2.putText(frame, f"Balls: {self.frame_stats['balls']}", (20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        
        # Instructions (smaller)
        cv2.putText(frame, "Press 'q' to quit, 's' to save frame", (20, height - 15), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        return frame
    
    def process_webcam(self, conf_threshold=0.25, iou_threshold=0.45, save_frames=False):
        """Process webcam feed in real-time"""
        cap = cv2.VideoCapture(0)  # Use default webcam
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        # Set webcam properties for better performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("Starting real-time football detection...")
        print("Press 'q' to quit, 's' to save current frame")
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame from webcam")
                break
            
            # Run inference
            results = self.model(frame, conf=conf_threshold, iou=iou_threshold, verbose=False)[0]
            
            # Analyze detections
            self.analyze_frame(results)
            
            # Draw detections with custom smaller annotations
            annotated_frame = self.draw_detections(frame.copy(), results)
            
            # Add information overlay
            annotated_frame = self.draw_info_overlay(annotated_frame)
            
            # Update FPS
            self.update_fps()
            
            # Display frame
            cv2.imshow('Real-time Football Detection', annotated_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s') and save_frames:
                filename = f"frame_{frame_count:06d}.jpg"
                cv2.imwrite(filename, annotated_frame)
                print(f"Saved frame: {filename}")
            
            frame_count += 1
        
        cap.release()
        cv2.destroyAllWindows()
        print("Real-time detection stopped")
    
    def process_video_realtime(self, video_path, conf_threshold=0.25, iou_threshold=0.45, save_output=False):
        """Process video file with real-time visualization and improved frame rate"""
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            print(f"Error: Could not open video file {video_path}")
            return
        
        # Get video properties
        original_fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Processing video: {video_path}")
        print(f"Resolution: {width}x{height}, Original FPS: {original_fps}, Total frames: {total_frames}")
        
        # Setup video writer if saving output
        out = None
        if save_output:
            output_path = Path(video_path).parent / f"{Path(video_path).stem}_detected.mp4"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(str(output_path), fourcc, original_fps, (width, height))
        
        # Improved frame timing - target higher playback FPS
        target_fps = min(30, original_fps * 1.5)  # Play at 1.5x speed or max 30 FPS
        frame_delay = 1.0 / target_fps
        
        print(f"Playing at {target_fps} FPS for smoother experience")
        print("Press 'q' to quit, 'p' to pause/resume, 's' to save frame")
        
        frame_count = 0
        paused = False
        last_time = time.time()
        
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    print("Video processing completed")
                    break
                
                # Run inference
                results = self.model(frame, conf=conf_threshold, iou=iou_threshold, verbose=False)[0]
                
                # Analyze detections
                self.analyze_frame(results)
                
                # Draw detections with custom smaller annotations
                annotated_frame = self.draw_detections(frame.copy(), results)
                
                # Add information overlay
                annotated_frame = self.draw_info_overlay(annotated_frame)
                
                # Add progress bar (smaller)
                progress = frame_count / total_frames
                bar_width = width - 40
                cv2.rectangle(annotated_frame, (20, height - 30), (20 + bar_width, height - 20), (50, 50, 50), -1)
                cv2.rectangle(annotated_frame, (20, height - 30), (20 + int(bar_width * progress), height - 20), (0, 255, 0), -1)
                cv2.putText(annotated_frame, f"Progress: {progress*100:.1f}%", (20, height - 35), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                # Save frame if output is enabled
                if out is not None:
                    out.write(annotated_frame)
                
                frame_count += 1
            
            # Display frame
            cv2.imshow('Real-time Football Detection - Video', annotated_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                paused = not paused
                print("Paused" if paused else "Resumed")
            elif key == ord('s'):
                filename = f"video_frame_{frame_count:06d}.jpg"
                cv2.imwrite(filename, annotated_frame)
                print(f"Saved frame: {filename}")
            
            # Improved timing - less aggressive sleep
            if not paused:
                current_time = time.time()
                elapsed = current_time - last_time
                if elapsed < frame_delay:
                    sleep_time = max(0.001, frame_delay - elapsed)  # Minimum 1ms sleep
                    time.sleep(sleep_time)
                last_time = time.time()
        
        cap.release()
        if out is not None:
            out.release()
            print(f"Output video saved to: {output_path}")
        cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser(description='Real-time Football Player Detection')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--source', type=str, default='webcam', help='Source: "webcam" or path to video file')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.45, help='IoU threshold')
    parser.add_argument('--save-frames', action='store_true', help='Enable frame saving with "s" key')
    parser.add_argument('--save-output', action='store_true', help='Save processed video output')
    
    args = parser.parse_args()
    
    # Initialize real-time detector
    detector = RealTimeFootballDetection(args.model)
    
    if args.source.lower() == 'webcam':
        # Process webcam
        detector.process_webcam(args.conf, args.iou, args.save_frames)
    else:
        # Process video file
        video_path = Path(args.source)
        if video_path.exists():
            detector.process_video_realtime(video_path, args.conf, args.iou, args.save_output)
        else:
            print(f"Error: Video file {video_path} not found")

if __name__ == "__main__":
    main()