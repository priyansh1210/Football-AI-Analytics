"""
Quick launcher for real-time football detection
"""

import subprocess
import sys
from pathlib import Path

def main():
    model_path = "runs/football_detection/weights/best.pt"
    
    print("🏈 Real-time Football Detection Launcher")
    print("=" * 50)
    print("1. Webcam (live camera)")
    print("2. Video file")
    print("3. Exit")
    
    choice = input("\nSelect option (1-3): ").strip()
    
    if choice == "1":
        print("\n🎥 Starting webcam detection...")
        print("Controls:")
        print("- Press 'q' to quit")
        print("- Press 's' to save current frame")
        
        cmd = [
            sys.executable, "src/real_time_inference.py",
            "--model", model_path,
            "--source", "webcam",
            "--save-frames"
        ]
        
    elif choice == "2":
        video_path = input("Enter path to video file: ").strip()
        if not Path(video_path).exists():
            print(f"❌ Error: Video file '{video_path}' not found!")
            return
        
        save_output = input("Save processed video? (y/n): ").strip().lower() == 'y'
        
        print(f"\n🎬 Starting video processing: {video_path}")
        print("Controls:")
        print("- Press 'q' to quit")
        print("- Press 'p' to pause/resume")
        print("- Press 's' to save current frame")
        
        cmd = [
            sys.executable, "src/real_time_inference.py",
            "--model", model_path,
            "--source", video_path
        ]
        
        if save_output:
            cmd.append("--save-output")
            
    elif choice == "3":
        print("👋 Goodbye!")
        return
    else:
        print("❌ Invalid choice!")
        return
    
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ Error running detection: {e}")
    except KeyboardInterrupt:
        print("\n⏹️ Detection stopped by user")

if __name__ == "__main__":
    main()