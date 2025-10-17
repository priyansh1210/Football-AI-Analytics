"""
YouTube Video Testing Script for Football Detection
Helps test the real-time detection system with downloaded YouTube videos.
"""

import os
import argparse
from pathlib import Path
import subprocess
import sys

def check_video_file(video_path):
    """Check if video file exists and is valid"""
    if not os.path.exists(video_path):
        print(f"❌ Video file not found: {video_path}")
        return False
    
    # Check file size
    file_size = os.path.getsize(video_path) / (1024 * 1024)  # MB
    if file_size < 1:
        print(f"❌ Video file seems too small: {file_size:.2f} MB")
        return False
    
    print(f"✅ Video file found: {video_path} ({file_size:.2f} MB)")
    return True

def suggest_video_sources():
    """Suggest good YouTube sources for football videos"""
    print("\n🎥 Suggested YouTube sources for football videos:")
    print("=" * 50)
    
    suggestions = [
        {
            "type": "Match Highlights",
            "description": "Search for 'football match highlights' or 'soccer highlights'",
            "keywords": ["football highlights", "soccer highlights", "premier league highlights"]
        },
        {
            "type": "Training Sessions", 
            "description": "Search for 'football training' or 'soccer practice'",
            "keywords": ["football training", "soccer practice", "football drills"]
        },
        {
            "type": "Live Match Clips",
            "description": "Search for 'football match clips' or 'soccer game clips'",
            "keywords": ["football match", "soccer game", "football live"]
        },
        {
            "type": "Youth Football",
            "description": "Search for 'youth football' or 'kids soccer'",
            "keywords": ["youth football", "kids soccer", "junior football"]
        }
    ]
    
    for i, suggestion in enumerate(suggestions, 1):
        print(f"{i}. {suggestion['type']}")
        print(f"   Description: {suggestion['description']}")
        print(f"   Keywords: {', '.join(suggestion['keywords'])}")
        print()

def create_videos_directory():
    """Create a directory for downloaded videos"""
    videos_dir = Path("downloaded_videos")
    videos_dir.mkdir(exist_ok=True)
    print(f"📁 Videos directory ready: {videos_dir.absolute()}")
    return videos_dir

def test_video_with_realtime(video_path, model_path="runs/football_detection/weights/best.pt"):
    """Test a video with the real-time detection system"""
    print(f"\n🚀 Testing video with real-time detection...")
    print(f"Video: {video_path}")
    print(f"Model: {model_path}")
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        return False
    
    # Run real-time inference
    cmd = [
        sys.executable, "src/real_time_inference.py",
        "--model", model_path,
        "--source", video_path,
        "--save-output"
    ]
    
    print(f"Running command: {' '.join(cmd)}")
    print("\n" + "="*50)
    print("🎮 CONTROLS:")
    print("  'q' - Quit")
    print("  'p' - Pause/Resume") 
    print("  's' - Save current frame")
    print("  SPACE - Pause/Resume")
    print("="*50)
    
    try:
        result = subprocess.run(cmd, check=True)
        print("✅ Video testing completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error running video test: {e}")
        return False
    except KeyboardInterrupt:
        print("\n⏹️ Video testing interrupted by user")
        return True

def test_video_with_demo(video_path=None):
    """Test with the demo mode using test images"""
    print(f"\n🎬 Running demo mode with test images...")
    
    cmd = [sys.executable, "src/demo_realtime.py"]
    
    print(f"Running command: {' '.join(cmd)}")
    print("\n" + "="*50)
    print("🎮 DEMO CONTROLS:")
    print("  'q' - Quit demo")
    print("  'p' - Pause/Resume")
    print("  's' - Save current frame") 
    print("  'r' - Reset to first image")
    print("  '+' - Increase speed")
    print("  '-' - Decrease speed")
    print("="*50)
    
    try:
        result = subprocess.run(cmd, check=True)
        print("✅ Demo completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error running demo: {e}")
        return False
    except KeyboardInterrupt:
        print("\n⏹️ Demo interrupted by user")
        return True

def main():
    parser = argparse.ArgumentParser(description='Test Football Detection with YouTube Videos')
    parser.add_argument('--video', type=str, help='Path to downloaded video file')
    parser.add_argument('--model', type=str, 
                       default='runs/football_detection/weights/best.pt',
                       help='Path to trained model')
    parser.add_argument('--demo', action='store_true',
                       help='Run demo mode with test images instead')
    parser.add_argument('--suggest', action='store_true',
                       help='Show suggested YouTube sources')
    
    args = parser.parse_args()
    
    print("🏈 Football Detection - YouTube Video Tester")
    print("=" * 50)
    
    # Create videos directory
    videos_dir = create_videos_directory()
    
    if args.suggest:
        suggest_video_sources()
        return
    
    if args.demo:
        return test_video_with_demo()
    
    if args.video:
        if check_video_file(args.video):
            return test_video_with_realtime(args.video, args.model)
        else:
            return False
    
    # Interactive mode
    print("\n🎯 Choose testing mode:")
    print("1. Test with downloaded video file")
    print("2. Run demo with test images")
    print("3. Show YouTube video suggestions")
    
    while True:
        try:
            choice = input("\nEnter your choice (1-3): ").strip()
            
            if choice == "1":
                video_path = input("Enter path to your downloaded video: ").strip()
                if video_path and check_video_file(video_path):
                    return test_video_with_realtime(video_path, args.model)
                else:
                    print("Please provide a valid video file path.")
                    continue
                    
            elif choice == "2":
                return test_video_with_demo()
                
            elif choice == "3":
                suggest_video_sources()
                continue
                
            else:
                print("Please enter 1, 2, or 3")
                continue
                
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            return True

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        sys.exit(1)