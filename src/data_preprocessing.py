"""
Data preprocessing script for Football Player Detection Dataset
Converts CSV annotations to YOLO format and organizes dataset structure
"""

import os
import pandas as pd
import shutil
from pathlib import Path
import yaml

class FootballDataPreprocessor:
    def __init__(self, dataset_path):
        self.dataset_path = Path(dataset_path)
        self.class_mapping = {
            'player': 0,
            'referee': 1,
            'goalkeeper': 2,
            'ball': 3
        }
        
    def csv_to_yolo(self, csv_file, output_dir, image_width=1920, image_height=1080):
        """Convert CSV annotations to YOLO format"""
        df = pd.read_csv(csv_file)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Group by filename
        grouped = df.groupby('filename')
        
        for filename, group in grouped:
            # Create corresponding label file
            label_filename = filename.replace('.jpg', '.txt')
            label_path = output_dir / label_filename
            
            with open(label_path, 'w') as f:
                for _, row in group.iterrows():
                    # Convert to YOLO format (normalized coordinates)
                    x_center = (row['xmin'] + row['xmax']) / 2 / image_width
                    y_center = (row['ymin'] + row['ymax']) / 2 / image_height
                    width = (row['xmax'] - row['xmin']) / image_width
                    height = (row['ymax'] - row['ymin']) / image_height
                    
                    class_id = self.class_mapping[row['class']]
                    
                    # Write YOLO format: class_id x_center y_center width height
                    f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
    
    def organize_dataset(self):
        """Organize dataset into YOLO structure"""
        splits = ['train', 'valid', 'test']
        
        for split in splits:
            # Create directories
            images_dir = self.dataset_path / split / 'images'
            labels_dir = self.dataset_path / split / 'labels'
            images_dir.mkdir(parents=True, exist_ok=True)
            labels_dir.mkdir(parents=True, exist_ok=True)
            
            # Move images to images folder
            split_dir = self.dataset_path / split
            for img_file in split_dir.glob('*.jpg'):
                if img_file.parent.name != 'images':
                    shutil.move(str(img_file), str(images_dir / img_file.name))
            
            # Convert annotations
            csv_file = split_dir / '_annotations.csv'
            if csv_file.exists():
                self.csv_to_yolo(csv_file, labels_dir)
                print(f"Converted {split} annotations to YOLO format")
    
    def create_dataset_yaml(self):
        """Create dataset configuration file"""
        config = {
            'path': str(self.dataset_path.absolute()),
            'train': 'train/images',
            'val': 'valid/images',
            'test': 'test/images',
            'names': {v: k for k, v in self.class_mapping.items()},
            'nc': len(self.class_mapping)
        }
        
        with open(self.dataset_path / 'dataset.yaml', 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        print("Created dataset.yaml configuration file")
    
    def get_dataset_stats(self):
        """Get dataset statistics"""
        stats = {}
        splits = ['train', 'valid', 'test']
        
        for split in splits:
            csv_file = self.dataset_path / split / '_annotations.csv'
            if csv_file.exists():
                df = pd.read_csv(csv_file)
                stats[split] = {
                    'images': df['filename'].nunique(),
                    'annotations': len(df),
                    'classes': df['class'].value_counts().to_dict()
                }
        
        return stats

def main():
    # Initialize preprocessor
    dataset_path = Path(__file__).parent.parent
    preprocessor = FootballDataPreprocessor(dataset_path)
    
    print("Starting data preprocessing...")
    
    # Get initial stats
    print("\nDataset Statistics:")
    stats = preprocessor.get_dataset_stats()
    for split, data in stats.items():
        print(f"\n{split.upper()}:")
        print(f"  Images: {data['images']}")
        print(f"  Annotations: {data['annotations']}")
        print(f"  Classes: {data['classes']}")
    
    # Organize dataset
    print("\nOrganizing dataset structure...")
    preprocessor.organize_dataset()
    
    # Create dataset config
    print("\nCreating dataset configuration...")
    preprocessor.create_dataset_yaml()
    
    print("\nData preprocessing completed successfully!")

if __name__ == "__main__":
    main()