"""
Visualization tools for Football Player Detection dataset and model predictions
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import cv2
from PIL import Image
import matplotlib.patches as patches
import random
from collections import Counter
import argparse

class FootballDatasetVisualizer:
    def __init__(self, dataset_root):
        self.dataset_root = Path(dataset_root)
        self.class_names = ['player', 'referee', 'goalkeeper', 'ball']
        self.colors = {
            'player': (0, 255, 0),      # Green
            'referee': (255, 255, 0),   # Yellow  
            'goalkeeper': (255, 0, 0),  # Red
            'ball': (0, 0, 255)         # Blue
        }
    
    def load_annotations(self, split='train'):
        """Load annotations from CSV file"""
        csv_path = self.dataset_root / split / '_annotations.csv'
        if not csv_path.exists():
            raise FileNotFoundError(f"Annotations file not found: {csv_path}")
        
        df = pd.read_csv(csv_path)
        return df
    
    def analyze_dataset_statistics(self):
        """Analyze and visualize dataset statistics"""
        print("DATASET STATISTICS ANALYSIS")
        print("="*50)
        
        # Load all splits
        splits_data = {}
        for split in ['train', 'valid', 'test']:
            try:
                df = self.load_annotations(split)
                splits_data[split] = df
                print(f"{split.upper()} set: {len(df)} annotations, {df['filename'].nunique()} images")
            except FileNotFoundError:
                print(f"{split.upper()} set: Not found")
        
        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Football Player Detection Dataset Analysis', fontsize=16)
        
        # 1. Dataset split distribution
        split_counts = {split: len(df) for split, df in splits_data.items()}
        axes[0, 0].pie(split_counts.values(), labels=split_counts.keys(), autopct='%1.1f%%')
        axes[0, 0].set_title('Dataset Split Distribution (Annotations)')
        
        # 2. Class distribution across all splits
        all_classes = []
        for df in splits_data.values():
            all_classes.extend(df['class'].tolist())
        
        class_counts = Counter(all_classes)
        axes[0, 1].bar(class_counts.keys(), class_counts.values(), 
                      color=[np.array(self.colors[cls])/255 for cls in class_counts.keys()])
        axes[0, 1].set_title('Class Distribution (All Splits)')
        axes[0, 1].set_ylabel('Number of Annotations')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. Class distribution per split
        class_split_data = []
        for split, df in splits_data.items():
            for cls in self.class_names:
                count = len(df[df['class'] == cls])
                class_split_data.append({'Split': split, 'Class': cls, 'Count': count})
        
        df_class_split = pd.DataFrame(class_split_data)
        pivot_df = df_class_split.pivot(index='Class', columns='Split', values='Count').fillna(0)
        
        pivot_df.plot(kind='bar', ax=axes[1, 0], width=0.8)
        axes[1, 0].set_title('Class Distribution by Split')
        axes[1, 0].set_ylabel('Number of Annotations')
        axes[1, 0].legend(title='Split')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 4. Bounding box size distribution
        if 'train' in splits_data:
            df_train = splits_data['train']
            df_train['bbox_width'] = df_train['xmax'] - df_train['xmin']
            df_train['bbox_height'] = df_train['ymax'] - df_train['ymin']
            df_train['bbox_area'] = df_train['bbox_width'] * df_train['bbox_height']
            
            axes[1, 1].hist(df_train['bbox_area'], bins=50, alpha=0.7, edgecolor='black')
            axes[1, 1].set_title('Bounding Box Area Distribution (Training Set)')
            axes[1, 1].set_xlabel('Bounding Box Area (pixels²)')
            axes[1, 1].set_ylabel('Frequency')
        
        plt.tight_layout()
        plt.show()
        
        return splits_data
    
    def visualize_sample_images(self, split='train', num_samples=6):
        """Visualize sample images with annotations"""
        df = self.load_annotations(split)
        
        # Get unique images
        unique_images = df['filename'].unique()
        sample_images = random.sample(list(unique_images), min(num_samples, len(unique_images)))
        
        # Create subplot grid
        cols = 3
        rows = (len(sample_images) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(15, 5*rows))
        if rows == 1:
            axes = axes.reshape(1, -1)
        
        for idx, img_name in enumerate(sample_images):
            row = idx // cols
            col = idx % cols
            ax = axes[row, col] if rows > 1 else axes[col]
            
            # Load image
            img_path = self.dataset_root / split / img_name
            if img_path.exists():
                image = cv2.imread(str(img_path))
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                ax.imshow(image)
                ax.set_title(f'{img_name}')
                ax.axis('off')
                
                # Get annotations for this image
                img_annotations = df[df['filename'] == img_name]
                
                # Draw bounding boxes
                for _, row in img_annotations.iterrows():
                    x1, y1, x2, y2 = row['xmin'], row['ymin'], row['xmax'], row['ymax']
                    width = x2 - x1
                    height = y2 - y1
                    class_name = row['class']
                    
                    # Get color for class
                    color = np.array(self.colors[class_name]) / 255.0
                    
                    # Draw bounding box
                    rect = patches.Rectangle(
                        (x1, y1), width, height,
                        linewidth=2, edgecolor=color, facecolor='none'
                    )
                    ax.add_patch(rect)
                    
                    # Add label
                    ax.text(
                        x1, y1 - 5, class_name,
                        bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.7),
                        fontsize=8, color='white', weight='bold'
                    )
            else:
                ax.text(0.5, 0.5, f'Image not found:\n{img_name}', 
                       ha='center', va='center', transform=ax.transAxes)
                ax.axis('off')
        
        # Hide empty subplots
        for idx in range(len(sample_images), rows * cols):
            row = idx // cols
            col = idx % cols
            ax = axes[row, col] if rows > 1 else axes[col]
            ax.axis('off')
        
        plt.suptitle(f'Sample Images from {split.upper()} Set', fontsize=16)
        plt.tight_layout()
        plt.show()
    
    def analyze_class_characteristics(self, split='train'):
        """Analyze characteristics of each class"""
        df = self.load_annotations(split)
        
        # Calculate bounding box properties
        df['bbox_width'] = df['xmax'] - df['xmin']
        df['bbox_height'] = df['ymax'] - df['ymin']
        df['bbox_area'] = df['bbox_width'] * df['bbox_height']
        df['aspect_ratio'] = df['bbox_width'] / df['bbox_height']
        
        # Create analysis plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'Class Characteristics Analysis ({split.upper()} Set)', fontsize=16)
        
        # 1. Bounding box area by class
        class_areas = [df[df['class'] == cls]['bbox_area'].values for cls in self.class_names]
        axes[0, 0].boxplot(class_areas, labels=self.class_names)
        axes[0, 0].set_title('Bounding Box Area Distribution by Class')
        axes[0, 0].set_ylabel('Area (pixels²)')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. Aspect ratio by class
        class_ratios = [df[df['class'] == cls]['aspect_ratio'].values for cls in self.class_names]
        axes[0, 1].boxplot(class_ratios, labels=self.class_names)
        axes[0, 1].set_title('Aspect Ratio Distribution by Class')
        axes[0, 1].set_ylabel('Width/Height Ratio')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. Width distribution
        for cls in self.class_names:
            class_data = df[df['class'] == cls]
            axes[1, 0].hist(class_data['bbox_width'], alpha=0.6, label=cls, bins=30)
        axes[1, 0].set_title('Bounding Box Width Distribution')
        axes[1, 0].set_xlabel('Width (pixels)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].legend()
        
        # 4. Height distribution
        for cls in self.class_names:
            class_data = df[df['class'] == cls]
            axes[1, 1].hist(class_data['bbox_height'], alpha=0.6, label=cls, bins=30)
        axes[1, 1].set_title('Bounding Box Height Distribution')
        axes[1, 1].set_xlabel('Height (pixels)')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.show()
        
        # Print statistics
        print("\nCLASS CHARACTERISTICS SUMMARY")
        print("="*50)
        for cls in self.class_names:
            class_data = df[df['class'] == cls]
            if len(class_data) > 0:
                print(f"\n{cls.upper()}:")
                print(f"  Count: {len(class_data)}")
                print(f"  Avg Area: {class_data['bbox_area'].mean():.1f} ± {class_data['bbox_area'].std():.1f}")
                print(f"  Avg Width: {class_data['bbox_width'].mean():.1f} ± {class_data['bbox_width'].std():.1f}")
                print(f"  Avg Height: {class_data['bbox_height'].mean():.1f} ± {class_data['bbox_height'].std():.1f}")
                print(f"  Avg Aspect Ratio: {class_data['aspect_ratio'].mean():.2f} ± {class_data['aspect_ratio'].std():.2f}")
    
    def create_annotation_heatmap(self, split='train'):
        """Create heatmap showing annotation density across image"""
        df = self.load_annotations(split)
        
        # Assume standard image size (you might want to read actual image sizes)
        img_width, img_height = 1920, 1080
        
        # Create heatmap grid
        grid_size = 50
        heatmap = np.zeros((img_height // grid_size, img_width // grid_size))
        
        # Calculate center points of bounding boxes
        df['center_x'] = (df['xmin'] + df['xmax']) / 2
        df['center_y'] = (df['ymin'] + df['ymax']) / 2
        
        # Populate heatmap
        for _, row in df.iterrows():
            grid_x = int(row['center_x'] // grid_size)
            grid_y = int(row['center_y'] // grid_size)
            
            if 0 <= grid_x < heatmap.shape[1] and 0 <= grid_y < heatmap.shape[0]:
                heatmap[grid_y, grid_x] += 1
        
        # Plot heatmap
        plt.figure(figsize=(12, 8))
        sns.heatmap(heatmap, cmap='hot', cbar_kws={'label': 'Annotation Density'})
        plt.title(f'Annotation Density Heatmap ({split.upper()} Set)')
        plt.xlabel('Image Width (grid cells)')
        plt.ylabel('Image Height (grid cells)')
        plt.show()

def main():
    parser = argparse.ArgumentParser(description='Visualize Football Player Detection Dataset')
    parser.add_argument('--dataset', type=str, required=True, help='Path to dataset root directory')
    parser.add_argument('--split', type=str, default='train', choices=['train', 'valid', 'test'], 
                       help='Dataset split to visualize')
    parser.add_argument('--samples', type=int, default=6, help='Number of sample images to show')
    parser.add_argument('--analysis', type=str, nargs='+', 
                       choices=['stats', 'samples', 'characteristics', 'heatmap', 'all'],
                       default=['all'], help='Types of analysis to perform')
    
    args = parser.parse_args()
    
    # Initialize visualizer
    visualizer = FootballDatasetVisualizer(args.dataset)
    
    # Perform requested analysis
    if 'all' in args.analysis or 'stats' in args.analysis:
        print("Analyzing dataset statistics...")
        visualizer.analyze_dataset_statistics()
    
    if 'all' in args.analysis or 'samples' in args.analysis:
        print(f"Visualizing sample images from {args.split} set...")
        visualizer.visualize_sample_images(args.split, args.samples)
    
    if 'all' in args.analysis or 'characteristics' in args.analysis:
        print(f"Analyzing class characteristics for {args.split} set...")
        visualizer.analyze_class_characteristics(args.split)
    
    if 'all' in args.analysis or 'heatmap' in args.analysis:
        print(f"Creating annotation heatmap for {args.split} set...")
        visualizer.create_annotation_heatmap(args.split)

if __name__ == "__main__":
    main()