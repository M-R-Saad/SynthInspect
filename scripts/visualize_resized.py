import os
import cv2
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt
from pathlib import Path
import random


def parse_annotation(xml_path):
    """
    Parse XML annotation file and extract bounding boxes.
    
    Args:
        xml_path: Path to XML annotation file
        
    Returns:
        List of bounding boxes [(xmin, ymin, xmax, ymax, label), ...]
    """
    try:
        tree = ET.parse(str(xml_path))
        root = tree.getroot()
        
        boxes = []
        for obj in root.findall('object'):
            name = obj.find('name').text
            bndbox = obj.find('bndbox')
            
            xmin = int(float(bndbox.find('xmin').text))
            ymin = int(float(bndbox.find('ymin').text))
            xmax = int(float(bndbox.find('xmax').text))
            ymax = int(float(bndbox.find('ymax').text))
            
            boxes.append((xmin, ymin, xmax, ymax, name))
        
        return boxes
    except Exception as e:
        print(f"Error parsing annotation {xml_path}: {e}")
        return []


def draw_boxes(image, boxes, color=(0, 255, 0), thickness=2):
    """
    Draw bounding boxes on image.
    
    Args:
        image: Image array (BGR format)
        boxes: List of bounding boxes
        color: Box color (BGR)
        thickness: Line thickness
        
    Returns:
        Image with drawn boxes
    """
    img_copy = image.copy()
    
    for box in boxes:
        xmin, ymin, xmax, ymax, label = box
        cv2.rectangle(img_copy, (xmin, ymin), (xmax, ymax), color, thickness)
        
        # Add label
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img_copy, (xmin, ymin - label_size[1] - 5), 
                     (xmin + label_size[0], ymin), color, -1)
        cv2.putText(img_copy, label, (xmin, ymin - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return img_copy


def visualize_comparison(original_img_path, original_xml_path, 
                        resized_img_path, resized_xml_path):
    """
    Visualize original and resized image with bounding boxes side by side.
    
    Args:
        original_img_path: Path to original image
        original_xml_path: Path to original annotation
        resized_img_path: Path to resized image
        resized_xml_path: Path to resized annotation
        
    Returns:
        Tuple of (fig, axes) for plotting
    """
    # Read images
    orig_img = cv2.imread(str(original_img_path))
    resized_img = cv2.imread(str(resized_img_path))
    
    if orig_img is None or resized_img is None:
        print(f"Failed to read images")
        return None, None
    
    # Convert BGR to RGB for matplotlib
    orig_img = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
    resized_img = cv2.cvtColor(resized_img, cv2.COLOR_BGR2RGB)
    
    # Parse annotations
    orig_boxes = parse_annotation(original_xml_path)
    resized_boxes = parse_annotation(resized_xml_path)
    
    # Draw boxes
    orig_img_with_boxes = draw_boxes(orig_img, orig_boxes, color=(0, 255, 0), thickness=3)
    resized_img_with_boxes = draw_boxes(resized_img, resized_boxes, color=(0, 255, 0), thickness=2)
    
    return orig_img_with_boxes, resized_img_with_boxes, orig_boxes, resized_boxes


def visualize_samples(one_per_class=True, num_samples=3, defect_type=None, random_seed=42):
    """
    Visualize comparison of original and resized images.
    
    Args:
        one_per_class: If True, show one sample per defect type
        num_samples: Number of samples to visualize (ignored if one_per_class=True)
        defect_type: Specific defect type to visualize (None for all)
        random_seed: Random seed for reproducibility
    """
    # Set up paths
    project_root = Path(__file__).parent.parent
    raw_images_dir = project_root / 'data' / 'raw' / 'images'
    raw_annotations_dir = project_root / 'data' / 'raw' / 'Annotations'
    processed_images_dir = project_root / 'data' / 'processed' / 'images'
    processed_annotations_dir = project_root / 'data' / 'processed' / 'Annotations'
    
    # Get defect types
    defect_types = [d for d in os.listdir(raw_images_dir) 
                   if os.path.isdir(raw_images_dir / d)]
    
    if defect_type and defect_type in defect_types:
        defect_types = [defect_type]
    
    # Collect samples per defect type
    samples_by_type = {}
    for dtype in defect_types:
        images_folder = raw_images_dir / dtype
        image_files = [f for f in os.listdir(images_folder) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        samples_by_type[dtype] = []
        for img_file in image_files:
            annotation_file = os.path.splitext(img_file)[0] + '.xml'
            
            original_img_path = raw_images_dir / dtype / img_file
            original_xml_path = raw_annotations_dir / dtype / annotation_file
            resized_img_path = processed_images_dir / dtype / img_file
            resized_xml_path = processed_annotations_dir / dtype / annotation_file
            
            # Check if all files exist
            if all([os.path.exists(p) for p in [original_img_path, original_xml_path, 
                                                 resized_img_path, resized_xml_path]]):
                samples_by_type[dtype].append({
                    'defect_type': dtype,
                    'filename': img_file,
                    'original_img': original_img_path,
                    'original_xml': original_xml_path,
                    'resized_img': resized_img_path,
                    'resized_xml': resized_xml_path
                })
    
    # Select samples
    random.seed(random_seed)
    samples = []
    
    if one_per_class:
        # Pick one random sample from each defect type
        for dtype in sorted(samples_by_type.keys()):
            if samples_by_type[dtype]:
                samples.append(random.choice(samples_by_type[dtype]))
    else:
        # Sample random images from all samples
        all_samples = []
        for dtype_samples in samples_by_type.values():
            all_samples.extend(dtype_samples)
        
        if not all_samples:
            print("No samples found with both original and processed files!")
            return
        
        samples = random.sample(all_samples, min(num_samples, len(all_samples)))
    
    if not samples:
        print("No samples found with both original and processed files!")
        return
    
    num_samples = len(samples)
    
    # Create visualization - show one at a time
    for idx, sample in enumerate(samples):
        print(f"\n{'='*60}")
        print(f"Showing sample {idx+1}/{len(samples)}")
        print(f"Defect Type: {sample['defect_type']}")
        print(f"Filename: {sample['filename']}")
        print(f"{'='*60}")
        
        orig_img, resized_img, orig_boxes, resized_boxes = visualize_comparison(
            sample['original_img'], sample['original_xml'],
            sample['resized_img'], sample['resized_xml']
        )
        
        if orig_img is None:
            continue
        
        # Create figure for this sample
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Original image
        axes[0].imshow(orig_img)
        axes[0].set_title(f"Original - {sample['defect_type']}\n"
                         f"{sample['filename']}\n"
                         f"Size: {orig_img.shape[1]}x{orig_img.shape[0]}\n"
                         f"Boxes: {len(orig_boxes)}", fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        # Resized image
        axes[1].imshow(resized_img)
        axes[1].set_title(f"Resized - {sample['defect_type']}\n"
                         f"{sample['filename']}\n"
                         f"Size: {resized_img.shape[1]}x{resized_img.shape[0]}\n"
                         f"Boxes: {len(resized_boxes)}", fontsize=12, fontweight='bold')
        axes[1].axis('off')
        
        plt.tight_layout()
        
        # Print box coordinates comparison
        print(f"\nOriginal boxes: {len(orig_boxes)}")
        for i, box in enumerate(orig_boxes[:3]):  # Show first 3 boxes
            print(f"  Box {i+1}: ({box[0]}, {box[1]}, {box[2]}, {box[3]}) - {box[4]}")
        
        print(f"\nResized boxes: {len(resized_boxes)}")
        for i, box in enumerate(resized_boxes[:3]):  # Show first 3 boxes
            print(f"  Box {i+1}: ({box[0]}, {box[1]}, {box[2]}, {box[3]}) - {box[4]}")
        
        print(f"\nClose the window to see the next image...")
        plt.show()
    
    print(f"\n{'='*60}")
    print(f"Visualization complete! Showed {len(samples)} samples.")
    print(f"{'='*60}")


def main():
    """Main function to run visualization."""
    print("=" * 60)
    print("Image Resizing Visualization")
    print("=" * 60)
    print("\nThis script compares original and resized images with their")
    print("bounding box annotations side by side.\n")
    
    # Visualize 1 sample per defect class
    visualize_samples(one_per_class=True, random_seed=42)
    
    # Uncomment below to visualize random samples instead
    # visualize_samples(one_per_class=False, num_samples=3, random_seed=42)
    
    # Uncomment below to visualize specific defect type
    # visualize_samples(one_per_class=False, num_samples=3, defect_type='Missing_hole')


if __name__ == "__main__":
    main()
