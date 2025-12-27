import os
import cv2
import xml.etree.ElementTree as ET
from pathlib import Path
from tqdm import tqdm

class ImageAnnotationResizer:
    """Resize images and scale their corresponding annotations."""
    
    def __init__(self, target_size=(512, 512)):
        """
        Initialize resizer with target size.
        
        Args:
            target_size: Tuple of (width, height) for resized images
        """
        self.target_width, self.target_height = target_size
        
    def resize_image(self, image_path, output_path):
        """
        Resize image to target size.
        
        Args:
            image_path: Path to input image
            output_path: Path to save resized image
            
        Returns:
            Tuple of (original_width, original_height) or None if failed
        """
        try:
            # Read image
            img = cv2.imread(str(image_path))
            if img is None:
                print(f"Failed to read image: {image_path}")
                return None
            
            # Get original dimensions
            orig_height, orig_width = img.shape[:2]
            
            # Resize image
            resized_img = cv2.resize(img, (self.target_width, self.target_height), 
                                     interpolation=cv2.INTER_LINEAR)
            
            # Save resized image
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            cv2.imwrite(str(output_path), resized_img)
            
            return orig_width, orig_height
            
        except Exception as e:
            print(f"Error resizing image {image_path}: {e}")
            return None
    
    def scale_annotation(self, xml_path, output_path, orig_width, orig_height):
        """
        Scale bounding box coordinates in XML annotation.
        
        Args:
            xml_path: Path to input XML annotation
            output_path: Path to save scaled annotation
            orig_width: Original image width
            orig_height: Original image height
        """
        try:
            # Parse XML
            tree = ET.parse(str(xml_path))
            root = tree.getroot()
            
            # Calculate scaling factors
            width_scale = self.target_width / orig_width
            height_scale = self.target_height / orig_height
            
            # Update image size in XML
            size_elem = root.find('size')
            if size_elem is not None:
                width_elem = size_elem.find('width')
                height_elem = size_elem.find('height')
                if width_elem is not None:
                    width_elem.text = str(self.target_width)
                if height_elem is not None:
                    height_elem.text = str(self.target_height)
            
            # Update all bounding boxes
            for obj in root.findall('object'):
                bndbox = obj.find('bndbox')
                if bndbox is not None:
                    # Scale coordinates
                    xmin = bndbox.find('xmin')
                    ymin = bndbox.find('ymin')
                    xmax = bndbox.find('xmax')
                    ymax = bndbox.find('ymax')
                    
                    if all([xmin is not None, ymin is not None, xmax is not None, ymax is not None]):
                        xmin.text = str(int(float(xmin.text) * width_scale))
                        ymin.text = str(int(float(ymin.text) * height_scale))
                        xmax.text = str(int(float(xmax.text) * width_scale))
                        ymax.text = str(int(float(ymax.text) * height_scale))
            
            # Save scaled annotation
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            tree.write(str(output_path), encoding='utf-8', xml_declaration=True)
            
        except Exception as e:
            print(f"Error scaling annotation {xml_path}: {e}")
    
    def process_dataset(self, raw_images_dir, raw_annotations_dir, 
                       processed_images_dir, processed_annotations_dir):
        """
        Process entire dataset: resize images and scale annotations.
        
        Args:
            raw_images_dir: Directory containing raw images
            raw_annotations_dir: Directory containing raw annotations
            processed_images_dir: Directory to save processed images
            processed_annotations_dir: Directory to save processed annotations
        """
        # Get all defect type folders
        defect_types = [d for d in os.listdir(raw_images_dir) 
                       if os.path.isdir(os.path.join(raw_images_dir, d))]
        
        print(f"Found {len(defect_types)} defect types: {defect_types}")
        
        total_processed = 0
        total_failed = 0
        
        for defect_type in defect_types:
            print(f"\nProcessing {defect_type}...")
            
            # Set up paths
            images_folder = os.path.join(raw_images_dir, defect_type)
            annotations_folder = os.path.join(raw_annotations_dir, defect_type)
            
            output_images_folder = os.path.join(processed_images_dir, defect_type)
            output_annotations_folder = os.path.join(processed_annotations_dir, defect_type)
            
            # Get all image files
            image_files = [f for f in os.listdir(images_folder) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            # Process each image
            for img_file in tqdm(image_files, desc=defect_type):
                image_path = os.path.join(images_folder, img_file)
                output_image_path = os.path.join(output_images_folder, img_file)
                
                # Find corresponding annotation file
                annotation_file = os.path.splitext(img_file)[0] + '.xml'
                annotation_path = os.path.join(annotations_folder, annotation_file)
                output_annotation_path = os.path.join(output_annotations_folder, annotation_file)
                
                # Resize image
                dimensions = self.resize_image(image_path, output_image_path)
                
                if dimensions is None:
                    total_failed += 1
                    continue
                
                orig_width, orig_height = dimensions
                
                # Scale annotation if it exists
                if os.path.exists(annotation_path):
                    self.scale_annotation(annotation_path, output_annotation_path, 
                                         orig_width, orig_height)
                    total_processed += 1
                else:
                    print(f"Warning: Annotation not found for {img_file}")
                    total_failed += 1
        
        print(f"\n{'='*50}")
        print(f"Processing complete!")
        print(f"Successfully processed: {total_processed}")
        print(f"Failed: {total_failed}")
        print(f"{'='*50}")


def main():
    """Main function to run the resizing process."""
    # Set up paths
    project_root = Path(__file__).parent.parent
    raw_images_dir = project_root / 'data' / 'raw' / 'images'
    raw_annotations_dir = project_root / 'data' / 'raw' / 'Annotations'
    processed_images_dir = project_root / 'data' / 'processed' / 'images'
    processed_annotations_dir = project_root / 'data' / 'processed' / 'Annotations'
    
    # Initialize resizer
    resizer = ImageAnnotationResizer(target_size=(512, 512))
    
    # Process dataset
    print("Starting image and annotation resizing...")
    print(f"Target size: 512x512")
    print(f"Raw images directory: {raw_images_dir}")
    print(f"Raw annotations directory: {raw_annotations_dir}")
    print(f"Output images directory: {processed_images_dir}")
    print(f"Output annotations directory: {processed_annotations_dir}")
    
    resizer.process_dataset(
        raw_images_dir=str(raw_images_dir),
        raw_annotations_dir=str(raw_annotations_dir),
        processed_images_dir=str(processed_images_dir),
        processed_annotations_dir=str(processed_annotations_dir)
    )


if __name__ == "__main__":
    main()
