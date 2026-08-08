import os
import yaml
from PIL import Image
from pathlib import Path

def get_image_dimensions(image_path):
    """
    Safely opens an image and returns its dimensions (width, height, channels).
    Uses PIL to avoid loading the entire image into RAM.
    """
    try:
        with Image.open(image_path) as img:
            img.verify()  # Verify image integrity
        
        # Re-open after verify() to get format/size
        with Image.open(image_path) as img:
            width, height = img.size
            mode = img.mode
            channels = len(mode) if 'A' not in mode else len(mode) - 1 # handle transparency
            return True, width, height, channels
    except Exception as e:
        return False, str(e), 0, 0

def clean_and_validate_dataset(data_yaml_path):
    print("=" * 60)
    print("Dataset Preprocessing and Validation tool starting...")
    print("=" * 60)

    # 1. Load data.yaml
    if not os.path.exists(data_yaml_path):
        print(f"[-] Error: {data_yaml_path} does not exist!")
        return False

    with open(data_yaml_path, 'r') as f:
        data = yaml.safe_load(f)

    # 2. Fix the paths in data.yaml dynamically
    workspace_root = os.path.abspath(os.path.dirname(data_yaml_path))
    print(f"[*] Detected Workspace Root: {workspace_root}")

    # Set data.yaml structure correctly
    data['path'] = workspace_root.replace('\\', '/')
    data['train'] = 'train/images'
    data['val'] = 'valid/images'
    data['test'] = 'test/images'

    with open(data_yaml_path, 'w') as f:
        yaml.safe_dump(data, f, default_flow_style=False)
    print(f"[+] Updated data.yaml paths pointing to {workspace_root}")

    classes = data.get('names', [])
    nc = data.get('nc', 9)
    print(f"[*] Registered Classes ({nc}): {classes}")

    splits = {
        'Train': os.path.join(workspace_root, 'train'),
        'Validation': os.path.join(workspace_root, 'valid'),
        'Test': os.path.join(workspace_root, 'test')
    }

    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

    for split_name, split_path in splits.items():
        print("\n" + "-" * 50)
        print(f"Processing split: {split_name}")
        print("-" * 50)

        images_dir = os.path.join(split_path, 'images')
        labels_dir = os.path.join(split_path, 'labels')

        if not os.path.exists(images_dir):
            print(f"[-] Warning: {images_dir} does not exist. Skipping.")
            continue
        if not os.path.exists(labels_dir):
            os.makedirs(labels_dir, exist_ok=True)
            print(f"[*] Created missing labels directory: {labels_dir}")

        image_files = [f for f in os.listdir(images_dir) if os.path.splitext(f.lower())[1] in image_extensions]
        print(f"[*] Found {len(image_files)} image files in {split_name}.")

        corrupted_images = 0
        missing_labels = 0
        total_boxes = 0
        clipped_boxes = 0
        invalid_boxes_removed = 0
        class_distribution = {i: 0 for i in range(nc)}

        for img_name in image_files:
            img_path = os.path.join(images_dir, img_name)
            
            # Verify Image
            is_valid, width_or_err, height, channels = get_image_dimensions(img_path)
            if not is_valid:
                print(f"[-] Corrupt Image found: {img_name} - Error: {width_or_err}")
                corrupted_images += 1
                continue

            # Check matching label
            base_name, _ = os.path.splitext(img_name)
            label_name = f"{base_name}.txt"
            label_path = os.path.join(labels_dir, label_name)

            if not os.path.exists(label_path):
                # Empty labels are considered background in YOLO, which is normal, but let's count them
                missing_labels += 1
                continue

            # Process Label file content
            with open(label_path, 'r') as lf:
                lines = lf.readlines()

            corrected_lines = []
            file_updated = False

            for line in lines:
                parts = line.strip().split()
                if not parts:
                    continue

                if len(parts) != 5:
                    print(f"[-] Warning in {label_name}: Invalid box line format '{line.strip()}'")
                    file_updated = True
                    continue

                try:
                    cls_id = int(parts[0])
                    x_c = float(parts[1])
                    y_c = float(parts[2])
                    w = float(parts[3])
                    h = float(parts[4])
                except ValueError:
                    print(f"[-] Warning in {label_name}: Non-numeric values in box line '{line.strip()}'")
                    file_updated = True
                    continue

                # Validate class id
                if cls_id < 0 or cls_id >= nc:
                    print(f"[-] Warning in {label_name}: Class ID {cls_id} out of range [0, {nc-1}]")
                    file_updated = True
                    continue

                # Validate dimensions
                if w <= 0 or h <= 0:
                    print(f"[-] Warning in {label_name}: Zero or negative box dimensions in '{line.strip()}'")
                    invalid_boxes_removed += 1
                    file_updated = True
                    continue

                # Check if clipping is needed
                box_clipped = False
                for val_name, val in [('x_center', x_c), ('y_center', y_c), ('width', w), ('height', h)]:
                    if val < 0.0 or val > 1.0:
                        box_clipped = True
                
                if box_clipped:
                    # Clip coordinates to valid YOLO range [0.0, 1.0]
                    x_c = max(0.0, min(1.0, x_c))
                    y_c = max(0.0, min(1.0, y_c))
                    w = max(0.0, min(1.0, w))
                    h = max(0.0, min(1.0, h))
                    clipped_boxes += 1
                    file_updated = True

                # Keep track of class instances
                class_distribution[cls_id] += 1
                total_boxes += 1
                corrected_lines.append(f"{cls_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}\n")

            # Rewrite label file if any correction was made
            if file_updated:
                with open(label_path, 'w') as lf:
                    lf.writelines(corrected_lines)

        # Print statistics for this split
        print(f"[+] Cleaned Split {split_name} Stats:")
        print(f"    - Checked Images: {len(image_files)}")
        print(f"    - Corrupt/Unreadable Images: {corrupted_images}")
        print(f"    - Background Images (no label file): {missing_labels}")
        print(f"    - Total Bounding Boxes Checked: {total_boxes}")
        print(f"    - Coordinates Clipped to [0,1]: {clipped_boxes}")
        print(f"    - Invalid Boxes Removed: {invalid_boxes_removed}")
        
        # Print class distribution
        print("    - Class distribution:")
        for idx, count in class_distribution.items():
            cls_name = classes[idx] if idx < len(classes) else f"Class_{idx}"
            print(f"      * {cls_name:10} (class {idx}): {count}")
            
    print("\n" + "=" * 60)
    print("[+] Dataset Preprocessing and Validation completed successfully!")
    print("=" * 60)
    return True

if __name__ == "__main__":
    yaml_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.yaml")
    clean_and_validate_dataset(yaml_path)
