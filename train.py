import os
import torch
from ultralytics import YOLO
from preprocess import clean_and_validate_dataset

def main():
    # 1. Run dataset preprocessing and path correction first
    yaml_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.yaml")
    print("[*] Running dataset pre-checks...")
    preprocess_ok = clean_and_validate_dataset(yaml_path)
    if not preprocess_ok:
        print("[-] Preprocessing failed! Aborting training.")
        return

    # 2. Select device dynamically
    device_id = 0 if torch.cuda.is_available() else "cpu"
    print(f"[+] Dynamic device selection: '{device_id}' (CUDA available: {torch.cuda.is_available()})")

    # 3. Define path to last weights to support resume training
    run_dir = os.path.join("runs", "detect", "nxp_sign_v8n")
    last_pt_path = os.path.join(run_dir, "weights", "last.pt")

    if os.path.exists(last_pt_path):
        print(f"[+] Found checkpoint. Resuming training from {last_pt_path}")
        model = YOLO(last_pt_path)
        resume_flag = True
    else:
        print("[+] No checkpoint found. Starting new training from yolov8n.pt")
        model = YOLO("yolov8n.pt")
        resume_flag = False

    # 4. Start fine-tuning / training
    print("[*] Initiating YOLOv8 training...")
    results = model.train(
        data="data.yaml",
        epochs=100,
        imgsz=416,
        batch=16,
        device=device_id,
        patience=20,
        name="nxp_sign_v8n",
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        resume=resume_flag
    )

    print("[+] Training process finished!")

if __name__ == "__main__":
    main()