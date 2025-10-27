import cv2
import os
import glob
import random
from PIL import Image
from rfdetr import RFDETRBase, RFDETRLarge
import torch

# Load model
model = RFDETRBase(pretrain_weights="models/car_foam_best_total.pth")
model.optimize_for_inference()

image_paths = glob.glob("cams_photos/cam09/*.jpg")
random.shuffle(image_paths)   # random order

save_root = "door_folder"
os.makedirs(save_root, exist_ok=True)
# os.makedirs(os.path.join(save_root, "0"), exist_ok=True)
# os.makedirs(os.path.join(save_root, "1"), exist_ok=True)

# print("Instructions: Press 0 or 1 to classify, 's' to skip, 'q' to quit")
margin = 50
for img_path in image_paths:
    img_bgr = cv2.imread(img_path)
    pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

    dets = model.predict(pil_img, threshold=0.35)

    for i, cid in enumerate(dets.class_id):
        if cid == 1:   # only keep person class
            continue

        # crop person
        x1, y1, x2, y2 = map(int, dets.xyxy[i])
        
        car_crop = img_bgr[y1 - margin:y2 + margin, x1 - margin:x2 + margin]

        if car_crop.size == 0:
            continue

        h, w = car_crop.shape[:2]
        if h < 150 or w < 150:   # skip too small detections
            print(f"Skipped small crop {img_path} ({w}x{h})")
            continue

        # show person crop
        cv2.imshow("Car", car_crop)
        # cv2.displayOverlay("Person", "Press 0 or 1 to classify | s = skip | q = quit")

        # wait for key press
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            cv2.destroyAllWindows()
            exit(0)
        elif key == ord('s'):
            continue
        elif key in [ord('0')]:
        #     label = chr(key)  # '0' or '1'
        #     save_dir = os.path.join(save_root, label)
        #     os.makedirs(save_dir, exist_ok=True)

        #     # extract cam id and original filename
            cam_id = os.path.basename(os.path.dirname(img_path))  # cam0x
            base_name = os.path.splitext(os.path.basename(img_path))[0]  # without extension

        #     # build unique filename
            save_name = f"frame_{i}_{cam_id}_{base_name}_{i}.jpg"
            save_path = os.path.join(save_root, save_name)

            cv2.imwrite(save_path, car_crop)
            print(f"Saved {save_path}")

cv2.destroyAllWindows()
