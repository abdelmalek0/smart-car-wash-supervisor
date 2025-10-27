import cv2
import os
import glob
from PIL import Image
from rfdetr import RFDETRBase, RFDETRLarge
from src.config import Config
import torch
from icecream import ic

# Load model
model = RFDETRBase()
model.optimize_for_inference()

image_paths = glob.glob("cams_photos/cam0*/*.jpg")
save_root = "saved_folder"
# cv2.namedWindow("Annotated", cv2.WINDOW_NORMAL)          # <-- new

for img_path in image_paths:
    ic(img_path)

    img_bgr = cv2.imread(img_path)
    h, w = img_bgr.shape[:2]

    pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    dets = model.predict(pil_img, threshold=.4)

    # --- VISUALIZE -------------------------------------------------------------
    # vis = img_bgr.copy()
    # for i, cid in enumerate(dets.class_id):
    #     if cid != Config.TARGET_CLASS:
    #         continue
    #     x1, y1, x2, y2 = map(int, dets.xyxy[i])
    #     cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    #     cv2.putText(vis, f"{cid}", (x1, y1 - 5),
    #                 cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    # cv2.imshow("Annotated", vis)
    # cv2.waitKey(0)   # press any key to continue
    # ---------------------------------------------------------------------------

    # build YOLO labels …
    yolo_lines = []
    assert len(dets) == len(dets.class_id)
    for i, cid in enumerate(dets.class_id):
        if cid not in [1, 3]:
            continue
        x1, y1, x2, y2 = map(int, dets.xyxy[i])
        x_center = ((x1 + x2) / 2) / w
        y_center = ((y1 + y2) / 2) / h
        bbox_w = (x2 - x1) / w
        bbox_h = (y2 - y1) / h
        yolo_lines.append(f"{cid} {x_center:.6f} {y_center:.6f} {bbox_w:.6f} {bbox_h:.6f}")

    # save labels …
    relative_path = os.path.relpath(img_path, "cams_photos")
    subfolder = os.path.dirname(relative_path)
    save_dir = os.path.join(save_root, subfolder)
    os.makedirs(save_dir, exist_ok=True)

    base_name = os.path.splitext(os.path.basename(img_path))[0]
    txt_path = os.path.join(save_dir, f"{base_name}.txt")
    with open(txt_path, "w") as f:
        f.write("\n".join(yolo_lines))

    print(f"Annotated {img_path} -> {txt_path}")
    # break

# cv2.destroyAllWindows()