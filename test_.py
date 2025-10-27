import cv2
import time
from PIL import Image
import torch
from torchvision import models, transforms
import torch.nn as nn
import torch
from torchvision.ops import nms


from rfdetr import RFDETRBase, RFDETRSmall
from src.config import Config
from src.structs.colors import Color
from src.utils import write_text_on_frame


def apply_nms(all_boxes, all_scores, iou_threshold=0.3):
    """
    Applies Non-Maximum Suppression (NMS) safely, even when there are 0 or 1 boxes.
    
    Args:
        all_boxes (list[list[float]]): List of bounding boxes [x1, y1, x2, y2].
        all_scores (list[float]): List of scores for each box.
        iou_threshold (float): IoU threshold for NMS.
    
    Returns:
        list[list[float]], list[float] -> filtered boxes and scores after NMS
    """
    if len(all_boxes) == 0:
        return [], []

    # Convert to torch tensors
    boxes = torch.tensor(all_boxes, dtype=torch.float32)
    scores = torch.tensor(all_scores, dtype=torch.float32)

    # If only one box, no need to apply NMS
    if len(all_boxes) == 1:
        return all_boxes, all_scores

    # Apply NMS
    keep_indices = nms(boxes, scores, iou_threshold)

    # Keep only filtered boxes and scores
    filtered_boxes = boxes[keep_indices].tolist()
    filtered_scores = scores[keep_indices].tolist()

    return filtered_boxes, filtered_scores

# ------------------------
# Load person classifier
# ------------------------
IMG_SIZE = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Same transform as training
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Build MobileNetV2 model
classifier = models.mobilenet_v2(weights=None)
in_features = classifier.classifier[1].in_features
classifier.classifier = nn.Sequential(
    nn.Dropout(0.2),
    nn.Linear(in_features, 1),
    nn.Sigmoid()
)
classifier.load_state_dict(torch.load("saved_model/person_mobilenet_customer_employee.pth", map_location=DEVICE))
classifier = classifier.to(DEVICE)
classifier.eval()

# ------------------------
# Load object detector
# ------------------------
detector = RFDETRBase(pretrain_weights="models/car_foam_best_total.pth")
detector.optimize_for_inference(dtype=torch.float16)

# ------------------------
# Load door object detector
# ------------------------
door_detector = RFDETRBase(pretrain_weights="models/door_best_total.pth")
detector.optimize_for_inference(dtype=torch.float16)

# ------------------------
# Video setup
# ------------------------
cap = cv2.VideoCapture("videos/cam01.mp4")
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps    = cap.get(cv2.CAP_PROP_FPS)
target_frame_time = 1.0 / fps

out = cv2.VideoWriter(
    "output_person_classification.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

prev_time = time.time()

# Classes
classes = {
    0: 'car',
    1: 'person',
    2: 'car being washed'
}

colors = {
    0: Color.RED.value,
    1: Color.BLACK.value,
    2: Color.GREEN.value
}
door_margin = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_frame)
    dets = detector.predict(pil_img, threshold=.5)
    to_draw = []
    door_boxes = []
    door_scores = []

    for i, cid in enumerate(dets.class_id):
        x1, y1, x2, y2 = map(int, dets.xyxy[i])

        if cid == 1:  # person -> classify customer vs employee
            person_crop = frame[y1:y2, x1:x2]
            if person_crop.size > 0:
                pil_person = Image.fromarray(cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB))
                inp = transform(pil_person).unsqueeze(0).to(DEVICE)

                with torch.no_grad():
                    pred = classifier(inp).item()
                    label = "customer" if pred < 0.7 else "employee"
                    color = Color.BLACK.value if label == "customer" else Color.ORANGE.value  # orange BGR

                # cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                to_draw.append(
                    {
                        'bbox': ((x1, y1), (x2, y2)),
                        'color': color,
                        'text': None,
                        'text_colors': None
                    }
                )
                # write_text_on_frame(frame, f"{label}", (x1, y1 - 10),
                #                     .6, 2, color, Color.BLACK.value)


        else:
            start_point = (x1 - door_margin, y1 - door_margin)
            car_crop = person_crop = rgb_frame[start_point[1]:y2 + door_margin, 
                                           start_point[0]:x2 + door_margin]
            
            if car_crop.shape[0] < 1 or car_crop.shape[1] < 1:
                continue
            # cv2.imshow('crop', car_crop)
            # cv2.waitKey()
            door_detections = door_detector.predict(Image.fromarray(car_crop), threshold=.7, iou_threshold=0.3, nms_threshold=.3)
            
            for (dx1, dy1, dx2, dy2), score in zip(door_detections.xyxy, door_detections.confidence):
            # shift back into frame coords
                abs_box = [start_point[0] + int(dx1), start_point[1] + int(dy1),
                        start_point[0] + int(dx2), start_point[1] + int(dy2)]
                door_boxes.append(abs_box)
                door_scores.append(float(score))

            # for (x1, y1, x2, y2), score in zip(boxes, scores):
            #     cv2.rectangle(frame, (start_point[0] + int(x1), start_point[1] + int(y1)),
            #                 (start_point[0] + int(x2), start_point[1] + int(y2)),
            #                 Color.BLUE.value, 2)
            #     write_text_on_frame(frame, f"door {score:.2f}", 
            #                         (start_point[0] + int(x1), start_point[1] + int(y1) - 10),
            #                         .6, 2, Color.BLUE.value)
            # for bbox in boxes:
            #     dx1, dy1, dx2, dy2 = map(int, bbox)
            #     cv2.rectangle(frame, (start_point[0] + dx1, start_point[1] + dy1), 
            #                   (start_point[0] + dx2, start_point[1] + dy2), Color.BLUE.value, 2)
            #     write_text_on_frame(frame, "door is open", (start_point[0] + dx1, start_point[1] + dy1 - 10),
            #                     .6, 2, Color.BLUE.value)
            # cv2.rectangle(frame, (x1, y1), (x2, y2), colors[cid], 2)
            # write_text_on_frame(frame, f"{classes[cid]}", (x1, y1 - 10),
                                # .6, 2, colors[cid], Color.BLACK.value)
            to_draw.append(
                    {
                        'bbox': ((x1, y1), (x2, y2)),
                        'color': colors[cid],
                        'text': f"{classes[cid]}",
                        'text_colors': (colors[cid], Color.BLACK.value)
                    }
                )
    boxes = torch.tensor(door_boxes, dtype=torch.float32)
    scores = torch.tensor(door_scores, dtype=torch.float32)

    filtered_boxes, filtered_scores = apply_nms(boxes, scores, iou_threshold=0.3)

    for (box, score) in zip(filtered_boxes, filtered_scores):
        x1, y1, x2, y2 = map(int, box)
        color = Color.BLUE.value
        text = 'door is open'
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        if text:
            write_text_on_frame(frame, text, (x1, y1 - 10), 0.6, 2, color)
    for to_draw_object in to_draw:
        cv2.rectangle(frame, to_draw_object['bbox'][0], to_draw_object['bbox'][1], to_draw_object['color'], 2)
        if to_draw_object['text'] is not None:
            # print(object)
            write_text_on_frame(frame, to_draw_object['text'], (to_draw_object['bbox'][0][0], to_draw_object['bbox'][0][1] - 10),
                                    .6, 2, to_draw_object['text_colors'][0], to_draw_object['text_colors'][1])
        

    # FPS
    cur_time = time.time()
    elapsed = cur_time - prev_time
    fps_val = 1 / elapsed if elapsed > 0 else 0
    prev_time = cur_time
    write_text_on_frame(frame, f"FPS: {fps_val:.2f}", (10, 30),
                        .8, 2, Color.BLACK.value, Color.WHITE.value)

    out.write(frame)
    cv2.imshow("Person Classification", frame)

    remaining = target_frame_time - elapsed
    if remaining > 0:
        time.sleep(remaining)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Stopped by user.")
        break

cap.release()
out.release()
cv2.destroyAllWindows()
