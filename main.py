import cv2
import time
from PIL import Image
from rfdetr import RFDETRBase
from src.config import Config
import torch
from torchvision import models, transforms
import torch.nn as nn

from src.structs.colors import Color, TrackColor
from src.structs.track_state import TrackState
from src.tracker import Tracker
from src.utils import draw_territory_lines, write_text_on_frame
from src.structs.camera import Camera
from utils import get_camera_config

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

# Load model
model = RFDETRBase(pretrain_weights="models/car_foam_best_total.pth")
model.optimize_for_inference()

# Video
camera_config = get_camera_config(Camera.IN_LEFT)
cap = cv2.VideoCapture("videos/cam08.mp4")
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps    = cap.get(cv2.CAP_PROP_FPS)
target_frame_time = 1.0 / fps
out = cv2.VideoWriter("output_cars.mp4",
                      cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

prev_time = time.time()
tracker   = Tracker(camera_config=camera_config)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    dets = model.predict(pil_img, threshold=Config.CONFIDENCE_THRESHOLD)

    current_dets = []
    for i, cid in enumerate(dets.class_id):
        # print(cid)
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

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        if cid in [0, 2]:
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            current_dets.append(((cx, cy), (x1, y1, x2, y2), cid))
    active_tracked = tracker.update(current_dets)

    draw_territory_lines(frame, camera_config['detection_area'])
    for oid, track in active_tracked:
        x1, y1, x2, y2 = track.bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), TrackColor[track.state].value, 2)
        label = f"ID {oid}: Car" 
        if track.car_state == 2:
            label += " [exterior wash]"
        # cv2.circle(frame, centroid, 3, (0, 0, 125), 6)
        if track.state == TrackState.DETECTED:
            write_text_on_frame(frame, label, (x1, y1 - 10), 
                            .6,2, TrackColor[track.state].value, Color.BLACK.value)
    number_cars = len(tracker.tracks.overall_confirmed_tracks)
    write_text_on_frame(frame, f"Total cars entered: {number_cars}", (10,60),
                        .8,2, Color.BLACK.value, Color.WHITE.value)
    number_cars_exterior_washed = len(tracker.tracks.exterior_washed_cars)
    write_text_on_frame(frame, f"Exterior washed cars: {number_cars_exterior_washed}", (10,90),
                        .8,2, Color.BLACK.value, Color.WHITE.value)
    
    
    notification = tracker.get_notification()
    if notification is not None:
        write_text_on_frame(frame, f"{notification}", (10,120),
                            .6,2, TrackColor[track.state].value, Color.BLACK.value)
        
    
    
    cur_time = time.time() 
    elapsed = cur_time - prev_time 
    fps_val = 1 / elapsed 
    prev_time = cur_time
    write_text_on_frame(frame, f"FPS: {fps_val:.2f}", (10,30), 
                        .8,2, Color.BLACK.value, Color.WHITE.value)
    out.write(frame)
    cv2.imshow("Car Detection", frame)
    
    remaining = target_frame_time - elapsed          # throttling
    if remaining > 0:
        time.sleep(remaining)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
