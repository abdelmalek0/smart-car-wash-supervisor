import time
from typing import List, Tuple, Dict, Optional

import cv2
from PIL import Image
import torch
from torchvision import models, transforms
import torch.nn as nn

from rfdetr import RFDETRBase, RFDETRNano
from src.config import Config
from src.structs.colors import Color
from src.structs.camera import Camera
from src.utils import draw_territory_lines, is_point_on_the_right_of_the_line, write_text_on_frame
from utils import center_of, clamp_box, euclidean, get_camera_config, iou, safe_apply_nms


# -------------------------
# Car tracker with door and employee timing
# -------------------------
class CarTracker:
    def __init__(self, bbox: Tuple[int, int, int, int], tracker_id: int, timestamp: float):
        self.id = tracker_id
        self.bbox = bbox
        self.last_seen = timestamp
        self.missed_frames = 0

        # open cycle means at least one door for this car is detected as open
        self.open_cycle_active: bool = False
        self.last_timer_update_ts: Optional[float] = None
        self.accumulated_active_seconds: float = 0.0
        self.open_intervals: List[float] = []
        self.being_cleaned_inside: bool = False  # becomes True once any interval exceeds threshold

    def update_bbox(self, bbox: Tuple[int, int, int, int], timestamp: float):
        self.bbox = bbox
        self.last_seen = timestamp
        self.missed_frames = 0

    def begin_open_cycle(self, timestamp: float):
        if not self.open_cycle_active:
            self.open_cycle_active = True
            self.accumulated_active_seconds = 0.0
            self.last_timer_update_ts = timestamp

    def update_cycle_timer(self, employee_near: bool, timestamp: float, inside_threshold: float):
        if not self.open_cycle_active:
            return
        if self.last_timer_update_ts is None:
            self.last_timer_update_ts = timestamp
            return

        # accumulate only when employee is near the door region
        if employee_near:
            dt = max(0.0, timestamp - self.last_timer_update_ts)
            self.accumulated_active_seconds += dt
            if self.accumulated_active_seconds >= inside_threshold:
                self.being_cleaned_inside = True

        # always advance the time marker
        self.last_timer_update_ts = timestamp

    def end_open_cycle(self, timestamp: float, min_recorded_seconds: float = 0.05) -> Optional[float]:
        if not self.open_cycle_active:
            return None
        # finalize this cycle
        dur = self.accumulated_active_seconds
        self.open_cycle_active = False
        self.last_timer_update_ts = None
        self.accumulated_active_seconds = 0.0
        if dur >= min_recorded_seconds:
            self.open_intervals.append(dur)
            return dur
        return None

# -------------------------
# models
# -------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# main detector
detector = RFDETRBase(pretrain_weights="models/car_foam_best_total.pth")
detector.optimize_for_inference()

# door detector
door_detector = RFDETRNano(pretrain_weights="models/door_best_total_new.pth")
door_detector.optimize_for_inference()


IMG_SIZE = 128
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# person classifier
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

# -------------------------
# Video IO
# -------------------------
# reference line to discard everything to the right of it
camera_config = get_camera_config(Camera.OUT_RIGHT)
video_path = "videos/cam01.mp4"

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise RuntimeError(f"Could not open video {video_path}")

width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
target_frame_time = 1.0 / fps

out = cv2.VideoWriter(
    "output_person_classification.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

# classes and colors
classes = {0: "car", 1: "person", 2: "car being washed"}
colors = {0: Color.RED.value, 1: Color.BLACK.value, 2: Color.GREEN.value}
door_color = Color.BLUE.value
person_color_customer = Color.BLACK.value
person_color_employee = Color.ORANGE.value

# tracker state
trackers: Dict[int, CarTracker] = {}
next_tracker_id = 0
frame_idx = 0
max_missed_frames = 30

# thresholds and margins
door_margin = 30
person_classify_threshold = 0.7
match_iou_threshold = 0.3
door_detection_threshold = 0.7
door_nms_iou = 0.3
min_recorded_open_seconds = 0.05

# proximity threshold for employee near a door
EMPLOYEE_NEAR_THRESHOLD = max(60, int(0.08 * min(width, height)))
print(f"{EMPLOYEE_NEAR_THRESHOLD=}")

prev_time = time.time()

# -------------------------
# Main loop
# -------------------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    draw_territory_lines(frame, camera_config['detection_area'])
    # cv2.line(frame, horizontal_line[0], horizontal_line[1], (255, 255, 255), 6)
    frame_idx += 1
    cur_time = time.time()

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_frame)

    # main detections
    dets = detector.predict(pil_img, threshold=0.5)

    # per frame containers
    car_detections: List[Tuple[int, int, int, int]] = []
    person_detections: List[Tuple[int, int, int, int]] = []
    employees_centers: List[Tuple[float, float]] = []
    drawn_items = []

    # collect door proposals from local car crops
    raw_door_boxes: List[List[float]] = []
    raw_door_scores: List[float] = []

    # parse detections
    for i, cid in enumerate(dets.class_id):
        x1, y1, x2, y2 = map(int, dets.xyxy[i])
        x1, y1, x2, y2 = clamp_box(x1, y1, x2, y2, width, height)
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # skip everything on the right side of the reference line
        if any(is_point_on_the_right_of_the_line((cx, cy), line) for line in camera_config['detection_area']):
            continue

        if cid == 1:  # person
            person_detections.append((x1, y1, x2, y2))
            # classify person as employee or customer
            person_crop = frame[y1:y2, x1:x2]
            if person_crop.size == 0:
                continue
            pil_person = Image.fromarray(cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB))
            inp = transform(pil_person).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                pred = classifier(inp).item()
            label = "customer" if pred < person_classify_threshold else "employee"
            color = person_color_customer if label == "customer" else person_color_employee
            drawn_items.append({"bbox": ((x1, y1), (x2, y2)), "color": color, "text": None, "text_colors": (color, Color.BLACK.value)})
            if label == "employee":
                employees_centers.append(center_of((x1, y1, x2, y2)))
        else:
            # treat as car or car being washed
            car_detections.append((x1, y1, x2, y2))

            # expand crop a bit for door detection
            sx1 = max(0, x1 - door_margin)
            sy1 = max(0, y1 - door_margin)
            sx2 = min(width - 1, x2 + door_margin)
            sy2 = min(height - 1, y2 + door_margin)

            car_crop = rgb_frame[sy1:sy2, sx1:sx2]
            if car_crop.size == 0:
                continue

            # run door detection on crop
            try:
                ddets = door_detector.predict(
                    Image.fromarray(car_crop),
                    threshold=door_detection_threshold
                )
            except Exception:
                ddets = None

            if ddets is not None and len(ddets.xyxy) > 0:
                for (dx1, dy1, dx2, dy2), score in zip(ddets.xyxy, ddets.confidence):
                    abs_x1 = sx1 + int(dx1)
                    abs_y1 = sy1 + int(dy1)
                    abs_x2 = sx1 + int(dx2)
                    abs_y2 = sy1 + int(dy2)
                    raw_door_boxes.append([abs_x1, abs_y1, abs_x2, abs_y2])
                    raw_door_scores.append(float(score))

            drawn_items.append({"bbox": ((x1, y1), (x2, y2)), "color": colors.get(cid, Color.RED.value), "text": None, "text_colors": (colors.get(cid, Color.RED.value), Color.BLACK.value)})

    # apply nms on door boxes
    filtered_door_boxes, filtered_door_scores = safe_apply_nms(raw_door_boxes, raw_door_scores, iou_threshold=door_nms_iou)
    door_centers = [center_of((int(b[0]), int(b[1]), int(b[2]), int(b[3]))) for b in filtered_door_boxes]

    # simple matching between detected cars this frame and existing trackers
    current_time = cur_time
    used_tracker_ids = set()

    for car_box in car_detections:
        best_match_id = None
        best_iou = 0.0
        for tid, tracker in list(trackers.items()):
            iou_val = iou(car_box, tracker.bbox)
            if iou_val > best_iou:
                best_iou = iou_val
                best_match_id = tid

        if best_match_id is not None and best_iou >= match_iou_threshold and best_match_id not in used_tracker_ids:
            trackers[best_match_id].update_bbox(car_box, current_time)
            used_tracker_ids.add(best_match_id)
        else:
            tid = next_tracker_id
            trackers[tid] = CarTracker(car_box, tid, current_time)
            next_tracker_id += 1
            used_tracker_ids.add(tid)

    # increment missed frames and drop stale trackers
    for tid, tracker in list(trackers.items()):
        if tid not in used_tracker_ids:
            tracker.missed_frames += 1
        else:
            tracker.missed_frames = 0

    to_delete = [tid for tid, t in trackers.items() if t.missed_frames > max_missed_frames]
    for tid in to_delete:
        t = trackers.pop(tid)
        # if an open cycle was active, finalize it
        closed_dur = t.end_open_cycle(current_time, min_recorded_seconds=min_recorded_open_seconds)
        if closed_dur is not None:
            print(f"Tracker {tid} ended with employee near open time {closed_dur:.2f} seconds")

    # per tracker door and employee logic
    for tid, tracker in trackers.items():
        x1, y1, x2, y2 = tracker.bbox

        # find doors that belong to this car
        car_has_open_door = False
        car_door_centers: List[Tuple[float, float]] = []
        for dc, db in zip(door_centers, filtered_door_boxes):
            cx, cy = dc
            if (x1 - door_margin) <= cx <= (x2 + door_margin) and (y1 - door_margin) <= cy <= (y2 + door_margin):
                car_has_open_door = True
                car_door_centers.append(dc)

        # if any door is open start or continue an open cycle
        if car_has_open_door:
            tracker.begin_open_cycle(current_time)
        else:
            # if doors are all closed end the cycle and print the time
            closed_dur = tracker.end_open_cycle(current_time, min_recorded_seconds=min_recorded_open_seconds)
            if closed_dur is not None:
                print(f"Tracker {tid} employee near open time {closed_dur:.2f} seconds")

        # if in an open cycle update the timer only when an employee is near a door
        if car_has_open_door and tracker.open_cycle_active:
            employee_near = False
            if employees_centers and car_door_centers:
                for ec in employees_centers:
                    for dc in car_door_centers:
                        if euclidean(ec, dc) <= EMPLOYEE_NEAR_THRESHOLD:
                            employee_near = True
                            break
                    if employee_near:
                        break
            tracker.update_cycle_timer(employee_near, current_time, Config.INSIDE_CLEANING_SECONDS)

    # draw doors
    for bbox, score in zip(filtered_door_boxes, filtered_door_scores):
        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), door_color, 2)
        write_text_on_frame(frame, "door opened", (x1, y1 - 12), 0.6, 2, door_color)

    # draw persons and cars
    for item in drawn_items:
        cv2.rectangle(frame, item["bbox"][0], item["bbox"][1], item["color"], 2)
        if item.get("text"):
            write_text_on_frame(frame, item["text"], (item["bbox"][0][0], item["bbox"][0][1] - 10),
                                0.6, 2, item["text_colors"][0], item["text_colors"][1])

    # draw tracker labels and timers
    for tid, tracker in trackers.items():
        x1, y1, x2, y2 = tracker.bbox
        base_label = f"ID {tid}"
        # live info while door is open
        if tracker.open_cycle_active and tracker.last_timer_update_ts is not None:
            elapsed = tracker.accumulated_active_seconds
            txt = f"door active {elapsed:.1f}s"
            # write_text_on_frame(frame, txt, (x1, y2 + 36), 0.6, 2, door_color)
            if elapsed >= Config.INSIDE_CLEANING_SECONDS or tracker.being_cleaned_inside:
                base_label += " - Interior wash"
        elif tracker.open_intervals:
            last = tracker.open_intervals[-1]
            txt = f"last employee near open {last:.1f}s"
            # write_text_on_frame(frame, txt, (x1, y2 + 36), 0.5, 1, Color.BLUE.value)

        write_text_on_frame(frame, base_label, (x1, y1), 0.5, 1, Color.WHITE.value if not tracker.being_cleaned_inside else Color.GREEN.value, Color.BLACK.value)

    # FPS
    now = time.time()
    elapsed = now - prev_time if prev_time is not None else 0.0
    fps_val = 1.0 / elapsed if elapsed > 0 else 0.0
    prev_time = now
    write_text_on_frame(frame, f"FPS: {fps_val:.2f}", (10, 30), 0.8, 2, Color.BLACK.value, Color.WHITE.value)

    out.write(frame)
    cv2.imshow("Person Classification with Door Timers", frame)

    # pacing to target fps
    frame_process_time = time.time() - cur_time
    remaining = target_frame_time - frame_process_time
    if remaining > 0:
        time.sleep(remaining)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("Stopped by user.")
        break

# after loop, print summary
print("Video finished. Summary of employee near open intervals per tracker:")
for tid, tracker in trackers.items():
    if tracker.open_intervals:
        print(f"Tracker {tid} intervals: {[f'{d:.2f}' for d in tracker.open_intervals]}")
    else:
        print(f"Tracker {tid} no recorded opens")

cap.release()
out.release()
cv2.destroyAllWindows()
