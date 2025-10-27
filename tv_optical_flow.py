import cv2
import numpy as np

# Open video
cap = cv2.VideoCapture("videos/cam03.mp4")

optical_flow = cv2.optflow.DualTVL1OpticalFlow_create()

# Read first frame
ret, frame1 = cap.read()
if not ret:
    print("Error: cannot read video")
    exit()

prvs = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
hsv = np.zeros_like(frame1)
hsv[..., 1] = 255  # saturation = 255 for visualization

alpha = 0.5  # weight of original frame
beta = 0.5   # weight of flow visualization

while True:
    ret, frame2 = cap.read()
    if not ret:
        break

    next_gray = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    # Calculate optical flow
    flow = optical_flow.calc(prvs, next_gray, None)

    # Convert flow to HSV image
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)

    bgr_flow = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # Blend original RGB video with flow visualization
    blended = cv2.addWeighted(frame2, alpha, bgr_flow, beta, 0)

    cv2.imshow("Video + TV-L1 Optical Flow", blended)

    prvs = next_gray

    if cv2.waitKey(30) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
