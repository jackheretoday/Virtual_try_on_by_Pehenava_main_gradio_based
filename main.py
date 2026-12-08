import cv2
import mediapipe as mp
import numpy as np
import os

# Initialize MediaPipe Pose and Hands
mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands
mp_selfie = mp.solutions.selfie_segmentation
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5)
segmenter = mp_selfie.SelfieSegmentation(model_selection=1)

# Initialize video capture (prefer AVFoundation on macOS for permissions/stability)
cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not access the camera. On macOS, grant camera permission to your Terminal/IDE in System Settings > Privacy & Security > Camera.")
    exit()

# Path to assets relative to this script
base_dir = os.path.dirname(os.path.abspath(__file__))
shirtFolderPath = os.path.join(base_dir, "Shirts")
listShirts = [f for f in os.listdir(shirtFolderPath) if f.lower().endswith('.png')]
print("List of shirts:", listShirts)
print(f"Number of shirts found: {len(listShirts)}")

# Shirt sizing parameters
fixedRatio = 262 / 190
shirtRatioHeightWidth = 591 / 490

imageNumber = 0
garmentMode = "kurta"
ema_alpha = 0.6  # smoothing factor for landmarks (0..1), higher = smoother
prev_points = {
    'LS': None, 'RS': None, 'LH': None, 'RH': None, 'LA': None, 'RA': None
}
occlusionMode = "garment-front"  # or "person-front"

# Load button images
button_image_path = os.path.join(base_dir, "button.png")
imgButtonRight = cv2.imread(button_image_path, cv2.IMREAD_UNCHANGED)
if imgButtonRight is None:
    print(f"Error loading right button image from: {button_image_path}")
    exit()
imgButtonLeft = cv2.flip(imgButtonRight, 1)

counterRight = 0
counterLeft = 0
selectionSpeed = 10

def overlay_image_alpha(background, overlay, x, y):
    background_width = background.shape[1]
    background_height = background.shape[0]

    # Ensure x and y are within bounds
    x = max(0, min(x, background_width - 1))
    y = max(0, min(y, background_height - 1))

    h, w = overlay.shape[0], overlay.shape[1]

    # Ensure the overlay fits within the background
    if x + w > background_width:
        w = background_width - x
    if y + h > background_height:
        h = background_height - y

    if w <= 0 or h <= 0:
        return background  # Nothing to overlay

    # Resize overlay if necessary
    overlay = cv2.resize(overlay, (w, h))

    if overlay.shape[2] < 4:
        overlay = np.concatenate(
            [
                overlay,
                np.ones((overlay.shape[0], overlay.shape[1], 1), dtype = overlay.dtype) * 255
            ],
            axis = 2,
        )

    overlay_image = overlay[..., :3]
    mask = overlay[..., 3:] / 255.0

    background[y:y+h, x:x+w] = (1.0 - mask) * background[y:y+h, x:x+w] + mask * overlay_image

    return background

def rotate_image_with_alpha(image, angle_deg):
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    nW = int((h * sin) + (w * cos))
    nH = int((h * cos) + (w * sin))
    M[0, 2] += (nW / 2) - (w / 2)
    M[1, 2] += (nH / 2) - (h / 2)
    rotated = cv2.warpAffine(image, M, (nW, nH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    return rotated

def smooth_point(prev, curr, alpha):
    if prev is None:
        return curr
    return (int(alpha * prev[0] + (1 - alpha) * curr[0]), int(alpha * prev[1] + (1 - alpha) * curr[1]))

while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("Ignoring empty camera frame.")
        continue

    # Flip the image horizontally for a later selfie-view display
    image = cv2.flip(image, 1)
    
    # Convert the BGR image to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Process the image and find poses and hands
    pose_results = pose.process(image_rgb)
    hands_results = hands.process(image_rgb)
    seg_results = segmenter.process(image_rgb)
    seg_mask = seg_results.segmentation_mask if seg_results is not None else None
    
    if pose_results.pose_landmarks:
        lm11 = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER]
        lm12 = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER]
        lm23 = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_HIP]
        lm24 = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_HIP]
        lm29 = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_ANKLE]
        lm30 = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_ANKLE]
        
        ih, iw, _ = image.shape
        lm11_px = (int(lm11.x * iw), int(lm11.y * ih))
        lm12_px = (int(lm12.x * iw), int(lm12.y * ih))
        lm23_px = (int(lm23.x * iw), int(lm23.y * ih))
        lm24_px = (int(lm24.x * iw), int(lm24.y * ih))
        lm29_px = (int(lm29.x * iw), int(lm29.y * ih))
        lm30_px = (int(lm30.x * iw), int(lm30.y * ih))

        # EMA smoothing
        lm11_px = smooth_point(prev_points['LS'], lm11_px, ema_alpha); prev_points['LS'] = lm11_px
        lm12_px = smooth_point(prev_points['RS'], lm12_px, ema_alpha); prev_points['RS'] = lm12_px
        lm23_px = smooth_point(prev_points['LH'], lm23_px, ema_alpha); prev_points['LH'] = lm23_px
        lm24_px = smooth_point(prev_points['RH'], lm24_px, ema_alpha); prev_points['RH'] = lm24_px
        lm29_px = smooth_point(prev_points['LA'], lm29_px, ema_alpha); prev_points['LA'] = lm29_px
        lm30_px = smooth_point(prev_points['RA'], lm30_px, ema_alpha); prev_points['RA'] = lm30_px
        
        mid_shoulder = (int((lm11_px[0] + lm12_px[0]) / 2), int((lm11_px[1] + lm12_px[1]) / 2))
        mid_hip = (int((lm23_px[0] + lm24_px[0]) / 2), int((lm23_px[1] + lm24_px[1]) / 2))
        shoulder_dist = ((lm11_px[0] - lm12_px[0]) ** 2 + (lm11_px[1] - lm12_px[1]) ** 2) ** 0.5
        hip_dist = ((lm23_px[0] - lm24_px[0]) ** 2 + (lm23_px[1] - lm24_px[1]) ** 2) ** 0.5
        torso_len = abs(mid_hip[1] - mid_shoulder[1])
        ankle_y = int((lm29_px[1] + lm30_px[1]) / 2)
        if ankle_y <= 0:
            ankle_y = ih - 1
        dy = lm12_px[1] - lm11_px[1]
        dx = lm12_px[0] - lm11_px[0]
        angle_rad = np.arctan2(dy, dx)
        angle_deg = np.degrees(angle_rad)
        # Normalize to minimal rotation to avoid upside-down (selfie flip can make dx negative -> ~180 deg)
        if angle_deg > 90:
            angle_deg -= 180
        elif angle_deg < -90:
            angle_deg += 180
        
        if garmentMode == "kurta":
            shirt_width = int(max(20, shoulder_dist * 1.6))
            shirt_height = int(max(20, torso_len * 2.2))
            shirt_top_left = (
                int(max(0, min(iw - 1, mid_shoulder[0] - shirt_width // 2))),
                int(max(0, min(ih - 1, mid_shoulder[1] - int(0.1 * shirt_height))))
            )
        else:
            down_len = max(20, ankle_y - mid_hip[1])
            shirt_width = int(max(20, hip_dist * 1.8))
            shirt_height = int(max(20, down_len * 1.05))
            shirt_top_left = (
                int(max(0, min(iw - 1, mid_hip[0] - shirt_width // 2))),
                int(max(0, min(ih - 1, mid_hip[1] - int(0.05 * shirt_height))))
            )
        
        imgShirtPath = os.path.join(shirtFolderPath, listShirts[imageNumber])
        imgShirt = cv2.imread(imgShirtPath, cv2.IMREAD_UNCHANGED)
        if imgShirt is not None:
            imgShirt = cv2.resize(imgShirt, (shirt_width, shirt_height))
            imgShirt = rotate_image_with_alpha(imgShirt, angle_deg)
            # Compose with occlusion mode
            base_frame = image.copy()
            image_with_garment = overlay_image_alpha(image, imgShirt, shirt_top_left[0], shirt_top_left[1])
            if seg_mask is not None:
                m = (seg_mask > 0.5).astype(np.float32)
                m3 = np.stack([m, m, m], axis=2)
                if occlusionMode == "person-front":
                    # Person on top of garment
                    image = (m3 * base_frame + (1 - m3) * image_with_garment).astype(np.uint8)
                else:
                    # Garment on top of person (requested behavior)
                    image = (m3 * image_with_garment + (1 - m3) * base_frame).astype(np.uint8)
            else:
                image = image_with_garment
        
        mp_drawing.draw_landmarks(
            image, pose_results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
    
    # Overlay buttons
    image = overlay_image_alpha(image, imgButtonRight, image.shape[1] - imgButtonRight.shape[1] - 10, 
                                image.shape[0] // 2 - imgButtonRight.shape[0] // 2)
    image = overlay_image_alpha(image, imgButtonLeft, 10, image.shape[0] // 2 - imgButtonLeft.shape[0] // 2)
    
    # Check for button press using hand landmarks
    if hands_results.multi_hand_landmarks:
        for hand_landmarks in hands_results.multi_hand_landmarks:
            index_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            x, y = int(index_finger_tip.x * image.shape[1]), int(index_finger_tip.y * image.shape[0])

            # Right button detection
            if x > image.shape[1] - imgButtonRight.shape[1] - 10 and y > image.shape[0] // 2 - imgButtonRight.shape[0] // 2 and y < image.shape[0] // 2 + imgButtonRight.shape[0] // 2:
                counterRight += 1
                cv2.ellipse(image, (image.shape[1] - imgButtonRight.shape[1] // 2 - 10, image.shape[0] // 2), 
                            (66, 66), 0, 0, counterRight * selectionSpeed, (0, 255, 0), 20)
                if counterRight * selectionSpeed > 360:
                    counterRight = 0
                    imageNumber = (imageNumber + 1) % len(listShirts)
                    print(f"Switched to next shirt: {imageNumber}")
            
            # Left button detection
            elif x < imgButtonLeft.shape[1] + 10 and y > image.shape[0] // 2 - imgButtonLeft.shape[0] // 2 and y < image.shape[0] // 2 + imgButtonLeft.shape[0] // 2:
                counterLeft += 1
                cv2.ellipse(image, (imgButtonLeft.shape[1] // 2 + 10, image.shape[0] // 2), 
                            (66, 66), 0, 0, counterLeft * selectionSpeed, (0, 255, 0), 20)
                if counterLeft * selectionSpeed > 360:
                    counterLeft = 0
                    imageNumber = (imageNumber - 1) if imageNumber > 0 else len(listShirts) - 1
                    print(f"Switched to previous shirt: {imageNumber}")
            
            else:
                counterRight = 0
                counterLeft = 0

    cv2.putText(image, f"Mode: {garmentMode} (K/L)  Occ: {occlusionMode} (O)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    cv2.imshow('Virtual Try-On', image)
    key = cv2.waitKey(5) & 0xFF
    if key == 27:
        break
    elif key in (ord('k'), ord('K')):
        garmentMode = "kurta"
    elif key in (ord('l'), ord('L')):
        garmentMode = "lehenga"
    elif key in (ord('o'), ord('O')):
        occlusionMode = "person-front" if occlusionMode == "garment-front" else "garment-front"

cap.release()
cv2.destroyAllWindows()
