import os
import cv2
import numpy as np
import mediapipe as mp
import gradio as gr

# MediaPipe modules
mp_pose = mp.solutions.pose
mp_selfie = mp.solutions.selfie_segmentation
mp_drawing = mp.solutions.drawing_utils

# Assets
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SHIRT_DIR = os.path.join(BASE_DIR, "Shirts")
SHIRTS = [f for f in os.listdir(SHIRT_DIR) if f.lower().endswith(".png")] if os.path.isdir(SHIRT_DIR) else []

# Helpers

def overlay_image_alpha(background, overlay, x, y):
    background_width = background.shape[1]
    background_height = background.shape[0]

    x = max(0, min(x, background_width - 1))
    y = max(0, min(y, background_height - 1))

    h, w = overlay.shape[0], overlay.shape[1]

    if x + w > background_width:
        w = background_width - x
    if y + h > background_height:
        h = background_height - y

    if w <= 0 or h <= 0:
        return background

    overlay = cv2.resize(overlay, (w, h))

    if overlay.shape[2] < 4:
        overlay = np.concatenate(
            [overlay, np.ones((overlay.shape[0], overlay.shape[1], 1), dtype=overlay.dtype) * 255], axis=2
        )

    overlay_image = overlay[..., :3]
    mask = overlay[..., 3:] / 255.0

    background[y:y+h, x:x+w] = (1.0 - mask) * background[y:y+h, x:x+w] + mask * overlay_image

    return background


def rotate_image_with_alpha(image, angle_deg):
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    cos = abs(M[0, 0]); sin = abs(M[0, 1])
    nW = int((h * sin) + (w * cos))
    nH = int((h * cos) + (w * sin))
    M[0, 2] += (nW / 2) - (w / 2)
    M[1, 2] += (nH / 2) - (h / 2)
    rotated = cv2.warpAffine(image, M, (nW, nH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    return rotated

# State
pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
segmenter = mp_selfie.SelfieSegmentation(model_selection=1)

def process_frame(frame, garment_mode, occlusion_mode, shirt_index, raw_preview, mirror, force_overlay):
    try:
        if frame is None:
            return None
        # Gradio webcam frames are RGB numpy arrays
        if frame.dtype != np.uint8:
            frame = frame.astype(np.uint8)
        image = frame.copy()  # already RGB
        if mirror:
            image = cv2.flip(image, 1)
        # Add a small "LIVE" marker to confirm frames are flowing
        cv2.rectangle(image, (10, 10), (120, 60), (0, 255, 0), 2)
        cv2.putText(image, "LIVE", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

        if raw_preview:
            return image

        ih, iw = image.shape[:2]

        # Pose & segmentation
        pose_results = pose.process(image)
        seg_results = segmenter.process(image)
        seg_mask = seg_results.segmentation_mask if seg_results is not None else None

        if pose_results.pose_landmarks:
            lm11 = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER]
            lm12 = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER]
            lm23 = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_HIP]
            lm24 = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_HIP]
            lm29 = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_ANKLE]
            lm30 = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_ANKLE]

            lm11_px = (int(lm11.x * iw), int(lm11.y * ih))
            lm12_px = (int(lm12.x * iw), int(lm12.y * ih))
            lm23_px = (int(lm23.x * iw), int(lm23.y * ih))
            lm24_px = (int(lm24.x * iw), int(lm24.y * ih))
            lm29_px = (int(lm29.x * iw), int(lm29.y * ih))
            lm30_px = (int(lm30.x * iw), int(lm30.y * ih))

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
            if angle_deg > 90:
                angle_deg -= 180
            elif angle_deg < -90:
                angle_deg += 180

            if garment_mode == "kurta":
                shirt_width = int(max(20, shoulder_dist * 1.6))
                shirt_height = int(max(20, torso_len * 2.2))
                top_left = (
                    int(max(0, min(iw - 1, mid_shoulder[0] - shirt_width // 2))),
                    int(max(0, min(ih - 1, mid_shoulder[1] - int(0.1 * shirt_height))))
                )
            else:
                down_len = max(20, ankle_y - mid_hip[1])
                shirt_width = int(max(20, hip_dist * 1.8))
                shirt_height = int(max(20, down_len * 1.05))
                top_left = (
                    int(max(0, min(iw - 1, mid_hip[0] - shirt_width // 2))),
                    int(max(0, min(ih - 1, mid_hip[1] - int(0.05 * shirt_height))))
                )

            result = image.copy()
            if SHIRTS:
                img_path = os.path.join(SHIRT_DIR, SHIRTS[shirt_index % len(SHIRTS)])
                shirt = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
                if shirt is not None:
                    shirt = cv2.resize(shirt, (shirt_width, shirt_height))
                    shirt = rotate_image_with_alpha(shirt, angle_deg)
                    base_frame = result.copy()
                    result_with = overlay_image_alpha(result, shirt, top_left[0], top_left[1])
                    if seg_mask is not None:
                        m = (seg_mask > 0.5).astype(np.float32)
                        m3 = np.stack([m, m, m], axis=2)
                        if occlusion_mode == "person-front":
                            result = (m3 * base_frame + (1 - m3) * result_with).astype(np.uint8)
                        else:
                            result = (m3 * result_with + (1 - m3) * base_frame).astype(np.uint8)
                    else:
                        result = result_with

            mp_drawing.draw_landmarks(result, pose_results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            return result  # RGB numpy array

        # If no pose detected, optionally force overlay in center
        if force_overlay and SHIRTS:
            ih, iw = image.shape[:2]
            img_path = os.path.join(SHIRT_DIR, SHIRTS[shirt_index % len(SHIRTS)])
            shirt = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
            if shirt is not None:
                # Size relative to frame for visibility
                shirt_w = int(0.5 * iw)
                shirt_h = int(0.6 * ih)
                cx, cy = iw // 2, int(0.45 * ih)
                top_left = (max(0, cx - shirt_w // 2), max(0, cy - shirt_h // 2))
                shirt = cv2.resize(shirt, (shirt_w, shirt_h))
                image = overlay_image_alpha(image, shirt, top_left[0], top_left[1])
        cv2.putText(image, "No pose detected", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
        return image

    except Exception:
        # On any error, just return the input frame (RGB)
        try:
            return frame
        except Exception:
            h, w = (480, 640)
            return np.zeros((h, w, 3), dtype=np.uint8)

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Virtual Shirt Try-On — Live (Gradio)\nIf your Streamlit webcam didn't work, use this live demo.")
    with gr.Row():
        with gr.Column(scale=3):
            cam = gr.Image(sources=["webcam"], live=True, label="View", height=480, type="numpy")
        with gr.Column(scale=2):
            garment_mode = gr.Radio(["kurta", "lehenga"], value="kurta", label="Garment Mode")
            occlusion_mode = gr.Radio(["garment-front", "person-front"], value="garment-front", label="Occlusion")
            shirt_index = gr.Slider(0, max(0, len(SHIRTS)-1) if SHIRTS else 0, step=1, value=0, label="Shirt index")
            raw_preview = gr.Checkbox(value=False, label="Raw preview (no processing)")
            mirror = gr.Checkbox(value=True, label="Mirror (selfie)")
            force_overlay = gr.Checkbox(value=True, label="Force overlay if pose not found")

    cam.stream(fn=process_frame, inputs=[cam, garment_mode, occlusion_mode, shirt_index, raw_preview, mirror, force_overlay], outputs=cam)

if __name__ == "__main__":
    demo.launch(share=True)
