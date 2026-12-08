import os
import cv2
import av
import numpy as np
import streamlit as st
# Compatibility shim: streamlit-webrtc<0.63 calls st.experimental_rerun
if not hasattr(st, "experimental_rerun") and hasattr(st, "rerun"):
    st.experimental_rerun = st.rerun  # type: ignore[attr-defined]
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
import mediapipe as mp

# ===== Asset and Utility Functions =====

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


# ===== Streamlit App State =====
st.set_page_config(page_title="Virtual Shirt Try-On", layout="wide")
st.title("Virtual Shirt Try-On (Streamlit)")

base_dir = os.path.dirname(os.path.abspath(__file__))
shirt_dir = os.path.join(base_dir, "Shirts")
button_path = os.path.join(base_dir, "button.png")

if not os.path.isdir(shirt_dir):
    st.error(f"Directory not found: {shirt_dir}")

shirts = [f for f in os.listdir(shirt_dir) if f.lower().endswith(".png")]
if not shirts:
    st.warning("No shirt PNGs found in 'Shirts/' directory.")

# Sidebar controls
with st.sidebar:
    st.header("Controls")
    app_mode = st.radio("Mode", options=["Photo", "Live"], index=0)
    garment_mode = st.radio("Garment Mode", options=["kurta", "lehenga"], index=0)
    occlusion_mode = st.radio("Occlusion", options=["garment-front", "person-front"], index=0)

    # Shirt selection
    if "shirt_index" not in st.session_state:
        st.session_state.shirt_index = 0

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Prev Shirt") and shirts:
            st.session_state.shirt_index = (st.session_state.shirt_index - 1) % len(shirts)
    with col2:
        if st.button("Next Shirt") and shirts:
            st.session_state.shirt_index = (st.session_state.shirt_index + 1) % len(shirts)

    ema_alpha = st.slider("Landmark smoothing (EMA)", min_value=0.0, max_value=0.95, value=0.6, step=0.05)
    raw_preview = st.toggle("Raw camera preview (no processing)", value=False, help="Bypass MediaPipe and overlays for debugging.")
    recvonly_debug = st.toggle("Debug: RECVONLY (no server sendback)", value=False, help="Use RECVONLY to validate inbound stream path.")

# Preload button image (mirrored for left/right UI drawing on frame)
btn_img = cv2.imread(button_path, cv2.IMREAD_UNCHANGED)
btn_img_l = None
btn_img_r = None
if btn_img is not None:
    btn_img_r = btn_img
    btn_img_l = cv2.flip(btn_img, 1)

# ===== WebRTC Video Processor =====
mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands
mp_selfie = mp.solutions.selfie_segmentation
mp_drawing = mp.solutions.drawing_utils

class VideoProcessor:
    def __init__(self):
        self.pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.segmenter = mp_selfie.SelfieSegmentation(model_selection=1)
        self.prev_points = {'LS': None, 'RS': None, 'LH': None, 'RH': None, 'LA': None, 'RA': None}
        # Parameters that can be updated from Streamlit thread
        self.garment_mode = "kurta"
        self.occlusion_mode = "garment-front"
        self.ema_alpha = 0.6
        self.raw_preview = False

    def update_params(self, garment_mode: str, occlusion_mode: str, ema_alpha: float):
        self.garment_mode = garment_mode
        self.occlusion_mode = occlusion_mode
        self.ema_alpha = float(ema_alpha)
        # raw_preview is set separately below

    def recv(self, frame: av.VideoFrame):
        try:
            img = frame.to_ndarray(format="bgr24")

            image = cv2.flip(img, 1)
            # Always draw a small debug rectangle and FPS-ish timestamp to confirm frames
            h, w = image.shape[:2]
            cv2.rectangle(image, (10, 10), (110, 60), (0, 255, 0), 2)
            cv2.putText(image, "LIVE", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

            if self.raw_preview:
                return av.VideoFrame.from_ndarray(image, format="bgr24")

            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            pose_results = self.pose.process(image_rgb)
            _ = self.hands.process(image_rgb)
            seg_results = self.segmenter.process(image_rgb)
            seg_mask = seg_results.segmentation_mask if seg_results is not None else None

            if pose_results.pose_landmarks and shirts:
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

                lm11_px = smooth_point(self.prev_points['LS'], lm11_px, self.ema_alpha); self.prev_points['LS'] = lm11_px
                lm12_px = smooth_point(self.prev_points['RS'], lm12_px, self.ema_alpha); self.prev_points['RS'] = lm12_px
                lm23_px = smooth_point(self.prev_points['LH'], lm23_px, self.ema_alpha); self.prev_points['LH'] = lm23_px
                lm24_px = smooth_point(self.prev_points['RH'], lm24_px, self.ema_alpha); self.prev_points['RH'] = lm24_px
                lm29_px = smooth_point(self.prev_points['LA'], lm29_px, self.ema_alpha); self.prev_points['LA'] = lm29_px
                lm30_px = smooth_point(self.prev_points['RA'], lm30_px, self.ema_alpha); self.prev_points['RA'] = lm30_px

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

                # Shirt sizing and placement
                if self.garment_mode == "kurta":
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

                img_shirt_path = os.path.join(shirt_dir, shirts[st.session_state.shirt_index])
                img_shirt = cv2.imread(img_shirt_path, cv2.IMREAD_UNCHANGED)
                if img_shirt is not None:
                    img_shirt = cv2.resize(img_shirt, (shirt_width, shirt_height))
                    img_shirt = rotate_image_with_alpha(img_shirt, angle_deg)

                    base_frame = image.copy()
                    image_with_garment = overlay_image_alpha(image, img_shirt, shirt_top_left[0], shirt_top_left[1])
                    if seg_mask is not None:
                        m = (seg_mask > 0.5).astype(np.float32)
                        m3 = np.stack([m, m, m], axis=2)
                        if self.occlusion_mode == "person-front":
                            image = (m3 * base_frame + (1 - m3) * image_with_garment).astype(np.uint8)
                        else:
                            image = (m3 * image_with_garment + (1 - m3) * base_frame).astype(np.uint8)
                    else:
                        image = image_with_garment

                mp_drawing.draw_landmarks(image, pose_results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            # Draw UI buttons for reference (non-interactive here)
            if btn_img_l is not None and btn_img_r is not None:
                image = overlay_image_alpha(image, btn_img_r, image.shape[1] - btn_img_r.shape[1] - 10,
                                            image.shape[0] // 2 - btn_img_r.shape[0] // 2)
                image = overlay_image_alpha(image, btn_img_l, 10, image.shape[0] // 2 - btn_img_l.shape[0] // 2)

            cv2.putText(image, f"Mode: {self.garment_mode}  Occ: {self.occlusion_mode}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

            return av.VideoFrame.from_ndarray(image, format="bgr24")
        except Exception:
            # In case of any runtime error, return original frame to keep stream alive
            try:
                return frame
            except Exception:
                # Last resort: blank frame
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                return av.VideoFrame.from_ndarray(blank, format="bgr24")


# WebRTC configuration (use public STUN servers)
RTC_CONFIGURATION = RTCConfiguration({
    "iceServers": [
        {"urls": [
            "stun:stun.l.google.com:19302",
            "stun:stun1.l.google.com:19302",
            "stun:stun2.l.google.com:19302"
        ]}
    ]
})
ctx = None

if app_mode == "Live":
    # set up WebRTC only in Live mode
    if recvonly_debug:
        ctx = webrtc_streamer(
            key="virtual-tryon-recvonly",
            mode=WebRtcMode.RECVONLY,
            rtc_configuration=RTC_CONFIGURATION,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=False,
            video_html_attrs={
                "controls": False,
                "muted": True,
                "playsinline": True,
                "autoPlay": True,
            },
        )
    else:
        ctx = webrtc_streamer(
            key="virtual-tryon",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIGURATION,
            media_stream_constraints={
                "video": {
                    "facingMode": "user",
                    "width": {"ideal": 1280},
                    "height": {"ideal": 720}
                },
                "audio": False
            },
            video_processor_factory=VideoProcessor,
            async_processing=True,
            video_html_attrs={
                "controls": False,
                "muted": True,
                "playsinline": True,
                "autoPlay": True,
            },
        )

    # Update processor params from UI controls
    if ctx and ctx.video_processor:
        try:
            ctx.video_processor.update_params(garment_mode, occlusion_mode, ema_alpha)
            ctx.video_processor.raw_preview = bool(raw_preview)
        except Exception:
            pass

    # Show WebRTC play status for debugging
    if ctx is not None:
        try:
            st.caption(f"WebRTC status: {'Playing' if ctx.state.playing else 'Stopped'}")
        except Exception:
            pass

else:
    # ===== Photo mode =====
    st.subheader("Photo Try-On")
    uploaded = st.file_uploader("Upload a photo (frontal upper-body preferred)", type=["jpg", "jpeg", "png"])
    colp1, colp2 = st.columns(2)
    with colp1:
        run_btn = st.button("Process Photo")
    with colp2:
        reset_btn = st.button("Reset")

    if reset_btn:
        st.experimental_rerun()

    if uploaded and run_btn:
        file_bytes = np.frombuffer(uploaded.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img is None:
            st.error("Failed to read image.")
        else:
            image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ih, iw = image.shape[:2]
            # MediaPipe inference
            with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose_img, \
                 mp_selfie.SelfieSegmentation(model_selection=1) as seg_img:
                res = pose_img.process(image)
                seg = seg_img.process(image)
            seg_mask = seg.segmentation_mask if seg is not None else None
            if res.pose_landmarks is None:
                st.warning("No person detected. Try another photo.")
            else:
                lm11 = res.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER]
                lm12 = res.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER]
                lm23 = res.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_HIP]
                lm24 = res.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_HIP]
                lm29 = res.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_ANKLE]
                lm30 = res.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_ANKLE]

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

                if shirts:
                    img_shirt_path = os.path.join(shirt_dir, shirts[st.session_state.shirt_index])
                    img_shirt = cv2.imread(img_shirt_path, cv2.IMREAD_UNCHANGED)
                    if img_shirt is not None:
                        img_shirt = cv2.resize(img_shirt, (shirt_width, shirt_height))
                        img_shirt = rotate_image_with_alpha(img_shirt, angle_deg)

                        base_frame = image.copy()
                        image_with_garment = overlay_image_alpha(image.copy(), img_shirt, shirt_top_left[0], shirt_top_left[1])
                        if seg_mask is not None:
                            m = (seg_mask > 0.5).astype(np.float32)
                            m3 = np.stack([m, m, m], axis=2)
                            if occlusion_mode == "person-front":
                                image = (m3 * base_frame + (1 - m3) * image_with_garment).astype(np.uint8)
                            else:
                                image = (m3 * image_with_garment + (1 - m3) * base_frame).astype(np.uint8)
                        else:
                            image = image_with_garment

                # Draw pose for reference
                mp_drawing.draw_landmarks(image, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                st.image(image, caption="Result", use_column_width=True)

# Update processor params from UI controls
if ctx and ctx.video_processor:
    try:
        ctx.video_processor.update_params(garment_mode, occlusion_mode, ema_alpha)
        ctx.video_processor.raw_preview = bool(raw_preview)
    except Exception:
        pass

# Show WebRTC play status for debugging
if ctx is not None:
    try:
        st.caption(f"WebRTC status: {'Playing' if ctx.state.playing else 'Stopped'}")
    except Exception:
        pass
