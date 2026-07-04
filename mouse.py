import cv2
import time
import math
import threading
import queue
import pyautogui
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import keyboard
import numpy as np

# ================= SYSTEM =================
pyautogui.FAILSAFE = False
SW, SH = pyautogui.size()

# ================= TUNING =================
# Cursor smoothing
EMA_ALPHA = 0.55             # EMA for fingertip after Kalman
MAX_STEP_PX = 130            # cap per-frame cursor step (helps big jumps)
DEADZONE_PX = 3              # micro jitter suppression

# Pinch and gestures
PINCH_DIST = 0.04
PINCH_DEBOUNCE_FRAMES = 3
CLUTCH_ENTER_FRAMES = 3
CLUTCH_EXIT_FRAMES = 3

# Alt+Tab
TAB_FRAMES = 8
TAB_REPEAT_DELAY = 0.25

# Scroll (fast, smooth)
SCROLL_SENS = 100000           # higher for faster scroll
SCROLL_INERTIA = 0.78        # glide but responsive
SCROLL_THRESHOLD = 0.006

# Calibration
CALIB_DURATION_SEC = 2.0
CALIB_MIN_SAMPLES = 24
CALIB_MARGIN_FINGER = 0.012
CALIB_MARGIN_PALM = 0.022

# Capture settings (try to maximize throughput)
CAM_INDEX = 0
CAP_WIDTH = 1280
CAP_HEIGHT = 720
CAP_FPS = 60                  # ask for higher FPS; driver may cap lower
CAP_BUFFERSIZE = 1

# ================= STATE =================
cursor_x, cursor_y = SW // 2, SH // 2
frac_x, frac_y = 0.0, 0.0

latest_landmarks = None
latest_ts = 0

is_clutch = False
prev_clutch = False
clutch_enter_count = 0
clutch_exit_count = 0

tab_active = False
tab_next_time = 0.0
alt_held = False

pinch_active = False
pinch_stable_count = 0

scroll_velocity = 0.0
prev_scroll_y = None

# ================= CALIBRATION =================
CALIBRATED = False
SHOW_CALIB_WINDOW = True
phase = "OPEN"
phase_start = time.time()

open_vals = []
fist_vals = []

finger_enter = finger_exit = 0.0
palm_enter = palm_exit = 0.0

# ================= PIPELINE =================
frame_queue = queue.Queue(maxsize=4)     # producer (capture) -> consumer (process)
stop_event = queue.Queue(maxsize=1)      # simple flag container

# ================= UTILS =================
def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)

def finger_avg(lms):
    return sum(dist(lms[t], lms[t-2]) for t in (8,12,16,20)) / 4

def palm_distance(lms):
    return sum(dist(lms[0], lms[t]) for t in (8,12,16,20)) / 4

def finger_extended(tip, pip):
    return tip.y < pip.y - 0.02

def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0: return 0.0
    mid = n // 2
    return (s[mid] if n % 2 else 0.5 * (s[mid-1] + s[mid]))

# Pose-stabilized coordinates: normalize fingertip by wrist->index_MCP direction
def stabilized_tip(lms):
    wrist = lms[0]
    index_mcp = lms[5]
    tip = lms[8]

    vx = index_mcp.x - wrist.x
    vy = index_mcp.y - wrist.y
    norm = math.hypot(vx, vy) + 1e-6
    ux, uy = vx / norm, vy / norm  # unit axis along index finger base

    # Project tip-wrist vector onto local axes (ux, uy) and its orthogonal
    tx = tip.x - wrist.x
    ty = tip.y - wrist.y
    # longitudinal and lateral components
    longi = tx * ux + ty * uy
    lateral = -tx * uy + ty * ux

    # Combine with scaling to tame perspective stretch (tune factors if needed)
    sx = wrist.x + longi * ux + lateral * (-uy * 0.6)
    sy = wrist.y + longi * uy + lateral * (ux * 0.6)

    return sx, sy

# ================= KALMAN FILTER (2D) =================
class Kalman2D:
    def __init__(self, process_var=1e-3, meas_var=2e-3):
        # State: [x, y, vx, vy]
        self.x = np.zeros((4,1), dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64) * 1.0

        self.F = np.eye(4, dtype=np.float64)
        self.H = np.zeros((2,4), dtype=np.float64)
        self.H[0,0] = 1.0
        self.H[1,1] = 1.0

        self.Q = np.eye(4, dtype=np.float64) * process_var
        self.R = np.eye(2, dtype=np.float64) * meas_var

        self.last_t = time.time()

    def predict(self):
        now = time.time()
        dt = max(1e-3, now - self.last_t)
        self.last_t = now

        # Update F with dt
        self.F[0,2] = dt
        self.F[1,3] = dt

        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z):
        # z is [x, y]
        z = np.array(z, dtype=np.float64).reshape(2,1)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(4, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P

    def value(self):
        return float(self.x[0,0]), float(self.x[1,0])

kf = Kalman2D(process_var=2e-3, meas_var=6e-3)
ema_ix, ema_iy = None, None

# ================= CALLBACK =================
def callback(result, img, ts):
    global latest_landmarks, latest_ts
    if result and result.hand_landmarks:
        latest_landmarks = result.hand_landmarks[0]
    else:
        latest_landmarks = None
    latest_ts = ts

# ================= MEDIAPIPE =================
landmarker = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path="hand_landmarker.task"
        ),
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_hands=1,
        result_callback=callback
    )
)

# ================= CAPTURE THREAD =================
def capture_thread(cap):
    # Try to push camera as hard as possible
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAP_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, CAP_BUFFERSIZE)

    while stop_event.empty():
        ret, frame = cap.read()
        if not ret:
            continue
        # Flip early to avoid extra work later
        frame = cv2.flip(frame, 1)

        # Non-blocking put (discard oldest if full to reduce latency)
        try:
            if frame_queue.full():
                _ = frame_queue.get_nowait()
            frame_queue.put_nowait(frame)
        except queue.Full:
            pass

# ================= MAIN =================
cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)  # DSHOW often reduces capture latency on Windows
timestamp = 0
print("Gesture Mouse running — press ESC anytime to quit")

t_cap = threading.Thread(target=capture_thread, args=(cap,), daemon=True)
t_cap.start()

last_time = time.time()

try:
    while True:
        # ---- GLOBAL ESC EXIT ----
        if keyboard.is_pressed("esc"):
            print("ESC pressed — exiting")
            break

        # Drain queue aggressively to use freshest frame (reduces latency)
        frame = None
        while True:
            try:
                frame = frame_queue.get_nowait()
            except queue.Empty:
                break

        if frame is None:
            # No frame ready; spin (keeps CPU hot)
            continue

        # Convert to mediapipe image without blocking
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp += 1
        landmarker.detect_async(mp_image, timestamp)

        # ================= CALIBRATION MODE =================
        if not CALIBRATED:
            if latest_landmarks:
                lms = latest_landmarks
                if phase == "OPEN":
                    open_vals.append((finger_avg(lms), palm_distance(lms)))
                else:
                    fist_vals.append((finger_avg(lms), palm_distance(lms)))

            elapsed = time.time() - phase_start

            if phase == "OPEN":
                text = "OPEN HAND"
                if elapsed > CALIB_DURATION_SEC and len(open_vals) >= CALIB_MIN_SAMPLES:
                    phase = "FIST"
                    phase_start = time.time()
            else:
                text = "MAKE FIST"
                if elapsed > CALIB_DURATION_SEC and len(fist_vals) >= CALIB_MIN_SAMPLES:
                    of = median([v[0] for v in open_vals])
                    op = median([v[1] for v in open_vals])
                    ff = median([v[0] for v in fist_vals])
                    fp = median([v[1] for v in fist_vals])

                    finger_enter = ff + CALIB_MARGIN_FINGER
                    finger_exit  = of - CALIB_MARGIN_FINGER
                    palm_enter   = fp + CALIB_MARGIN_PALM
                    palm_exit    = op - CALIB_MARGIN_PALM

                    CALIBRATED = True
                    SHOW_CALIB_WINDOW = False

            if SHOW_CALIB_WINDOW:
                # Minimal overhead display; removed extra waits
                frame_disp = frame
                cv2.putText(frame_disp, text, (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)
                cv2.imshow("Calibration", frame_disp)
                cv2.waitKey(1)
            else:
                # Close window only once
                try:
                    cv2.destroyWindow("Calibration")
                except:
                    pass
            continue

        # ================= RUN MODE =================
        if latest_landmarks:
            lms = latest_landmarks

            # ---- CLUTCH with hysteresis ----
            fval = finger_avg(lms)
            pval = palm_distance(lms)
            if not is_clutch:
                if fval <= finger_enter and pval <= palm_enter:
                    clutch_enter_count += 1
                    if clutch_enter_count >= CLUTCH_ENTER_FRAMES:
                        is_clutch = True
                        clutch_enter_count = 0
                else:
                    clutch_enter_count = 0
            else:
                if fval >= finger_exit and pval >= palm_exit:
                    clutch_exit_count += 1
                    if clutch_exit_count >= CLUTCH_EXIT_FRAMES:
                        is_clutch = False
                        clutch_exit_count = 0
                else:
                    clutch_exit_count = 0

            # ---- LEFT CLICK on clutch release ----
            if prev_clutch and not is_clutch:
                pyautogui.click()
            prev_clutch = is_clutch

            # ---- CURSOR MOVE with Kalman + EMA, deadzone, cap, subpixel ----
            if not is_clutch:
                # Pose-stabilized fingertip (rigging-like normalization)
                stx, sty = stabilized_tip(lms)
                tgt_x = stx * SW
                tgt_y = sty * SH

                # Kalman predict/update
                kf.predict()
                kf.update([tgt_x, tgt_y])
                kx, ky = kf.value()

                # EMA after Kalman for final butter
                if ema_ix is None:
                    ema_ix, ema_iy = kx, ky
                else:
                    ema_ix = EMA_ALPHA * kx + (1 - EMA_ALPHA) * ema_ix
                    ema_iy = EMA_ALPHA * ky + (1 - EMA_ALPHA) * ema_iy

                dx = ema_ix - cursor_x
                dy = ema_iy - cursor_y

                # Deadzone to suppress tremor
                if abs(dx) < DEADZONE_PX: dx = 0.0
                if abs(dy) < DEADZONE_PX: dy = 0.0

                # Cap sudden jumps
                mag = math.hypot(dx, dy)
                if mag > MAX_STEP_PX and mag > 0:
                    s = MAX_STEP_PX / mag
                    dx *= s
                    dy *= s

                # Subpixel accumulation
                frac_x += dx
                frac_y += dy
                step_x = int(frac_x)
                step_y = int(frac_y)
                frac_x -= step_x
                frac_y -= step_y

                if step_x != 0 or step_y != 0:
                    cursor_x += step_x
                    cursor_y += step_y
                    pyautogui.moveTo(cursor_x, cursor_y)

            # ---- PINCH detection with debounce ----
            if not is_clutch:
                is_pinch_now = dist(lms[4], lms[8]) < PINCH_DIST
                if is_pinch_now:
                    pinch_stable_count = min(PINCH_DEBOUNCE_FRAMES, pinch_stable_count + 1)
                else:
                    pinch_stable_count = max(-PINCH_DEBOUNCE_FRAMES, pinch_stable_count - 1)

                if not pinch_active and pinch_stable_count >= PINCH_DEBOUNCE_FRAMES:
                    pinch_active = True
                elif pinch_active and pinch_stable_count <= -PINCH_DEBOUNCE_FRAMES:
                    pyautogui.rightClick()
                    pinch_active = False

            # ---- SCROLL with fast sensitivity and smooth inertia ----
            if not is_clutch:
                if pinch_active:
                    if prev_scroll_y is None:
                        prev_scroll_y = lms[8].y
                    dy_f = lms[8].y - prev_scroll_y
                    prev_scroll_y = lms[8].y

                    if abs(dy_f) > SCROLL_THRESHOLD:
                        scroll_velocity += (-dy_f) * SCROLL_SENS
                else:
                    prev_scroll_y = None

                # inertia loop
                if abs(scroll_velocity) > 0.5:
                    step = int(scroll_velocity / 50.0)
                    if step != 0:
                        pyautogui.scroll(step)
                        scroll_velocity -= step * 50.0
                    scroll_velocity *= SCROLL_INERTIA
                else:
                    scroll_velocity = 0.0

            # ---- ALT+TAB (rate-limited, stable gesture) ----
            index_ext  = finger_extended(lms[8],  lms[6])
            middle_ext = finger_extended(lms[12], lms[10])
            ring_ext   = finger_extended(lms[16], lms[14])
            pinky_ext  = finger_extended(lms[20], lms[18])

            gesture_tab = (index_ext and middle_ext and ring_ext and not pinky_ext)

            if gesture_tab and not is_clutch:
                if not tab_active:
                    tab_active = True
                    tab_next_time = time.time() + TAB_REPEAT_DELAY
                    pyautogui.keyDown("alt")
                    alt_held = True
                    pyautogui.press("tab")
                else:
                    if time.time() >= tab_next_time:
                        pyautogui.press("tab")
                        tab_next_time = time.time() + TAB_REPEAT_DELAY
            else:
                if tab_active:
                    tab_active = False
                if alt_held:
                    pyautogui.keyUp("alt")
                    alt_held = False

        # spin immediately to push CPU; no sleep
        # loop continues tight

finally:
    # ================= CLEANUP =================
    try:
        stop_event.put(True, timeout=0.01)
    except:
        pass
    try:
        cap.release()
    except:
        pass
    try:
        cv2.destroyAllWindows()
    except:
        pass
    if alt_held:
        pyautogui.keyUp("alt")
    print("Gesture Mouse stopped cleanly")