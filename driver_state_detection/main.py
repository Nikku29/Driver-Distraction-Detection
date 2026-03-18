import time
import pprint
import threading
import queue
import sys

import cv2
import mediapipe as mp
import numpy as np

# Hide Pygame welcome message
import os
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"
import pygame
import pygame.joystick

from attention_scorer import AttentionScorer as AttScorer
from eye_detector import EyeDetector as EyeDet
from parser import get_args
from pose_estimation import HeadPoseEstimator as HeadPoseEst
from utils import get_landmarks, load_camera_parameters

# --- 3-TIER STATE CONTROLLER ---
class StateController:
    def __init__(self):
        self.tier = 0  # 0: Normal, 1: Caution, 2: Warning, 3: Emergency
        self.alert_start_time = 0
        self.eyes_open_frames = 0
        
    def update(self, t_now, asleep, tired, looking_away, distracted):
        # Asymmetric Reset Logic (Zero-Time Kill)
        if not (asleep or tired or looking_away or distracted):
            self.eyes_open_frames += 1
            if self.eyes_open_frames >= 5: # Require 5 frames of good attention to fully reset
                self.tier = 0
                self.alert_start_time = 0
                if alert_sound:
                    alert_sound.stop()
            return

        # If we reach here, there is some distraction
        self.eyes_open_frames = 0
        
        if self.tier == 0:
            self.tier = 1
            self.alert_start_time = t_now
            
        duration = t_now - self.alert_start_time
        
        # Escalation Logic
        if asleep or distracted or duration > 6.0:
            self.tier = 3
        elif tired or duration > 4.0:
            self.tier = max(self.tier, 2)
        elif looking_away or duration > 2.0:
            self.tier = max(self.tier, 1)

# Initialize State Controller
state_ctrl = StateController()

# Initialize pygame mixer and joystick
pygame.mixer.init()
pygame.joystick.init()

joysticks = [pygame.joystick.Joystick(i) for i in range(pygame.joystick.get_count())]
for joystick in joysticks:
    joystick.init()

try:
    alert_sound = pygame.mixer.Sound('driver_state_detection/alert.wav')
except:
    alert_sound = None
def main():
    args = get_args()

    if not cv2.useOptimized():
        try:
            cv2.setUseOptimized(True)  # set OpenCV optimization to True
        except Exception as e:
            print(
                f"OpenCV optimization could not be set to True, the script may be slower than expected.\nError: {e}"
            )

    if args.camera_params:
        camera_matrix, dist_coeffs = load_camera_parameters(args.camera_params)
    else:
        camera_matrix, dist_coeffs = None, None

    if args.verbose:
        print("Arguments and Parameters used:\n")
        pprint.pp(vars(args), indent=4)
        print("\nCamera Matrix:")
        pprint.pp(camera_matrix, indent=4)
        print("\nDistortion Coefficients:")
        pprint.pp(dist_coeffs, indent=4)
        print("\n")

    """instantiation of mediapipe face mesh model. This model give back 478 landmarks
    if the rifine_landmarks parameter is set to True. 468 landmarks for the face and
    the last 10 landmarks for the irises
    """
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    base_options = mp_python.BaseOptions(model_asset_path='driver_state_detection/face_landmarker.task')
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5)
    Detector = vision.FaceLandmarker.create_from_options(options)

    # instantiation of the Eye Detector and Head Pose estimator objects
    Eye_det = EyeDet(show_processing=args.show_eye_proc)

    Head_pose = HeadPoseEst(
        show_axis=args.show_axis, camera_matrix=camera_matrix, dist_coeffs=dist_coeffs
    )

    # timing variables
    prev_time = time.perf_counter()
    fps = 0.0  # Initial FPS value

    t_now = time.perf_counter()

    # instantiation of the attention scorer object, with the various thresholds
    # NOTE: set verbose to True for additional printed information about the scores
    Scorer = AttScorer(
        t_now=t_now,
        ear_thresh=args.ear_thresh,
        gaze_time_thresh=args.gaze_time_thresh,
        roll_thresh=args.roll_thresh,
        pitch_thresh=args.pitch_thresh,
        yaw_thresh=args.yaw_thresh,
        ear_time_thresh=args.ear_time_thresh,
        gaze_thresh=args.gaze_thresh,
        pose_time_thresh=args.pose_time_thresh,
        verbose=args.verbose,
    )

    # setup threaded video capture
    video_queue = queue.Queue(maxsize=1)
    
    def capture_frames(cap, q):
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                q.put(None) # Signal end of stream
                break
            
            # if the frame comes from webcam, flip it so it looks like a mirror.
            if args.camera == 0:
                frame = cv2.flip(frame, 2)
                
            # Clear the old frame and put the new one to avoid latency
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            
            q.put(frame)

    # capture the input from the default system camera (camera number 0)
    # Try DSHOW first (fastest on native Windows webcams), then fall back to default
    # which works better with virtual cameras like DroidCam
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("CAP_DSHOW failed, trying default backend (DroidCam/virtual cameras)...")
        cap = cv2.VideoCapture(args.camera)
    
    # Request MJPG encoding & 720p 30fps (60fps may not be supported by all cameras)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize internal buffer lag
    
    if not cap.isOpened():  # if the camera can't be opened exit the program
        print("Cannot open camera")
        exit()
        
    capture_thread = threading.Thread(target=capture_frames, args=(cap, video_queue), daemon=True)
    capture_thread.start()

    # calibration variables
    calibration_frames_max = 150
    calibration_frame_count = 0
    calibration_ear_scores = []
    calibration_gaze_scores = []
    
    # Colors for HUD
    HUD_GREEN = (50, 205, 50)
    HUD_YELLOW = (0, 255, 255) # BGR
    HUD_ORANGE = (0, 165, 255)
    HUD_RED = (0, 0, 255)
    

    # Temporal smoothing queues
    from collections import deque
    smooth_window = 5
    ear_q = deque(maxlen=smooth_window)
    gaze_q = deque(maxlen=smooth_window)
    roll_q = deque(maxlen=smooth_window)
    pitch_q = deque(maxlen=smooth_window)
    yaw_q = deque(maxlen=smooth_window)

    # CLAHE (Contrast Limited Adaptive Histogram Equalization) for low-light enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    while True:  # infinite loop for webcam video capture
        
        frame = video_queue.get()
        if frame is None:
            print("Can't receive frame from camera/stream end")
            break

        # --- Correct FPS Calculation ---
        t_now = time.perf_counter()
        elapsed_time = t_now - prev_time
        prev_time = t_now

        if elapsed_time > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / elapsed_time)  # Smoothed EMA FPS

        # start the tick counter for computing the processing time for each frame
        e1 = cv2.getTickCount()

        # --- Low-Light Enhancement (CLAHE) ---
        # Convert to LAB, enhance L channel, convert back
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        frame = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        # transform the BGR frame in grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # get the frame size
        frame_size = frame.shape[1], frame.shape[0]

        # apply a bilateral filter to lower noise but keep frame details. create a 3D matrix from gray image to give it to the model
        gray = np.expand_dims(gray, axis=2)
        gray = np.concatenate([gray, gray, gray], axis=2)

        # find the faces using the face mesh model
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=gray)
        # Using detect_for_video with time.time() * 1000 for precision tracking
        timestamp_ms = int(time.time() * 1000)
        detection_result = Detector.detect_for_video(mp_image, timestamp_ms)
        lms = detection_result.face_landmarks if detection_result.face_landmarks else None
        
        # --- Graceful Degradation (Low Light) ---
        if not lms:
            hud_color = HUD_ORANGE
            alert_text = "Low Visibility/No Face Found"
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), HUD_ORANGE, -1)
            cv2.putText(frame, alert_text, (int(frame.shape[1]/2) - 150, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


        if lms:  # process the frame only if at least a face is found
            # getting face landmarks and then take only the bounding box of the biggest face
            landmarks = get_landmarks(lms)

            # shows the eye keypoints (can be commented)
            Eye_det.show_eye_keypoints(
                color_frame=frame, landmarks=landmarks, frame_size=frame_size
            )

            # compute the EAR score of the eyes
            ear_raw = Eye_det.get_EAR(landmarks=landmarks)
            if ear_raw is not None:
                ear_q.append(ear_raw)
            ear = sum(ear_q) / len(ear_q) if ear_q else None

            # compute the *rolling* PERCLOS score and state of tiredness
            # if you don't want to use the rolling PERCLOS, use the get_PERCLOS method instead
            tired, perclos_score = Scorer.get_rolling_PERCLOS(t_now, ear_raw)

            # compute the Gaze Score
            gaze_raw = Eye_det.get_Gaze_Score(
                frame=gray, landmarks=landmarks, frame_size=frame_size
            )
            if gaze_raw is not None:
                gaze_q.append(gaze_raw)
            gaze = sum(gaze_q) / len(gaze_q) if gaze_q else None

            # compute the head pose
            frame_det, roll_raw, pitch_raw, yaw_raw = Head_pose.get_pose(
                frame=frame, landmarks=landmarks, frame_size=frame_size
            )
            if roll_raw is not None:
                roll_q.append(roll_raw[0])
                pitch_q.append(pitch_raw[0])
                yaw_q.append(yaw_raw[0])
            
            roll = np.array([sum(roll_q) / len(roll_q)]) if roll_q else None
            pitch = np.array([sum(pitch_q) / len(pitch_q)]) if pitch_q else None
            yaw = np.array([sum(yaw_q) / len(yaw_q)]) if yaw_q else None

            # evaluate the scores for EAR, GAZE and HEAD POSE
            asleep, looking_away, distracted = Scorer.eval_scores(
                t_now=t_now,
                ear_score=ear,
                gaze_score=gaze,
                head_roll=roll,
                head_pitch=pitch,
                head_yaw=yaw,
            )

            if frame_det is not None:
                frame = frame_det

            # --- 1) LOW LIGHT / GRACEFUL DEGRADATION ---
            # If the face is detected but confidence is low (using a proxy metric or just checking if landmarks exist)
            # In Mediapipe Tasks, if landmarks are returned it's usually confident, 
            # but we can set a flag. For simplicity, we just use the presence of landmarks.
            hud_color = HUD_GREEN
            alert_text = None
            
            # --- 2) CALIBRATION LAYER ---
            if calibration_frame_count < calibration_frames_max:
                if ear is not None:
                    calibration_ear_scores.append(ear)
                if gaze is not None:
                    calibration_gaze_scores.append(gaze)
                
                calibration_frame_count += 1
                hud_color = HUD_ORANGE
                cv2.putText(frame, "Calibrating... Please look at the road naturally.", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, HUD_ORANGE, 2)
                
                # Draw Progress Bar
                progress = int((calibration_frame_count / calibration_frames_max) * 400)
                cv2.rectangle(frame, (10, 40), (10 + progress, 55), HUD_ORANGE, -1)
                cv2.rectangle(frame, (10, 40), (410, 55), (255, 255, 255), 2)
                
                if calibration_frame_count == calibration_frames_max:
                    # Calibration Complete: Calculate Mean and StdDev
                    ear_mean = np.mean(calibration_ear_scores)
                    ear_std = np.std(calibration_ear_scores)
                    gaze_mean = np.mean(calibration_gaze_scores)
                    gaze_std = np.std(calibration_gaze_scores)
                    
                    # Update Scorer Thresholds dynamically
                    Scorer.ear_thresh = ear_mean - (2 * ear_std)
                    Scorer.gaze_thresh = gaze_mean + (2 * gaze_std)
                    print(f"Calibration Complete - New EAR Thresh: {Scorer.ear_thresh:.3f}, Gaze Thresh: {Scorer.gaze_thresh:.3f}")
                
            else:
                # --- 3) TEMPORAL SMOOTHING & HYSTERESIS (3-TIER STATE CONTROLLER) ---
                state_ctrl.update(t_now, asleep, tired, looking_away, distracted)
                
                if state_ctrl.tier == 0:
                    hud_color = HUD_GREEN
                    alert_text = None
                
                elif state_ctrl.tier == 1:
                    hud_color = HUD_YELLOW
                    alert_text = "CAUTION: PAY ATTENTION"
                    cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), HUD_YELLOW, -1)
                    cv2.putText(frame, alert_text, (int(frame.shape[1]/2) - 150, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                    
                elif state_ctrl.tier >= 2:
                    hud_color = HUD_ORANGE if state_ctrl.tier == 2 else HUD_RED
                    alert_text = "WARNING! WAKE UP!" if state_ctrl.tier == 2 else "EMERGENCY! EYES ON ROAD!"
                    
                    duration = t_now - state_ctrl.alert_start_time
                    
                    # Audio Handling (Escalating)
                    if alert_sound and not pygame.mixer.get_busy():
                        # Tier 2: Beep beep (Play, wait). Tier 3: Continuous Siren 100% volume
                        vol = 0.6 if state_ctrl.tier == 2 else 1.0
                        alert_sound.set_volume(vol)
                        alert_sound.play()
                        
                    # Haptic Handling
                    for joystick in joysticks:
                        # Tier 2: Light rumble. Tier 3: Max intense rumble
                        intensity = 0.5 if state_ctrl.tier == 2 else 1.0
                        joystick.rumble(intensity, intensity, 500)
                        
                    # Flashing Interface
                    if int(t_now * (4 if state_ctrl.tier == 2 else 8)) % 2 == 0: 
                        cv2.rectangle(frame, (0, 0), (frame.shape[1], 60), hud_color, -1)
                        cv2.putText(frame, alert_text, (int(frame.shape[1]/2) - 200, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)


            # --- 4) HUD DRAWING ---
            # Draw semi-transparent HUD background
            overlay = frame.copy()
            cv2.rectangle(overlay, (5, 80), (300, 260), (0, 0, 0), -1)
            frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)
            
            # Draw HUD Border
            cv2.rectangle(frame, (5, 80), (300, 260), hud_color, 2)

            # Draw Stats
            y_pos = 110
            if ear is not None:
                cv2.putText(frame, f"EAR: {ear:.3f}", (15, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, hud_color, 2)
                y_pos += 30
            if gaze is not None:
                cv2.putText(frame, f"Gaze: {gaze:.3f}", (15, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, hud_color, 2)
                y_pos += 30
            cv2.putText(frame, f"PERCLOS: {perclos_score:.3f}", (15, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, hud_color, 2)
            y_pos += 30
            
            if roll is not None and pitch is not None and yaw is not None:
                cv2.putText(frame, f"Roll: {roll.round(1)[0]}", (15, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, hud_color, 1)
                y_pos += 25
                cv2.putText(frame, f"Pitch: {pitch.round(1)[0]}", (15, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, hud_color, 1)
                y_pos += 25
                cv2.putText(frame, f"Yaw: {yaw.round(1)[0]}", (15, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, hud_color, 1)

        # stop the tick counter for computing the processing time for each frame
        e2 = cv2.getTickCount()
        # processign time in milliseconds
        proc_time_frame_ms = ((e2 - e1) / cv2.getTickFrequency()) * 1000
        # print fps and processing time per frame on screen
        if args.show_fps:
            cv2.putText(
                frame,
                "FPS:" + str(round(fps)),
                (10, 400),
                cv2.FONT_HERSHEY_PLAIN,
                2,
                (255, 0, 255),
                1,
            )
        if args.show_proc_time:
            cv2.putText(
                frame,
                "PROC. TIME FRAME:" + str(round(proc_time_frame_ms, 0)) + "ms",
                (10, 430),
                cv2.FONT_HERSHEY_PLAIN,
                2,
                (255, 0, 255),
                1,
            )

        # show the frame on screen
        cv2.imshow("Press 'q' to terminate", frame)

        # if the key "q" is pressed on the keyboard, the program is terminated
        if cv2.waitKey(20) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    return


if __name__ == "__main__":
    main()
