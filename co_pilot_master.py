import cv2
import os
import numpy as np
import whisper
import sounddevice as sd
import keyboard
import warnings
import threading
import queue
import re
import time
from ENGINES.intent_engine import ConversationalBrain
from ENGINES.vision_engine import VisionEngine
from ENGINES.frame_interpolator import OpticalFlowEngine
from systems.car_systems import SmartVehicle
import psutil
import torch

# --- HARDWARE CHECK ---
print(f"--- HARDWARE CHECK ---")
print(f"CUDA GPU Available: {torch.cuda.is_available()}")

print("Elevating CPU Priority to HIGH...")
try:
    p = psutil.Process(os.getpid())
    p.nice(psutil.HIGH_PRIORITY_CLASS) 
    print("CPU Priority: HIGH")
except Exception as e:
    print(f"Could not elevate CPU priority: {e}")

# --- CONFIGURATION ---
DATA_PATH = r"E:\convo_project\gated2gated\data\gated1_8bit" 
DEPTH_PATH = r"E:\convo_project\gated2depth\real\depth_hdl64_gated_compressed" 

warnings.filterwarnings("ignore")
print("\n--- System Initializing ---")

if not os.path.exists(DATA_PATH) or not os.path.exists(DEPTH_PATH):
    print(f"CRITICAL ERROR: Folder paths not found on E: drive.")
    input("Press Enter to exit...")
    exit()

def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]

image_files = sorted([f for f in os.listdir(DATA_PATH) if f.endswith('.png')], key=natural_sort_key)
depth_files = sorted([f for f in os.listdir(DEPTH_PATH) if f.endswith('.npz')], key=natural_sort_key)

# --- ASYNCHRONOUS I/O BUFFER STREAM ---
class StreamBuffer:
    def __init__(self, images, depths, img_dir, depth_dir, max_queue=30):
        self.images = images
        self.depths = depths
        self.img_dir = img_dir
        self.depth_dir = depth_dir
        self.Q = queue.Queue(maxsize=max_queue)
        self.stopped = False
        self.idx = 0
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def update(self):
        while not self.stopped:
            if not self.Q.full():
                if self.idx >= len(self.images): self.idx = 0 
                img_path = os.path.join(self.img_dir, self.images[self.idx])
                frame = cv2.imread(img_path)
                if frame is not None: frame = cv2.resize(frame, (800, 500))
                depth_resized = None
                if self.idx < len(self.depths):
                    try:
                        npz = np.load(os.path.join(self.depth_dir, self.depths[self.idx]))
                        raw_depth = npz[npz.files[0]]
                        depth_resized = cv2.resize(raw_depth, (800, 500), interpolation=cv2.INTER_NEAREST)
                    except: pass
                self.Q.put((frame, depth_resized))
                self.idx += 1
            else:
                time.sleep(0.01)

    def read(self): return self.Q.get()
    def stop(self): self.stopped = True

print("Pre-loading frames into RAM Buffer...")
stream = StreamBuffer(image_files, depth_files, DATA_PATH, DEPTH_PATH)
time.sleep(1) 

# --- INIT ENGINES ---
print("Loading Whisper Neural Net...")
model = whisper.load_model("tiny.en")
print("Loading Vision and System Engines...")
brain = ConversationalBrain()
car = SmartVehicle(vehicle_type="Hybrid")
vision = VisionEngine()
flow_engine = OpticalFlowEngine()

# --- GLOBAL STATE ---
is_processing = False
hud_status_msg = "SYSTEM ONLINE"
current_hazard_dist = 100.0 # Standardized variable name
rel_velocity = 0.0
snapshot_thumbnail = None
previous_display_frame = None 

# --- OS-NATIVE TTS ---
def speak(text):
    global hud_status_msg
    print(f"🤖 AI: {text}")
    hud_status_msg = f"AI: {text}"
    def os_tts():
        import subprocess
        clean_text = re.sub(r'[^a-zA-Z0-9\s.,!?]', '', text)
        safe_text = clean_text.replace('"', '').replace("'", "")
        cmd = f'Add-Type -AssemblyName System.Speech; $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; $synth.Rate = 2; $synth.Speak("{safe_text}")'
        subprocess.run(['powershell', '-Command', cmd], creationflags=subprocess.CREATE_NO_WINDOW)
    threading.Thread(target=os_tts, daemon=True).start()

# --- INTERACTION WORKER ---
def interaction_worker(snap_dist, rel_v): 
    global is_processing, hud_status_msg, snapshot_thumbnail
    try: import winsound; winsound.Beep(750, 150)
    except: pass

    hud_status_msg = "🎤 LISTENING (5s)..."
    print(f"\n[RECORDING...] Hazard Dist: {snap_dist}m | Rel Vel: {rel_v}m/s")
    
    audio = sd.rec(int(5 * 16000), samplerate=16000, channels=1, dtype='float32')
    sd.wait() 
    
    hud_status_msg = "⚙️ TRANSCRIBING..."
    result = model.transcribe(np.squeeze(audio))
    transcript = result["text"].strip()
    print(f"👤 YOU: {transcript}")
    
    if len(transcript) > 2:
        hud_status_msg = "⚙️ THINKING..."
        braking_req = car.get_braking_distance()
        ai_response = brain.think(transcript, car.speed, snap_dist, rel_v, car.type, car.weather, braking_req)
        speak(ai_response)
    else:
        speak("I didn't catch that.")
        
    is_processing = False
    snapshot_thumbnail = None

# --- MAIN ADAS LOOP ---
while True:
    start_time = time.time() 
    car.update_telemetry()
    current_frame, depth_resized = stream.read()
    if current_frame is None: continue

    # 1. AI Vision Processing
    current_hazard_dist, rel_velocity, yolo_frame = vision.analyze_frame(current_frame, depth_map=depth_resized)
    display_frame = yolo_frame.copy()
    
    # 2. HUD Drawing
    overlay = display_frame.copy()
    cv2.rectangle(overlay, (0, 0), (800, 55), (15, 15, 20), -1)   
    cv2.rectangle(overlay, (0, 460), (800, 500), (15, 15, 20), -1) 
    cv2.addWeighted(overlay, 0.8, display_frame, 0.2, 0, display_frame)
    
    # Top HUD
    cv2.putText(display_frame, f"SYS: {car.type.upper()} | VEL: {int(car.speed)} KM/H | TGT: {int(current_hazard_dist)}m", 
                (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    
    weather_color = (0, 255, 0) if car.weather == "CLEAR" else (255, 150, 0) if car.weather == "RAIN" else (255, 255, 255)
    cv2.putText(display_frame, f"WTHR: {car.weather} | MU: {car.friction_mu:.2f} | MIN BRAKE: {int(car.get_braking_distance())}m", 
                (450, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, weather_color, 1, cv2.LINE_AA)
    
    # Bottom HUD
    cv2.putText(display_frame, hud_status_msg, (20, 485), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

    if is_processing and snapshot_thumbnail is not None:
        display_frame[70:195, 580:780] = cv2.resize(snapshot_thumbnail, (200, 125))
        cv2.rectangle(display_frame, (580, 70), (780, 195), (255, 255, 0), 2)

    # 3. INTERPOLATION (DLSS Logic)
    if previous_display_frame is not None:
        synthetic_frame = flow_engine.generate_intermediate_frame(previous_display_frame, display_frame)
        cv2.imshow("Gated Vision Co-Pilot", synthetic_frame)
        cv2.waitKey(15) 

    cv2.imshow("Gated Vision Co-Pilot", display_frame)
    previous_display_frame = display_frame.copy()

    # 4. CONTROLS
    # 4. CONTROLS
    if keyboard.is_pressed('space') and not is_processing:
        is_processing = True
        # NEW: Capture the frame with the boxes ALREADY DRAWN for the thumbnail
        snapshot_thumbnail = yolo_frame.copy() 
        threading.Thread(target=interaction_worker, args=(current_hazard_dist, rel_velocity), daemon=True).start()
        
    if keyboard.is_pressed('1'): car.set_weather("CLEAR")
    if keyboard.is_pressed('2'): car.set_weather("RAIN")
    if keyboard.is_pressed('3'): car.set_weather("SNOW")
        
    if cv2.waitKey(1) & 0xFF == ord('q'): 
        stream.stop()
        cv2.destroyAllWindows()
        os._exit(0)

cv2.destroyAllWindows()