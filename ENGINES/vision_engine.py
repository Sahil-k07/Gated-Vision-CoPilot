import cv2
import numpy as np
import math
from ultralytics import YOLO
import time

class VisionEngine:
    def __init__(self):
        print("Loading YOLOv8 Neural Network...")
        self.model = YOLO('yolov8n.pt') 
        self.distance_history = [] 
        self.tracked_objects = {} 
        self.next_obj_id = 0

    def _custom_denoise(self, frame):
        canvas = np.zeros_like(frame, dtype=np.uint16)
        canvas[1:-1, 1:-1] += frame[0:-2, 0:-2]
        canvas[1:-1, 1:-1] += frame[0:-2, 1:-1]
        canvas[1:-1, 1:-1] += frame[0:-2, 2:]
        canvas[1:-1, 1:-1] += frame[1:-1, 0:-2]
        canvas[1:-1, 1:-1] += frame[1:-1, 1:-1]
        canvas[1:-1, 1:-1] += frame[1:-1, 2:]
        canvas[1:-1, 1:-1] += frame[2:, 0:-2]
        canvas[1:-1, 1:-1] += frame[2:, 1:-1]
        canvas[1:-1, 1:-1] += frame[2:, 2:]
        
        denoised_core = (canvas[1:-1, 1:-1] / 9).astype(np.uint8)
        final_frame = frame.copy()
        final_frame[1:-1, 1:-1] = denoised_core
        return final_frame

    def analyze_frame(self, frame, depth_map=None):
        height, width = frame.shape[:2]
        clean_frame = self._custom_denoise(frame)
        results = self.model(clean_frame, verbose=False, half=True, device=0) 
        annotated_frame = results[0].plot()
        
        current_frame_closest = 100.0 
        closest_rel_vel = 0.0 
        critical_classes = [0, 1, 2, 3, 5, 6, 7] 
        horizon_y = int(height * 0.45)

        current_detections = []
        for box in results[0].boxes:
            cls = int(box.cls[0])
            if cls in critical_classes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                center_y = (y1 + y2) / 2.0
                center_x = (x1 + x2) / 2.0
                
                if center_y < horizon_y: continue 
                t = (center_y - horizon_y) / (height - horizon_y) 
                lane_left = width * (0.45 - 0.25 * t)
                lane_right = width * (0.55 + 0.25 * t)
                if x1 > lane_right or x2 < lane_left: continue 

                pixel_height = float(y2 - y1)
                heuristic_dist = 700.0 / (pixel_height + 1) 

                if depth_map is not None:
                    box_w, box_h = x2 - x1, y2 - y1
                    px1, px2 = max(0, int(x1 + box_w*0.3)), min(width, int(x1 + box_w*0.7))
                    py1, py2 = max(0, int(y1 + box_h*0.6)), min(height, int(y1 + box_h*0.9))
                    patch = depth_map[py1:py2, px1:px2]
                    valid_depths = patch[(patch > 0.5) & (patch < 120)]
                    raw_dist = np.percentile(valid_depths, 25) if len(valid_depths) > 10 else heuristic_dist
                else:
                    raw_dist = heuristic_dist
                
                current_detections.append({'cx': center_x, 'cy': center_y, 'box': (x1, y1, x2, y2), 'dist': raw_dist})

        # --- TRACKING LOGIC ---
        new_tracked_objects = {}
        for det in current_detections:
            matched_id, min_dist = None, float('inf')
            for obj_id, trk in self.tracked_objects.items():
                last_cx, last_cy = trk['history'][-1]
                dist = math.hypot(det['cx'] - last_cx, det['cy'] - last_cy)
                if dist < 80 and dist < min_dist: 
                    min_dist, matched_id = dist, obj_id

            if matched_id is not None:
                new_dist_history = self.tracked_objects[matched_id]['dist_history'] + [det['dist']]
                new_history = self.tracked_objects[matched_id]['history'] + [(det['cx'], det['cy'])]
                if len(new_dist_history) > 15: new_dist_history.pop(0)
                if len(new_history) > 15: new_history.pop(0)
                
                # Rel Vel calculation (Delta Distance / Delta Time)
                rel_vel = (new_dist_history[-5] - new_dist_history[-1]) / (5.0 / 24.0) if len(new_dist_history) >= 5 else 0
                new_tracked_objects[matched_id] = {'history': new_history, 'dist_history': new_dist_history, 'box': det['box'], 'rel_vel': rel_vel}
                
                if det['dist'] < current_frame_closest:
                    current_frame_closest = det['dist']
                    closest_rel_vel = rel_vel
            else:
                new_tracked_objects[self.next_obj_id] = {'history': [(det['cx'], det['cy'])], 'dist_history': [det['dist']], 'box': det['box'], 'rel_vel': 0}
                self.next_obj_id += 1
        self.tracked_objects = new_tracked_objects

        # --- RADAR RENDERING ---
        radar_w, radar_h = 200, 200
        radar_img = np.zeros((radar_h, radar_w, 3), dtype=np.uint8)
        
        # 1. Draw static background UI (Arcs and Labels)
        vehicle_pos = (radar_w // 2, radar_h - 15)
        cv2.circle(radar_img, vehicle_pos, 5, (255, 255, 255), -1) # Our Car
        
        for d in [25, 50, 75]:
            # Scale distance (0-100m) to pixels (185-10px)
            arc_radius_y = int((d / 100.0) * (radar_h - 20))
            arc_center = vehicle_pos
            cv2.ellipse(radar_img, arc_center, (radar_w // 2, arc_radius_y), 0, 180, 360, (60, 60, 60), 1)
            cv2.putText(radar_img, f"{d}m", (5, radar_h - 15 - arc_radius_y), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (100, 100, 100), 1)

        # 2. Draw dynamic tracked objects
        for obj_id, trk in self.tracked_objects.items():
            dist = trk['dist_history'][-1]
            rel_vel = trk['rel_vel']
            cx = trk['history'][-1][0]
            
            is_critical = False
            # If closing speed is high and impact time < 3 seconds
            if rel_vel > 1.5 and (dist / rel_vel) < 3.0: 
                is_critical = True
            
            # Map distance to Y
            safe_dist = min(max(dist, 1), 100)
            ry = radar_h - 15 - int((safe_dist / 100.0) * (radar_h - 20))
            
            # Map image X to Radar X
            # nx ranges from -1.0 (left edge) to 1.0 (right edge)
            nx = (cx - (width / 2.0)) / (width / 2.0)
            rx = int((radar_w / 2) + (nx * (radar_w / 3))) # Reduced horizontal spread for realism
            rx = min(max(rx, 10), radar_w - 10)
            
            color = (0, 0, 255) if is_critical else (0, 255, 0)
            cv2.circle(radar_img, (rx, ry), 4, color, -1)
            cv2.putText(radar_img, str(obj_id), (rx + 5, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

        # --- HUD STITCHING ---
        # Add a border to the radar
        cv2.rectangle(radar_img, (0, 0), (radar_w-1, radar_h-1), (100, 100, 100), 1)
        
        margin = 20
        y_off = height - radar_h - margin
        x_off = width - radar_w - margin
        
        # Stitch into main frame
        annotated_frame[y_off:y_off+radar_h, x_off:x_off+radar_w] = radar_img
        cv2.putText(annotated_frame, "PROXIMITY RADAR", (x_off, y_off - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        return round(current_frame_closest, 1), round(closest_rel_vel, 1), annotated_frame