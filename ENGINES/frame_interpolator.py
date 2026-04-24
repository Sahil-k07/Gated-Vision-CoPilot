import cv2
import numpy as np

class OpticalFlowEngine:
    def __init__(self):
        self.grid_x, self.grid_y = np.meshgrid(np.arange(800), np.arange(500))
        self.grid_x = self.grid_x.astype(np.float32)
        self.grid_y = self.grid_y.astype(np.float32)

    def generate_intermediate_frame(self, frame_a, frame_b):
        gray_a = cv2.cvtColor(frame_a, cv2.COLOR_BGR2GRAY)
        gray_b = cv2.cvtColor(frame_b, cv2.COLOR_BGR2GRAY)

        # --- SCENE CUT DETECTOR ---
        # Calculate how drastically the pixels changed between frames
        mean_diff = np.mean(cv2.absdiff(gray_a, gray_b))
        
        # If the scene changed too much (teleporting), abort interpolation to prevent ghosting
        if mean_diff > 15.0: 
            return frame_a 

        flow = cv2.calcOpticalFlowFarneback(
            gray_a, gray_b, None, 
            pyr_scale=0.5, levels=3, winsize=15, 
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )

        half_flow = flow * 0.5
        map_x = self.grid_x + half_flow[..., 0]
        map_y = self.grid_y + half_flow[..., 1]

        warped_a = cv2.remap(frame_a, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        
        # Favor the warped frame heavily to reduce the double-exposure look
        synthetic_frame = cv2.addWeighted(warped_a, 0.85, frame_b, 0.15, 0)
        
        return synthetic_frame