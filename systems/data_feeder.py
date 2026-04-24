import os
import cv2
import numpy as np

class GatedDataFeeder:
    def __init__(self, folder_path):
        self.folder_path = folder_path
        # List all images in the folder and sort them to keep the sequence
        self.image_files = sorted([f for f in os.listdir(folder_path) if f.endswith(('.png', '.jpg'))])
        self.current_idx = 0

    def get_next_frame(self):
        if not self.image_files:
            return None
        
        file_path = os.path.join(self.folder_path, self.image_files[self.current_idx])
        img = cv2.imread(file_path)
        
        # Increment index to move to next frame, loop back if at the end
        self.current_idx = (self.current_idx + 1) % len(self.image_files)
        
        return img