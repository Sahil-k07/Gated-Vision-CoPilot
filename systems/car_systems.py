import random

class SmartVehicle:
    def __init__(self, vehicle_type="Hybrid"):
        self.type = vehicle_type
        self.speed = 45.0 # Starting speed
        self.weather = "CLEAR"
        self.friction_mu = 0.75 # Default dry asphalt friction

    def update_telemetry(self):
        # Simulate slight speed fluctuations
        self.speed += (random.random() * 2 - 1)
        self.speed = max(0, min(120, self.speed)) 

    def set_weather(self, condition):
        """Dynamically alters the physics of the vehicle."""
        self.weather = condition.upper()
        if self.weather == "RAIN":
            self.friction_mu = 0.40
        elif self.weather == "SNOW":
            self.friction_mu = 0.20
        else:
            self.weather = "CLEAR"
            self.friction_mu = 0.75
            
    def get_braking_distance(self):
        """Calculates absolute minimum stopping distance based on current weather physics."""
        v_mps = self.speed / 3.6 # Convert km/h to m/s
        gravity = 9.81
        # Kinematic equation: d = v^2 / (2 * mu * g)
        braking_dist = (v_mps ** 2) / (2 * self.friction_mu * gravity)
        return braking_dist