import ollama
import re

class ConversationalBrain:
    def __init__(self):
        print("Initialising Llama 3.2 Tactical Engine...")
        self.model_name = 'llama3.2'
        self.system_prompt = """You are a realistic ADAS Tactical Computer. 
Your goal is to provide situational awareness based STRICTLY on physics.

DECISION LOGIC:
1. SAFE: If Hazard Distance > (Min Braking + 30m), say "Obstacle at [X]m. Path is clear, maintain speed."
2. CAUTION: If Hazard Distance is within 10-30m of Min Braking, say "Obstacle at [X]m. Prepare to decelerate."
3. DANGER: If Hazard Distance <= Min Braking, say "Obstacle at [X]m. BRAKE IMMEDIATELY."

RULES:
- One sentence only.
- Do not mention 'excessive distance' as a reason to brake.
- If the distance is over 80m and weather is CLEAR, usually suggest maintaining speed."""

    def think(self, transcript, current_speed, target_distance, rel_vel, car_type, weather_state, braking_dist):
        # 1. Logic check before the LLM even sees it
        safety_gap = int(target_distance - braking_dist)
        status = "DANGER" if safety_gap <= 10 else "CAUTION" if safety_gap <= 40 else "SAFE"

        # 2. The Prompt: Examples are the only way to stop Llama from yapping
        prompt = f"""
        TASK: Act as an ADAS computer. Use the DATA provided.
        
        EXAMPLES:
        Data: {{'dist': 100, 'brake': 30, 'gap': 70}} -> Output: Obstacle at 100m. Path clear, maintain speed.
        Data: {{'dist': 50, 'brake': 35, 'gap': 15}} -> Output: Obstacle at 50m. Prepare to decelerate.
        Data: {{'dist': 30, 'brake': 35, 'gap': -5}} -> Output: Obstacle at 30m. BRAKE IMMEDIATELY.

        CURRENT DATA:
        {{'dist': {int(target_distance)}, 'brake': {int(braking_dist)}, 'gap': {safety_gap}, 'status': '{status}'}}
        
        Driver: {transcript}
        Output:"""

        try:
            response = ollama.chat(model='llama3.2', messages=[{'role': 'user', 'content': prompt}])
            raw_text = response['message']['content'].strip()
            
            # Clean up the output in case it still adds "Output:" or quotes
            clean_text = raw_text.replace("Output:", "").replace('"', '').strip()
            return clean_text
        except:
            return f"Obstacle at {int(target_distance)}m. Status {status}."