# Gated-Vision ADAS Co-Pilot
**A Real-time, Air-Gapped Perception & Cognitive Reasoning Engine for Low-Visibility Navigation**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Llama 3.2](https://img.shields.io/badge/LLM-Llama_3.2-orange.svg)](https://ai.meta.com/llama/)
[![YOLOv8](https://img.shields.io/badge/Vision-YOLOv8-green.svg)](https://ultralytics.com/)
[![CUDA](https://img.shields.io/badge/Hardware-CUDA_RTX_3050-green.svg)]()

## 🚀 Project Overview
The **Gated-Vision Co-Pilot** is an Advanced Driver Assistance System (ADAS) prototype designed to solve navigation challenges in extreme environments where standard RGB cameras fail. By utilizing an **808nm Gated Thermal IR dataset**, the system performs sensor fusion and physics-grounded reasoning to provide tactical driving advice.

This project implements a full-stack robotics pipeline—from asynchronous hardware-level data ingestion to high-level cognitive decision-making using **Llama 3.2**.

---

## 🛠️ Technical Innovations

### **1. Gated2Depth Perception & Radar Mapping**
Standard computer vision struggles with depth in low light. This system utilizes a Gated-IR to Depth heuristic to generate real-time proximity maps.
* **Top-Down Radar:** Detections are projected into a 2D polar-coordinate radar HUD, providing 360° situational awareness.
* **Centroid Tracking:** Objects are tracked over 15-frame windows to eliminate detection noise.

### **2. Predictive Analytics (Time-to-Collision)**
The system doesn't just measure distance; it tracks **Relative Velocity** ($\Delta d / \Delta t$). 
* **Predictive Safety:** The engine calculates **TTC (Time-to-Collision)** to differentiate between a stationary hazard and a closing-speed threat.

### **3. Dynamic Kinematic Physics Engine**
The Co-Pilot dynamically adjusts safety thresholds based on the **Coefficient of Friction ($\mu$)**.
* **Braking Math:** Minimum braking distance ($d$) is calculated in real-time using:
    $$d = \frac{v^2}{2 \mu g}$$
* **Weather Modes:** Includes simulation for **Clear ($\mu=0.75$)**, **Rain ($\mu=0.40$)**, and **Snow ($\mu=0.20$)**.

### **4. Edge AI & Air-Gapped Privacy**
Designed for 100% offline operation on edge devices:
* **LLM:** Llama 3.2 (3B) running locally via Ollama.
* **Vision:** YOLOv8n optimized with custom denoising and half-precision (FP16) inference.
* **Speech:** OpenAI Whisper (STT) and Windows Native SAPI5 (TTS) for zero-latency interaction.

---

## 🏗️ System Architecture

* **`ENGINES/vision_engine.py`**: Handles YOLO detection, custom spatial filtering, and Radar UI stitching.
* **`ENGINES/intent_engine.py`**: Features a Few-Shot prompted Llama 3.2 model for tactical decision making.
* **`ENGINES/frame_interpolator.py`**: A DLSS-style engine utilizing Optical Flow to smooth HUD output.
* **`systems/car_systems.py`**: Manages the physics-based telemetry and friction state.
* **`systems/data_feeder.py`**: An Asynchronous I/O Buffer that pre-loads frames into RAM to prevent disk-read bottlenecks.

---

## 💻 Setup & Installation

### **Prerequisites**
* Windows 10/11 (Required for SAPI5 TTS)
* NVIDIA GPU with CUDA support
* [Ollama](https://ollama.ai/) installed

### **Installation**
1. **Clone the Repository:**
   ```bash
   git clone [https://github.com/YOUR_USERNAME/Gated-Vision-CoPilot.git](https://github.com/YOUR_USERNAME/Gated-Vision-CoPilot.git)
   cd Gated-Vision-CoPilot


Install Dependencies:
pip install -r requirements.txt

Pull the Cognitive Model:
ollama pull llama3.2

Launch the System:
python co_pilot_master.py

⌨️ Controls
[SPACE]: Push-to-Talk Voice Command.

[1, 2, 3]: Switch Weather (Clear, Rain, Snow).

[Q]: Emergency System Shutdown.