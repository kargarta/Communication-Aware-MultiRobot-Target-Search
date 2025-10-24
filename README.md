# Communication-Aware Multi-Robot Target Search and Exploration

This repository implements a **communication-aware multi-robot target search algorithm** that integrates **shared mapping**, **adaptive communication strategies**, and **local MPC-based motion control**.  
Each robot autonomously decides between **search** and **prediction** modes based on real-time communication quality, enabling efficient and resilient exploration in complex environments with limited communication.

---

## 🚀 Key Features

- **Adaptive Communication Layer:**
  - Robots switch between *search* (cooperative) and *prediction* (independent) modes based on communication strength.
  - A dynamic communication map models “danger zones” for connectivity loss.

- **Shared Mapping Framework:**
  - Maintains global occupancy, target, obstacle, and communication maps.
  - Merges local exploration maps from well-connected robots.

- **Target Assignment and Prioritization:**
  - Each robot dynamically selects or reassigns targets based on map data and proximity.
  - Gaussian-based target likelihood map enhances prioritization.

- **Local MPC-based Controller:**
  - Multi-horizon shooting-based MPC for local planning.
  - Balances coverage, tracking, heading alignment, and collision avoidance.
  - Obstacle-aware and collision-safe via geometric constraints.

- **Residual Motion Prediction (optional):**
  - Uses a recurrent neural model (`MoDeRNN`) to predict dynamics residuals for improved short-term forecasting.

- **Robotarium-Compatible Simulation:**
  - Fully integrated with the [Robotarium](https://www.robotarium.gatech.edu/) API for hardware-in-the-loop testing and visualization.

---

## 🧩 System Overview

The framework includes the following layers:

| Layer | Description |
|-------|-------------|
| **Communication Layer** | Determines if robots operate cooperatively or independently. |
| **Shared Map** | Maintains global obstacle, target, and communication probability grids. |
| **Task Allocation** | Assigns targets based on distance and local target likelihood. |
| **Local Control (MPC)** | Optimizes trajectories with coverage, target, and safety objectives. |
| **Residual Model (Optional)** | Predicts small deviations in motion dynamics for refinement. |

---

## ⚙️ Dependencies

Make sure Python ≥ 3.8 is installed and then run:

```bash
pip install numpy torch matplotlib robotarium
