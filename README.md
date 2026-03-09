# CTE_model: Game-Theoretic CAV Intervention in Macroscopic Traffic Flow

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Status: Active Research](https://img.shields.io/badge/Status-Active_Research-success.svg)]()

## 📌 Overview
This repository contains a Python-based simulation framework developed to explore **Mixed-Autonomy Traffic Flow Optimization**. It integrates macroscopic traffic flow modeling—specifically the Cell Transmission Model (CTM)—with dynamic game theory. 

The primary research objective is to design algorithmic frameworks that describe how Connected and Autonomous Vehicles (CAVs) can strategically intervene in Connected Manual Vehicle (CMV) swarms to mitigate traffic shockwaves, ensure safety boundaries, and optimize global network throughput.

## 🔬 Core Methodology

### 1. Macroscopic Traffic Dynamics (CTM)
The physical environment is simulated using a discretized Cell Transmission Model based on the Lighthill-Whitham-Richards (LWR) kinematic wave theory. The state update for each cell $i$ at time step $t$ is governed by mass conservation:
$$n_i(t+1) = n_i(t) + y_i(t) - y_{i+1}(t)$$

Where the flow $y_i(t)$ between cells is determined by the sending capacity of the upstream cell and the receiving capacity of the downstream cell:
$$y_i(t) = \min\left\{n_{i-1}(t), Q_i, \frac{w}{v}(N_i - n_i(t))\right\}$$

### 2. Game-Theoretic Intervention
Unlike traditional centralized control, this model treats CAVs and CMVs as interactive agents. We formulate the interactions as a dynamic game where CAVs adjust their flow dynamics to internalize the negative externalities (e.g., congestion) caused by self-interested CMV routing and driving behaviors.



## 🚀 Features
* **CTM Environment Builder:** Easily configure road networks, cell lengths, free-flow speeds, and bottleneck capacities.
* **Mixed-Autonomy Flow Simulation:** Model distinct fundamental diagrams for CAVs and CMVs.
* **Equilibrium Solver:** Evaluate Nash equilibria under varying CAV penetration rates.
* **Visualization Module:** Generate time-space diagrams for density evolution and shockwave trajectories.

