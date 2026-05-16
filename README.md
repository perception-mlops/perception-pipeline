# Perception Pipeline

Real-time 6DoF object pose estimation system for industrial pick-and-place, running on NVIDIA Jetson AGX Orin with Intel RealSense D435. It combines C++ ROS 2 perception nodes with a full MLOps pipeline via GitHub Actions.

## Overview

RealSense RGB-D → YOLO detection (ONNX) → depth-to-3D projection → ICP pose estimation → RViz visualization, with automated retraining via GitHub Actions CI/CD.

## Quick Start

```bash
docker compose up --build
```
