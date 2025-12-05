# GPU vs CPU Video Benchmark

A performance comparison tool that benchmarks GPU acceleration versus CPU processing for video histogram equalization tasks. This project demonstrates CUDA-accelerated image processing and provides detailed performance metrics, memory usage tracking, and visual dashboards.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Output and Reports](#output-and-reports)
- [Understanding Histogram Equalization](#understanding-histogram-equalization)
- [Results Interpretation](#results-interpretation)
- [Troubleshooting](#troubleshooting)

---

## Overview

This benchmark suite processes video frames using two different approaches:

1. **GPU Pipeline**: CUDA-accelerated processing using OpenCV's GPU functions
2. **CPU Pipeline**: Traditional CPU-based frame processing

For each pipeline, the tool measures:
- Frame processing time and frames-per-second (FPS)
- Memory usage (VRAM for GPU, RAM for CPU)
- Temperature metrics (when available)
- Visual quality output with before/after comparison

The result is a detailed dashboard showing performance speedup and resource efficiency comparison.

---

## Features

**Dual Processing Pipelines**
- GPU acceleration with CUDA support
- CPU fallback for compatibility
- Automatic error handling and graceful degradation

**Real-time Metrics**
- Frame-by-frame memory tracking
- GPU temperature monitoring
- CPU temperature monitoring
- FPS calculations

**Visual Dashboard**
- Side-by-side before/after histogram equalization
- Memory usage timeline graphs
- FPS comparison bar charts
- GPU speedup visualization
- Temperature timeline

**Detailed Reports**
- Text report with all statistics
- Frame counts and processing times
- Memory peak usage analysis
- Speedup calculations

**Educational Content**
- Histogram equalization theory
- CLAHE (Contrast Limited Adaptive Histogram Equalization) explanation
- Jupyter notebook with visualization examples

---

## Requirements

### Hardware

- NVIDIA GPU with CUDA support (or CPU-only fallback)
- Minimum 4GB RAM
- Storage space for video processing (varies by input size)

### Software

- Python 3.8 or higher
- CUDA 11.0+ (optional, for GPU acceleration)
- cuDNN (optional, for GPU acceleration)

### Python Packages

```
opencv-contrib-python>=4.8.0
numpy>=1.21.0
matplotlib>=3.5.0
seaborn>=0.12.0
psutil>=5.9.0
pynvml>=11.0.0
```

---

## Installation

### 1. Navigate to Project Directory

```bash
cd /home/anjan/gpuenv/gpu_benchmark
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate
# On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install opencv-contrib-python numpy matplotlib seaborn psutil pynvml
```

### 4. Setup CUDA for GPU Acceleration (Optional)

- Download NVIDIA CUDA Toolkit: https://developer.nvidia.com/cuda-downloads
- Download cuDNN: https://developer.nvidia.com/cudnn
- Verify GPU support with `nvidia-smi`

---

## Quick Start

### 1. Prepare Your Video

Place your input video in the project directory and name it `input1.mp4`, or modify the path in `main.py`:

```python
video_path = "input1.mp4"  # Change this to your video path
```

### 2. Run the Benchmark

```bash
python main.py
```

### 3. View Results

The benchmark generates:
- `reports/benchmark_dashboard.png` - Visual comparison dashboard
- `reports/benchmark_report.txt` - Detailed text report
- `output_gpu/gpu_output.mp4` - GPU-processed video
- `output_cpu/cpu_output.mp4` - CPU-processed video

---

## Project Structure

```
gpu_benchmark/
├── main.py                    # Main entry point
├── gpu_process.py             # GPU pipeline implementation
├── cpu_process.py             # CPU pipeline implementation
├── report_generator.py        # Dashboard and report generation
├── histoexplain.py            # Histogram equalization theory examples
├── histo.ipynb                # Jupyter notebook with visualizations
├── input1.mp4                 # Input video (user-provided)
├── output_gpu/                # GPU-processed video output
├── output_cpu/                # CPU-processed video output
├── reports/                   # Generated reports and dashboards
│   ├── benchmark_dashboard.png
│   └── benchmark_report.txt
└── README.md                  # This file
```

---

## How It Works

### GPU Pipeline (gpu_process.py)

1. **Initialization**: Loads video and initializes CUDA stream
2. **Frame Processing Loop**:
   - Convert BGR to Grayscale
   - Upload to GPU memory
   - Apply Gaussian Blur (GPU-accelerated)
   - Apply Histogram Equalization (CUDA)
   - Download result back to CPU
   - Track memory and temperature
   - Write to output video

**Key optimizations**:
- CUDA streams for asynchronous processing
- GPU memory reuse across frames
- Batch processing where possible

### CPU Pipeline (cpu_process.py)

1. **Initialization**: Loads video and opens writer
2. **Frame Processing Loop**:
   - Convert BGR to Grayscale
   - Apply Gaussian Blur (CPU)
   - Apply Histogram Equalization (CPU)
   - Track memory usage
   - Write to output video

**Characteristics**:
- Pure CPU computation
- Standard OpenCV functions
- Memory and temperature tracking

### Report Generation (report_generator.py)

- Extracts sample frames from both input and GPU output videos
- Creates comparison visualizations
- Generates multi-panel dashboard with 6 metrics:
  1. GPU compute time
  2. FPS comparison (GPU vs CPU)
  3. Memory timeline
  4. Speedup factor
  5. Temperature timeline
  6. Before/After visual comparison
- Produces formatted text report with all statistics

---

## Output and Reports

### Dashboard Components

**Panel 1: GPU Compute Time**
Raw GPU compute time in seconds

**Panel 2: FPS Comparison**
Side-by-side GPU vs CPU frame rates

**Panel 3: Memory Timeline**
Real-time VRAM and RAM usage across all frames, identifying memory peaks

**Panel 4: GPU Speedup**
Overall speedup factor (e.g., 5.2x faster)

**Panel 5: Temperature Timeline**
GPU and CPU temperature progression during processing

**Panel 6: Before/After**
Visual comparison of histogram equalization effect

### Text Report Example

```
=== VIDEO BENCHMARK REPORT ===

GPU:
  Frame Count:        1000 frames
  Compute Time:       5.234 seconds
  FPS:                191.07 frames/sec
  Peak VRAM Usage:    2048 MB
  Output Video:       output_gpu/gpu_output.mp4

CPU:
  Frame Count:        1000 frames
  Compute Time:       26.891 seconds
  FPS:                37.19 frames/sec
  Peak RAM Usage:     512 MB
  Output Video:       output_cpu/cpu_output.mp4

Memory Stats:
  CPU Peak RAM:       512 MB
  GPU Peak VRAM:      2048 MB

Speedup:
  GPU is 5.14x faster than CPU
```

---

## Understanding Histogram Equalization

### What is Histogram Equalization?

Histogram equalization is an image processing technique that improves contrast by redistributing pixel intensities across the full range (0-255).

**Problem it solves**:
- Low-contrast images have histograms concentrated in a small region
- Results in dark, washed-out appearance
- Reduces visible detail

**How it works**:
1. Calculate histogram of image
2. Create cumulative distribution function (CDF)
3. Map old intensity values to new stretched values
4. Apply transformation to image

**Example**:
- Before: Most pixels in range 50-100 (dark, low contrast)
- After: Pixels spread across 0-255 (enhanced contrast)

### CLAHE (Contrast Limited Adaptive Histogram Equalization)

Regular histogram equalization can create artifacts. CLAHE addresses this:

**Advantages**:
- Divides image into small tiles (typically 8x8)
- Applies histogram equalization locally per tile
- Limits contrast to prevent noise amplification
- Uses bilinear interpolation between tiles

**Use cases**:
- Medical imaging
- Satellite imagery
- Low-light photography
- Foggy or hazy images

See `histoexplain.py` and `histo.ipynb` for detailed examples.

---

## Results Interpretation

### What to Expect

**Typical GPU Advantage**:
- Speedup: 3-15x faster than CPU (varies by GPU model)
- Memory: GPU uses more VRAM but processes faster
- Throughput: GPU excels at parallel processing

**When GPU Wins**:
- Large videos (many frames)
- High resolution (4K, 8K)
- Repeated processing on same GPU
- Parallel algorithms

**When CPU is Competitive**:
- Very small videos (< 100 frames)
- GPU memory transfer overhead dominates
- One-time processing on low-end GPUs

### Memory Analysis

**GPU Memory Pattern**:
- Initial spike when allocating GPU buffers
- Relatively stable during processing
- Depends on frame resolution: 1080p ≈ 6 MB/frame

**CPU Memory Pattern**:
- Gradual increase as buffers accumulate
- Spikes during Gaussian blur operations
- Lower overall due to streaming model

### Temperature Insights

**Normal Operating Ranges**:
- CPU: 40-80°C (under load)
- GPU: 50-85°C (under load)

**Thermal Management**:
- GPU throttles if exceeding 85°C
- Monitor for sustained high temperatures (indicates cooling issues)

---

## Troubleshooting

### CUDA init failed Error

**Cause**: GPU not detected or drivers not installed

**Solution**:
1. Check GPU: `nvidia-smi`
2. Install NVIDIA drivers: https://www.nvidia.com/Download/driverDetails.aspx
3. Install CUDA: https://developer.nvidia.com/cuda-downloads
4. Reinstall opencv-contrib-python with GPU support

### Cannot open input video Error

**Cause**: Video file not found or codec not supported

**Solution**:
1. Ensure `input1.mp4` exists in project directory
2. Try different format (mp4, avi, mov)
3. Install FFmpeg: `sudo apt-get install ffmpeg` (Linux)

### Low FPS Numbers

**Cause**: Insufficient GPU memory or slow storage

**Solution**:
1. Reduce video resolution
2. Use faster storage (SSD vs HDD)
3. Close other GPU applications
4. Upgrade GPU memory

### Temperature Tracking Shows None/0

**Cause**: GPU drivers don't expose temperature, or NVML permission issues

**Solution**:
1. Run with elevated permissions
2. Check NVIDIA driver support: `nvidia-smi -q`
3. Ignore if not critical for benchmarking

---

## Example Workflow

```bash
# Setup environment
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Prepare test video
# (Place input1.mp4 in directory)

# Run benchmark
python main.py

# View dashboard
open reports/benchmark_dashboard.png

# Check detailed metrics
cat reports/benchmark_report.txt

# Examine output videos
vlc output_gpu/gpu_output.mp4
vlc output_cpu/cpu_output.mp4
```

---

## Educational Use

This project is useful for:
- Learning GPU acceleration concepts
- Understanding benchmark methodology and best practices
- OpenCV CUDA programming
- Performance analysis and visualization
- Comparing resource efficiency between GPU and CPU

---

## Performance Tips

1. Use high-resolution videos (1080p+) to see GPU advantage
2. Process multiple times on same GPU to amortize memory transfer
3. Monitor system resources with `nvidia-smi` or `htop` during run
4. Verify output quality - both should produce identical histogram equalization
5. Run multiple times and average results for consistency

---

## License

MIT License - Feel free to use and modify.

---

## Support

For issues or questions:
1. Check the Troubleshooting section
2. Review error messages carefully
3. Check NVIDIA and OpenCV documentation
4. Verify hardware compatibility
# Histogram-equalization
