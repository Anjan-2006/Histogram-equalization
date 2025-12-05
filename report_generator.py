import os
import cv2
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import psutil
from pynvml import *

sns.set_theme(style="whitegrid", font_scale=1.1)


def extract_sample_frames(original_video_path, gpu_video_path, num_samples=1):
    orig_cap = cv2.VideoCapture(original_video_path)
    gpu_cap  = cv2.VideoCapture(gpu_video_path)

    samples = []

    frame_idx = 0
    while frame_idx < num_samples:
        ret1, orig_frame = orig_cap.read()   # BEFORE (original video)
        ret2, gpu_frame  = gpu_cap.read()    # AFTER (GPU output)

        if not ret1 or not ret2:
            break

        samples.append((orig_frame, gpu_frame))
        frame_idx += 1

    orig_cap.release()
    gpu_cap.release()

    return samples



def generate_dashboard(gpu_stats, cpu_stats, memory_timeline,
                       before_after_samples=None,
                       save_dir="reports"):
    
    os.makedirs(save_dir, exist_ok=True)

    # Colors
    COLOR_GPU = "#00E676"
    COLOR_CPU = "#2979FF"
    COLOR_MEM_GPU = "#D50000"
    COLOR_MEM_CPU = "#AA00FF"
    COLOR_TEMP_GPU = "#FF6D00"
    COLOR_TEMP_CPU = "#311B92"

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("GPU vs CPU Benchmark Dashboard", fontsize=20, y=0.98)


    # GPU TIME PANEL
    ax = axes[0, 0]
    stages = ["Compute"]
    values = [gpu_stats["gpu_compute_time"]]

    sns.barplot(x=values, y=stages, ax=ax, palette=[COLOR_GPU])
    ax.set_title("GPU Compute Time")
    ax.set_xlabel("Seconds")

    
    # FPS PANEL
    ax = axes[0, 1]
    sns.barplot(
        x=["GPU FPS", "CPU FPS"],
        y=[gpu_stats["gpu_fps"], cpu_stats["cpu_fps"]],
        palette=[COLOR_GPU, COLOR_CPU],
        ax=ax
    )
    ax.set_title("FPS Comparison")

    # ==================================================
    # MEMORY TIMELINE
    # ==================================================
    ax = axes[0, 2]
    ax.plot(memory_timeline["gpu"], label="GPU VRAM (MB)", color=COLOR_MEM_GPU, linewidth=2)
    ax.plot(memory_timeline["cpu"], label="CPU RAM (MB)", color=COLOR_MEM_CPU, linewidth=2)
    ax.set_title("Memory Timeline")
    ax.set_xlabel("Frame")
    ax.set_ylabel("MB")
    ax.legend()

    # ==================================================
    # SPEEDUP PANEL
    # ==================================================
    ax = axes[1, 0]
    speedup = gpu_stats["gpu_fps"] / cpu_stats["cpu_fps"]
    ax.bar(["Speedup"], [speedup], color=COLOR_GPU)
    ax.set_title("GPU × Speedup")
    ax.set_ylim(0, speedup * 1.3)

    # ==================================================
    # TEMP PANEL (optional, no change)
    # ==================================================
    ax = axes[1, 1]
    if memory_timeline["temp_cpu"] and memory_timeline["temp_gpu"]:
        ax.plot(memory_timeline["temp_cpu"], label="CPU Temp", color=COLOR_TEMP_CPU)
        ax.plot(memory_timeline["temp_gpu"], label="GPU Temp", color=COLOR_TEMP_GPU)
        ax.set_title("Temperature Timeline")
        ax.set_xlabel("Frame")
        ax.set_ylabel("°C")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "Temperature Not Available",
                ha="center", va="center", fontsize=14)
    # ==================================================
    # BEFORE/AFTER PANEL (BEFORE vs AFTER ONLY)
    # ==================================================
    ax = axes[1, 2]
    ax.set_title("Before / After Histogram Equalization")

    if before_after_samples:
        before, after = before_after_samples[0]

        combined = np.hstack([
            cv2.resize(before, (200, 200)),
            cv2.resize(after, (200, 200))
        ])

        ax.imshow(combined, cmap="gray")
        ax.axis("off")
    else:
        ax.text(
            0.5, 0.5, "No Samples Available",
            ha="center", va="center", fontsize=14
        )


    # ==================================================
    # SAVE DASHBOARD
    # ==================================================
    dashboard_path = f"{save_dir}/benchmark_dashboard.png"
    plt.tight_layout()
    plt.savefig(dashboard_path, dpi=300)
    plt.close()

    ## ==================================================
# SAVE TEXT REPORT (WITH UNITS + CLEAN FORMATTING)
# ==================================================
    txt_path = f"{save_dir}/benchmark_report.txt"

    with open(txt_path, "w") as f:

        f.write("=== VIDEO BENCHMARK REPORT ===\n\n")

        # ---------- GPU ----------
        f.write("GPU:\n")
        f.write(f"  Frame Count:        {gpu_stats['count']} frames\n")
        f.write(f"  Compute Time:       {gpu_stats['gpu_compute_time']:.3f} seconds\n")
        f.write(f"  FPS:                {gpu_stats['gpu_fps']:.2f} frames/sec\n")
        f.write(f"  Peak VRAM Usage:    {gpu_stats['gpu_mem']} MB\n")
        f.write(f"  Output Video:       {gpu_stats['output']}\n\n")

        # ---------- CPU ----------
        f.write("CPU:\n")
        f.write(f"  Frame Count:        {cpu_stats['count']} frames\n")
        f.write(f"  Compute Time:       {cpu_stats['cpu_time']:.3f} seconds\n")
        f.write(f"  FPS:                {cpu_stats['cpu_fps']:.2f} frames/sec\n")
        f.write(f"  Peak RAM Usage:     {cpu_stats['cpu_mem']} MB\n")
        f.write(f"  Output Video:       {cpu_stats['output']}\n\n")

        # ---------- MEMORY ----------
        f.write("Memory Stats:\n")
        f.write(f"  CPU Peak RAM:       {memory_timeline['cpu_peak']} MB\n")
        f.write(f"  GPU Peak VRAM:      {memory_timeline['gpu_peak']} MB\n\n")

        # ---------- SPEEDUP ----------
        f.write("Speedup:\n")
        f.write(f"  GPU is {speedup:.2f}× faster than CPU\n")

    return dashboard_path, txt_path
