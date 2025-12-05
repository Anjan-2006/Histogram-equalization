import cv2
import time
import psutil
import os

def run_cpu_pipeline(video_path, memory_timeline):
    os.makedirs("output_cpu", exist_ok=True)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Cannot open input video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(
        "output_cpu/cpu_output.mp4",
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
        False
    )

    frame_count = 0
    cpu_start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        den  = cv2.GaussianBlur(gray, (5,5), 0)
        eq   = cv2.equalizeHist(den)

        out.write(eq)
        frame_count += 1

        # CPU MEMORY TRACKING (per-frame)
        cpu_mem = psutil.Process().memory_info().rss // (1024*1024)
        memory_timeline["cpu"].append(cpu_mem)

        # CPU TEMP TRACKING
        temps = psutil.sensors_temperatures()
        if "coretemp" in temps:
            memory_timeline["temp_cpu"].append(
                sum([t.current for t in temps["coretemp"]]) / len(temps["coretemp"])
            )
        else:
            memory_timeline["temp_cpu"].append(None)

    cpu_end = time.time()
    cap.release()
    out.release()

    cpu_peak = max(memory_timeline["cpu"])

    return {
        "count": frame_count,
        "cpu_time": cpu_end - cpu_start,
        "cpu_fps": frame_count / (cpu_end - cpu_start),
        "cpu_mem": cpu_peak,
        "output": "output_cpu/cpu_output.mp4"
    }









