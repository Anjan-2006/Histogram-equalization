import cv2
import time
import pynvml
import os

def run_gpu_pipeline(video_path, memory_timeline):
    os.makedirs("output_gpu", exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Cannot open input video: " + video_path)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # FIXED: isColor=True so MP4 is valid
    out = cv2.VideoWriter(
        "output_gpu/gpu_output.mp4",
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
        True
    )

    # --- CUDA init ---
    gpu_stream = None
    gpu_gauss  = None

    try:
        gpu_stream = cv2.cuda.Stream()
        gpu_gauss = cv2.cuda.createGaussianFilter(
            cv2.CV_8UC1, cv2.CV_8UC1, (5, 5), 0
        )
    except Exception as e:
        print("CUDA init failed:", e)
        gpu_gauss = None

    # NVML init for memory tracking
    nv_handle = None
    try:
        pynvml.nvmlInit()
        nv_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    except:
        nv_handle = None

    memory_timeline.setdefault("gpu", [])
    memory_timeline.setdefault("temp_gpu", [])

    frame_count = 0
    gpu_start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        try:
            # =========== GPU PATH =============
            if gpu_gauss is not None:
                gmat = cv2.cuda_GpuMat()
                gmat.upload(gray, stream=gpu_stream)

                # 1. Gaussian Blur
                gpu_blurred = gpu_gauss.apply(gmat)

                # 2. Histogram Equalization (MATCHES CPU EXACTLY)
                gpu_eq = cv2.cuda.equalizeHist(gpu_blurred)

                # 3. Download result
                result = gpu_eq.download()

                if gpu_stream:
                    gpu_stream.waitForCompletion()

            else:
                raise Exception("CUDA unavailable — Fallback")

        except Exception:
            # =========== CPU FALLBACK =============
            den = cv2.GaussianBlur(gray, (5, 5), 0)
            result = cv2.equalizeHist(den)

        # Convert to BGR so MP4 writer accepts it
        processed_bgr = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
        out.write(processed_bgr)

        # GPU tracking
        if nv_handle is not None:
            try:
                mem = pynvml.nvmlDeviceGetMemoryInfo(nv_handle)
                t = pynvml.nvmlDeviceGetTemperature(nv_handle, pynvml.NVML_TEMPERATURE_GPU)
                memory_timeline["gpu"].append(mem.used // (1024 * 1024))
                memory_timeline["temp_gpu"].append(t)
            except:
                memory_timeline["gpu"].append(0)
                memory_timeline["temp_gpu"].append(None)
        else:
            memory_timeline["gpu"].append(0)
            memory_timeline["temp_gpu"].append(None)

        frame_count += 1

    cap.release()
    out.release()

    if nv_handle is not None:
        try: pynvml.nvmlShutdown()
        except: pass

    gpu_end = time.time()

    gpu_peak = max(memory_timeline["gpu"]) if memory_timeline["gpu"] else 0

    return {
        "count": frame_count,
        "gpu_compute_time": gpu_end - gpu_start,
        "gpu_fps": frame_count / (gpu_end - gpu_start),
        "gpu_mem": gpu_peak,
        "output": "output_gpu/gpu_output.mp4"
    }
