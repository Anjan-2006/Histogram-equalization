from gpu_process import run_gpu_pipeline
from cpu_process import run_cpu_pipeline
from report_generator import generate_dashboard, extract_sample_frames

video_path = "input1.mp4"

print("\n⚡ Running GPU vs CPU VIDEO benchmark...\n")
# PREP MEMORY + TEMP ARRAYS
memory_timeline = {
    "gpu": [],
    "cpu": [],
    "gpu_peak": 0,
    "cpu_peak": 0,
    "temp_cpu": [],
    "temp_gpu": []
}

# RUN PIPELINES (now send memory_timeline)
gpu_stats = run_gpu_pipeline(video_path, memory_timeline)
cpu_stats = run_cpu_pipeline(video_path, memory_timeline)

# ASSIGN PEAKS
memory_timeline["gpu_peak"] = gpu_stats["gpu_mem"]
memory_timeline["cpu_peak"] = cpu_stats["cpu_mem"]

# BEFORE/AFTER FRAMES
before_after_samples = extract_sample_frames(
    video_path,            # ORIGINAL INPUT VIDEO
    gpu_stats["output"],   # GPU OUTPUT VIDEO
    num_samples=1
)
# GENERATE REPORT
dashboard_path, txt_path = generate_dashboard(
    gpu_stats,
    cpu_stats,
    memory_timeline,
    before_after_samples
)

print("\n📊 Dashboard saved at:", dashboard_path)
print("📄 Text report saved at:", txt_path)
print("\n🔥 Check the reports/ folder!\n")
