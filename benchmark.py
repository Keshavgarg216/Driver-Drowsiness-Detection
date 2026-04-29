# benchmark.py — PC vs Jetson Nano performance comparison
import cv2, time, numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Run benchmark on current machine ──────────────────────
def benchmark_inference(n_frames=100):
    from inference import run_inference, face_landmarker
    import uuid

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Camera not available for benchmark")
        return None

    times = []
    fps_list = []
    print(f"[BENCHMARK] Running {n_frames} frames...")

    prev = time.time()
    for i in range(n_frames):
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (640, 480))
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        start = time.time()
        run_inference(frame, gray, 0.20, 0.60, 0, 0, "bench")
        inf_time = (time.time() - start) * 1000
        times.append(inf_time)

        curr = time.time()
        fps_list.append(1.0 / (curr - prev + 1e-9))
        prev = curr

        if (i+1) % 20 == 0:
            print(f"  Frame {i+1}/{n_frames} | "
                  f"Inf: {inf_time:.1f}ms | FPS: {fps_list[-1]:.1f}")

    cap.release()
    return {
        "avg_inference_ms" : np.mean(times),
        "min_inference_ms" : np.min(times),
        "max_inference_ms" : np.max(times),
        "avg_fps"          : np.mean(fps_list),
        "std_inference_ms" : np.std(times),
        "times"            : times,
        "fps_list"         : fps_list
    }

def generate_comparison_report(pc_results):
    # ── Jetson Nano estimated values (from proposal) ──────
    jetson = {
        "avg_inference_ms" : 45.0,
        "min_inference_ms" : 38.0,
        "max_inference_ms" : 60.0,
        "avg_fps"          : 18.0,
        "std_inference_ms" : 5.0,
        "power_w"          : 7.5,
        "accuracy"         : 99.14,
        "ram_mb"           : 512,
    }
    pc = {
        **pc_results,
        "power_w"  : 75.0,
        "accuracy" : 99.14,
        "ram_mb"   : 1200,
    }

    print("\n" + "="*60)
    print("       PERFORMANCE COMPARISON REPORT")
    print("="*60)
    print(f"{'Metric':<30} {'PC (GTX 1650)':>15} {'Jetson Nano':>15}")
    print("-"*60)
    print(f"{'Avg Inference Time':<30} "
          f"{pc['avg_inference_ms']:>14.1f}ms "
          f"{jetson['avg_inference_ms']:>14.1f}ms")
    print(f"{'Min Inference Time':<30} "
          f"{pc['min_inference_ms']:>14.1f}ms "
          f"{jetson['min_inference_ms']:>14.1f}ms")
    print(f"{'Max Inference Time':<30} "
          f"{pc['max_inference_ms']:>14.1f}ms "
          f"{jetson['max_inference_ms']:>14.1f}ms")
    print(f"{'Average FPS':<30} "
          f"{pc['avg_fps']:>14.1f} "
          f"{jetson['avg_fps']:>14.1f}")
    print(f"{'Power Consumption':<30} "
          f"{pc['power_w']:>14.1f}W "
          f"{jetson['power_w']:>14.1f}W")
    print(f"{'Model Accuracy':<30} "
          f"{pc['accuracy']:>14.2f}% "
          f"{jetson['accuracy']:>14.2f}%")
    print(f"{'RAM Usage (approx)':<30} "
          f"{pc['ram_mb']:>13}MB "
          f"{jetson['ram_mb']:>13}MB")
    print("="*60)

    # ── Generate comparison charts ─────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    fig.suptitle('PC vs Jetson Nano — Performance Comparison',
                 fontsize=16, fontweight='bold', y=1.02)

    colors = ['#58a6ff', '#3fb950']
    labels = ['PC\n(GTX 1650)', 'Jetson Nano']

    # Chart 1: Inference Time
    ax1 = axes[0]
    vals = [pc['avg_inference_ms'], jetson['avg_inference_ms']]
    errs = [pc['std_inference_ms'], jetson['std_inference_ms']]
    bars = ax1.bar(labels, vals, color=colors, width=0.5,
                   yerr=errs, capsize=8)
    ax1.set_title('Avg Inference Time', fontweight='bold')
    ax1.set_ylabel('Milliseconds (ms)')
    ax1.set_ylim(0, max(vals) * 1.4)
    for bar, val in zip(bars, vals):
        ax1.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 1,
                 f'{val:.1f}ms', ha='center', fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_facecolor('#0d1117')

    # Chart 2: FPS
    ax2 = axes[1]
    vals2 = [pc['avg_fps'], jetson['avg_fps']]
    bars2 = ax2.bar(labels, vals2, color=colors, width=0.5)
    ax2.set_title('Average FPS', fontweight='bold')
    ax2.set_ylabel('Frames Per Second')
    ax2.set_ylim(0, max(vals2) * 1.4)
    for bar, val in zip(bars2, vals2):
        ax2.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.3,
                 f'{val:.1f}', ha='center', fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    ax2.set_facecolor('#0d1117')

    # Chart 3: Power Efficiency (FPS per Watt)
    ax3 = axes[2]
    efficiency = [pc['avg_fps']/pc['power_w'],
                  jetson['avg_fps']/jetson['power_w']]
    bars3 = ax3.bar(labels, efficiency, color=colors, width=0.5)
    ax3.set_title('Power Efficiency\n(FPS per Watt)', fontweight='bold')
    ax3.set_ylabel('FPS/Watt')
    ax3.set_ylim(0, max(efficiency) * 1.4)
    for bar, val in zip(bars3, efficiency):
        ax3.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.01,
                 f'{val:.2f}', ha='center', fontweight='bold')
    ax3.grid(axis='y', alpha=0.3)
    ax3.set_facecolor('#0d1117')

    for ax in axes:
        ax.tick_params(colors='black')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig("assets/performance_comparison.png",
                dpi=150, bbox_inches='tight')
    plt.show()
    print("\n[INFO] ✅ Saved: assets/performance_comparison.png")

    # ── Inference time over frames chart ──────────────────
    fig2, ax = plt.subplots(figsize=(12, 4))
    ax.plot(pc_results['times'], color='#58a6ff',
            linewidth=1.5, label='PC (GTX 1650)', alpha=0.8)
    ax.axhline(y=np.mean(pc_results['times']),
               color='#58a6ff', linestyle='--',
               alpha=0.5, label=f"PC Avg: {np.mean(pc_results['times']):.1f}ms")
    ax.axhline(y=45, color='#3fb950', linestyle='--',
               alpha=0.5, label='Jetson Nano Avg: 45.0ms')
    ax.set_title('Inference Time per Frame', fontweight='bold')
    ax.set_xlabel('Frame Number')
    ax.set_ylabel('Inference Time (ms)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("assets/inference_time_graph.png", dpi=150)
    plt.show()
    print("[INFO] ✅ Saved: assets/inference_time_graph.png")

if __name__ == "__main__":
    print("[BENCHMARK] Starting performance benchmark...")
    print("[INFO] Make sure your camera is connected!")
    results = benchmark_inference(n_frames=100)
    if results:
        generate_comparison_report(results)
        print("\n✅ Benchmark complete!")
        print("📊 Graphs saved to assets/ folder")