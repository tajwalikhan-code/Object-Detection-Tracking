# ================================================================
#  CodeAlpha Internship — Task 4: Object Detection & Tracking
#  Platform  : Google Colab  (GPU recommended!)
#  Model     : YOLOv8 (Ultralytics) — state-of-the-art detector
#  Tracking  : ByteTrack (built into YOLOv8)
#  UI        : Gradio — Image mode + Video mode + Live Stats
# ================================================================
#
#  BEFORE RUNNING — Enable GPU in Colab:
#  Runtime → Change Runtime Type → Hardware Accelerator → T4 GPU → Save
#
# ================================================================


# ────────────────────────────────────────────────────────────────
# CELL 1 — Install Libraries
# Run this first. Takes 2–3 minutes on first run.
# ────────────────────────────────────────────────────────────────
# !pip install -q ultralytics gradio opencv-python-headless


# ────────────────────────────────────────────────────────────────
# CELL 2 — Imports
# ────────────────────────────────────────────────────────────────
import cv2                          # OpenCV — reads/writes images & video
import gradio as gr                 # Web UI
import numpy as np                  # Math & array operations
import time                         # For timing FPS calculation
import warnings
import tempfile                     # For saving output video temporarily
import os
from pathlib import Path

warnings.filterwarnings("ignore")

# Ultralytics provides YOLOv8 — the detection + tracking engine
from ultralytics import YOLO

print("✅ All libraries imported!")


# ────────────────────────────────────────────────────────────────
# CELL 3 — Load YOLOv8 Model
#
# YOLOv8 comes in 5 sizes. We use 'nano' — fastest & lightest.
# The .pt file downloads automatically (~6MB) on first run.
#
# Model sizes (speed vs accuracy tradeoff):
#   yolov8n.pt  → Nano   — fastest,  least accurate  ✅ We use this
#   yolov8s.pt  → Small  — fast,     decent accuracy
#   yolov8m.pt  → Medium — balanced
#   yolov8l.pt  → Large  — slow,     high accuracy
#   yolov8x.pt  → XLarge — slowest,  most accurate
# ────────────────────────────────────────────────────────────────

print("📥 Loading YOLOv8 model... (downloads ~6MB on first run)")
model = YOLO('yolov8n.pt')
print(f"✅ Model loaded! Can detect {len(model.names)} object classes")
print(f"   First 10 classes: {list(model.names.values())[:10]}")


# ────────────────────────────────────────────────────────────────
# CELL 4 — Class Names & Color System
#
# YOLOv8 can detect 80 COCO classes.
# We give each class a unique, consistent color for its bounding box.
# ────────────────────────────────────────────────────────────────

# All 80 COCO class names YOLOv8 can detect
COCO_CLASSES = list(model.names.values())

# Common classes pre-selected for the UI filter
COMMON_CLASSES = [
    "person", "car", "truck", "bus", "motorcycle", "bicycle",
    "cat", "dog", "bird", "horse",
    "bottle", "cup", "phone", "laptop", "keyboard", "mouse",
    "chair", "couch", "tv", "book", "clock",
]
COMMON_CLASSES = [c for c in COMMON_CLASSES if c in COCO_CLASSES]

def get_color(class_id):
    """
    Generates a consistent unique color for each class.
    Uses a hash of the class_id so the same class always
    gets the same color across all frames.

    Returns: (B, G, R) tuple — OpenCV uses BGR, not RGB!
    """
    np.random.seed(class_id * 7 + 13)       # deterministic seed per class
    color = tuple(int(c) for c in np.random.randint(80, 230, 3))
    return color                              # (B, G, R)

# Pre-generate all 80 colors
CLASS_COLORS = {i: get_color(i) for i in range(len(COCO_CLASSES))}

print(f"✅ Color system ready for {len(CLASS_COLORS)} classes")


# ────────────────────────────────────────────────────────────────
# CELL 5 — Drawing Helper
#
# This function draws ONE bounding box + label on a frame.
# Called for every detected object in every frame.
# ────────────────────────────────────────────────────────────────

def draw_box(frame, box, class_id, class_name, confidence, track_id=None):
    """
    Draws a bounding box with label on a video frame.

    Args:
        frame      : The OpenCV image/frame (numpy array)
        box        : [x1, y1, x2, y2] — top-left and bottom-right corners
        class_id   : Integer class index (0=person, 1=bicycle, etc.)
        class_name : Human-readable name ("person", "car", etc.)
        confidence : Float 0.0–1.0 — how sure the model is
        track_id   : Integer ID assigned by ByteTrack (or None for images)

    Returns:
        Modified frame with the box drawn on it
    """
    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    color = CLASS_COLORS.get(class_id, (0, 255, 0))   # unique color per class

    # ── Draw the bounding rectangle ──────────────────────────
    thickness = 2
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    # ── Build the label text ──────────────────────────────────
    if track_id is not None:
        # Video mode: show class + ID + confidence
        # e.g. "person #3  87%"
        label = f"{class_name} #{int(track_id)}  {confidence:.0%}"
    else:
        # Image mode: show class + confidence
        # e.g. "car  92%"
        label = f"{class_name}  {confidence:.0%}"

    # ── Draw filled label background ─────────────────────────
    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    font_thick = 1
    (text_w, text_h), baseline = cv2.getTextSize(
        label, font, font_scale, font_thick
    )
    label_y = max(y1 - 6, text_h + 6)   # don't go above frame top
    cv2.rectangle(
        frame,
        (x1, label_y - text_h - baseline - 4),
        (x1 + text_w + 6, label_y + 2),
        color, -1                         # -1 means filled rectangle
    )

    # ── Draw white text on top of colored background ─────────
    cv2.putText(
        frame, label,
        (x1 + 3, label_y - baseline - 1),
        font, font_scale,
        (255, 255, 255),                  # white text
        font_thick, cv2.LINE_AA
    )

    return frame


def draw_stats_overlay(frame, stats_dict, fps=None):
    """
    Draws a semi-transparent stats panel in the top-left corner.
    Shows object counts per class and FPS.
    """
    h, w = frame.shape[:2]
    lines = []

    if fps is not None:
        lines.append(f"FPS: {fps:.1f}")

    lines.append(f"Total: {stats_dict.get('total', 0)} objects")

    for cls_name, count in sorted(stats_dict.items()):
        if cls_name == 'total':
            continue
        lines.append(f"  {cls_name}: {count}")

    # Draw background panel
    panel_h = len(lines) * 22 + 14
    panel_w = 180
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (panel_w, panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    # Draw text lines
    for i, line in enumerate(lines):
        cv2.putText(
            frame, line,
            (14, 28 + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52,
            (220, 220, 220), 1, cv2.LINE_AA
        )

    return frame


# ────────────────────────────────────────────────────────────────
# CELL 6 — Image Detection Function
#
# Takes ONE image → runs YOLO → draws boxes → returns result.
# No tracking here (tracking only makes sense across frames).
# ────────────────────────────────────────────────────────────────

def detect_image(input_image, confidence_threshold, filter_classes):
    """
    Detects objects in a single image.

    Args:
        input_image          : numpy array (H, W, 3) — RGB from Gradio
        confidence_threshold : float 0.1–0.9 — minimum detection confidence
        filter_classes       : list of class names to detect (empty = all)

    Returns:
        tuple: (annotated_image, stats_markdown_text)
    """
    if input_image is None:
        return None, "⚠️ Please upload an image first."

    # Gradio gives RGB, OpenCV uses BGR — convert
    frame = cv2.cvtColor(input_image, cv2.COLOR_RGB2BGR)
    start_time = time.time()

    # ── Run YOLOv8 detection ─────────────────────────────────
    results = model(
        frame,
        conf=confidence_threshold,    # ignore detections below this
        verbose=False                 # suppress per-frame console output
    )

    # ── Process results ──────────────────────────────────────
    result   = results[0]             # one result per image
    boxes    = result.boxes           # bounding box data
    stats    = {'total': 0}

    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            # Extract data from this detection
            xyxy       = box.xyxy[0].cpu().numpy()   # [x1,y1,x2,y2]
            conf       = float(box.conf[0])
            class_id   = int(box.cls[0])
            class_name = model.names[class_id]

            # ── Apply class filter ────────────────────────
            if filter_classes and class_name not in filter_classes:
                continue

            # ── Draw box on frame ─────────────────────────
            draw_box(frame, xyxy, class_id, class_name, conf)

            # ── Update stats ──────────────────────────────
            stats['total'] += 1
            stats[class_name] = stats.get(class_name, 0) + 1

    # Draw stats overlay on the frame
    frame = draw_stats_overlay(frame, stats)

    elapsed = time.time() - start_time

    # Convert back to RGB for Gradio display
    output_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # ── Build stats text ─────────────────────────────────────
    if stats['total'] == 0:
        stats_text = f"### ❌ No objects detected\nTry lowering the confidence threshold."
    else:
        stats_text  = f"### ✅ Detected {stats['total']} object(s) in {elapsed:.2f}s\n\n"
        stats_text += "| Object | Count |\n|--------|-------|\n"
        for cls, cnt in sorted(stats.items()):
            if cls != 'total':
                stats_text += f"| {cls} | {cnt} |\n"

    return output_image, stats_text


# ────────────────────────────────────────────────────────────────
# CELL 7 — Video Detection + Tracking Function (THE MAIN TASK)
#
# Steps:
# 1. Open the uploaded video with OpenCV
# 2. Read frame by frame
# 3. Run YOLOv8 with ByteTrack tracking on each frame
# 4. Draw boxes + tracking IDs on each frame
# 5. Write frames to a new output video file
# 6. Return the output video path for Gradio to display
# ────────────────────────────────────────────────────────────────

def detect_video(input_video_path, confidence_threshold,
                 filter_classes, progress=gr.Progress()):
    """
    Detects and tracks objects in a video file.

    Args:
        input_video_path     : Path to uploaded video file
        confidence_threshold : float — minimum detection confidence
        filter_classes       : list of class names (empty = all)
        progress             : Gradio progress bar

    Returns:
        tuple: (output_video_path, stats_markdown_text)
    """
    if input_video_path is None:
        return None, "⚠️ Please upload a video file first."

    # ── Open the input video ─────────────────────────────────
    cap = cv2.VideoCapture(input_video_path)

    if not cap.isOpened():
        return None, "❌ Could not open video file. Try a different format."

    # Get video properties
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_in       = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"📹 Video: {width}×{height} px | {total_frames} frames | {fps_in:.1f} FPS")

    # ── Set up output video writer ───────────────────────────
    # Save to a temp file Gradio can serve
    output_path  = tempfile.mktemp(suffix='_tracked.mp4')
    fourcc       = cv2.VideoWriter_fourcc(*'mp4v')   # MP4 codec
    out_writer   = cv2.VideoWriter(
        output_path, fourcc, fps_in, (width, height)
    )

    # ── Processing loop — frame by frame ─────────────────────
    frame_count  = 0
    total_stats  = {}                  # cumulative count per class
    unique_ids   = {}                  # {class_name: set of track IDs}
    fps_values   = []                  # to compute average FPS

    progress(0, desc="Starting detection...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break                      # end of video

        frame_count += 1
        t0 = time.time()

        # ── Run YOLOv8 with ByteTrack tracking ───────────────
        # model.track() is the key difference from model()
        # persist=True → keeps track IDs stable across frames
        # tracker="bytetrack.yaml" → uses ByteTrack algorithm
        results = model.track(
            frame,
            conf=confidence_threshold,
            persist=True,              # CRITICAL: maintains track IDs between frames
            tracker="bytetrack.yaml",  # ByteTrack = best accuracy algorithm
            verbose=False
        )

        result = results[0]
        boxes  = result.boxes
        frame_stats = {'total': 0}

        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                xyxy       = box.xyxy[0].cpu().numpy()
                conf       = float(box.conf[0])
                class_id   = int(box.cls[0])
                class_name = model.names[class_id]

                # Get tracking ID (may be None if tracker lost object)
                track_id = None
                if box.id is not None:
                    track_id = int(box.id[0])

                # ── Apply class filter ────────────────────
                if filter_classes and class_name not in filter_classes:
                    continue

                # ── Draw box with tracking ID ─────────────
                draw_box(frame, xyxy, class_id, class_name, conf, track_id)

                # ── Update per-frame stats ─────────────────
                frame_stats['total'] += 1
                frame_stats[class_name] = frame_stats.get(class_name, 0) + 1

                # ── Update cumulative unique ID tracking ──
                if track_id is not None:
                    if class_name not in unique_ids:
                        unique_ids[class_name] = set()
                    unique_ids[class_name].add(track_id)

                # ── Update total seen stats ───────────────
                total_stats[class_name] = total_stats.get(class_name, 0) + 1

        # ── Compute FPS ───────────────────────────────────────
        elapsed  = time.time() - t0
        cur_fps  = 1.0 / elapsed if elapsed > 0 else 0
        fps_values.append(cur_fps)
        avg_fps  = np.mean(fps_values[-30:])    # rolling 30-frame average

        # ── Draw stats overlay ────────────────────────────────
        frame = draw_stats_overlay(frame, frame_stats, fps=avg_fps)

        # ── Draw frame counter ────────────────────────────────
        cv2.putText(
            frame,
            f"Frame {frame_count}/{total_frames}",
            (width - 200, height - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            (200, 200, 200), 1, cv2.LINE_AA
        )

        # ── Write processed frame to output video ─────────────
        out_writer.write(frame)

        # ── Update Gradio progress bar ────────────────────────
        if total_frames > 0:
            progress(frame_count / total_frames,
                     desc=f"Processing frame {frame_count}/{total_frames}...")

    # ── Clean up ──────────────────────────────────────────────
    cap.release()
    out_writer.release()

    avg_fps_final = np.mean(fps_values) if fps_values else 0

    # ── Build stats summary ───────────────────────────────────
    if not total_stats:
        stats_text = "### ❌ No objects detected in video.\nTry lowering confidence or checking your video content."
    else:
        total_unique = sum(len(ids) for ids in unique_ids.values())
        stats_text  = f"### ✅ Video Processing Complete!\n\n"
        stats_text += f"**Frames processed:** {frame_count} | "
        stats_text += f"**Avg FPS:** {avg_fps_final:.1f} | "
        stats_text += f"**Unique objects tracked:** {total_unique}\n\n"
        stats_text += "| Object Class | Total Detections | Unique IDs Tracked |\n"
        stats_text += "|-------------|-----------------|-------------------|\n"
        for cls in sorted(total_stats.keys()):
            det   = total_stats[cls]
            u_ids = len(unique_ids.get(cls, set()))
            stats_text += f"| {cls} | {det} | {u_ids} |\n"
        stats_text += f"\n*Tracking algorithm: ByteTrack | Model: YOLOv8n*"

    print(f"\n✅ Done! {frame_count} frames → {output_path}")
    return output_path, stats_text


# ────────────────────────────────────────────────────────────────
# CELL 8 — Sample Video Downloader
#
# Users may not have a test video ready.
# This downloads a free sample video from the internet.
# ────────────────────────────────────────────────────────────────

def download_sample_video():
    """
    Downloads a short sample video for testing.
    Returns the local file path.
    """
    import urllib.request

    # Free sample video with people & cars (CC0 license)
    url = "https://commondatastorage.googleapis.com/gtv-videos-bucket/sample/ForBiggerBlazes.mp4"
    local_path = "/tmp/sample_video.mp4"

    if not os.path.exists(local_path):
        print("📥 Downloading sample video (~8MB)...")
        try:
            urllib.request.urlretrieve(url, local_path)
            print(f"✅ Sample video saved to {local_path}")
        except Exception as e:
            print(f"❌ Download failed: {e}")
            return None
    else:
        print(f"✅ Sample video already exists at {local_path}")

    return local_path


# ────────────────────────────────────────────────────────────────
# CELL 9 — Build Gradio UI
# ────────────────────────────────────────────────────────────────

def build_app():
    with gr.Blocks(
        title="Object Detection & Tracking — CodeAlpha Task 4",
        theme=gr.themes.Soft(primary_hue="orange", secondary_hue="red")
    ) as demo:

        # ── Header ────────────────────────────────────────────
        gr.Markdown("""
        # 🎯 Object Detection & Tracking
        **CodeAlpha AI Internship — Task 4** | YOLOv8 · ByteTrack · OpenCV · Gradio

        > Detect and track 80+ types of objects in images and videos using
        > state-of-the-art YOLOv8 with ByteTrack real-time tracking.
        """)

        # ── Shared Controls (apply to both tabs) ─────────────
        with gr.Row():
            with gr.Column(scale=2):
                confidence_slider = gr.Slider(
                    minimum=0.1, maximum=0.9,
                    value=0.4, step=0.05,
                    label="🎚️ Confidence Threshold",
                    info="Lower = detect more (but more false positives). Higher = only very certain detections."
                )
            with gr.Column(scale=3):
                class_filter = gr.CheckboxGroup(
                    choices=COMMON_CLASSES,
                    value=[],
                    label="🏷️ Filter Classes (leave empty = detect ALL 80 classes)",
                )

        gr.Markdown("---")

        # ── TABS ─────────────────────────────────────────────
        with gr.Tabs():

            # ════ TAB 1: IMAGE DETECTION ══════════════════════
            with gr.TabItem("🖼️ Image Detection"):
                gr.Markdown("### Upload any image — YOLO will detect all objects instantly.")
                with gr.Row():
                    with gr.Column():
                        img_input = gr.Image(
                            label="📤 Upload Image",
                            type="numpy",
                        )
                        detect_img_btn = gr.Button(
                            "🔍 Detect Objects", variant="primary", size="lg"
                        )
                    with gr.Column():
                        img_output = gr.Image(
                            label="📥 Detection Result",
                            type="numpy",
                        )
                        img_stats = gr.Markdown("Upload an image and click Detect Objects.")

                # Example images
                gr.Markdown("### 💡 Try These Examples")
                gr.Examples(
                    examples=[
                        ["https://ultralytics.com/images/bus.jpg"],
                        ["https://ultralytics.com/images/zidane.jpg"],
                    ],
                    inputs=img_input,
                    label="Click to load a sample image"
                )

            # ════ TAB 2: VIDEO DETECTION + TRACKING ══════════
            with gr.TabItem("📹 Video Detection & Tracking"):
                gr.Markdown("""
                ### Upload a video — YOLO detects objects and ByteTrack assigns unique IDs.
                > **Tip:** Short videos (5–15 sec) process faster. Longer videos take more time.
                """)
                with gr.Row():
                    with gr.Column():
                        vid_input = gr.Video(
                            label="📤 Upload Video (mp4, avi, mov)",
                        )
                        with gr.Row():
                            detect_vid_btn = gr.Button(
                                "▶️ Detect & Track", variant="primary", size="lg", scale=3
                            )
                            sample_btn = gr.Button(
                                "📥 Load Sample", size="lg", scale=1
                            )
                    with gr.Column():
                        vid_output = gr.Video(
                            label="📥 Tracked Output Video",
                        )
                        vid_stats = gr.Markdown(
                            "Upload a video and click **Detect & Track**."
                        )

            # ════ TAB 3: CLASS REFERENCE ══════════════════════
            with gr.TabItem("📋 80 COCO Classes"):
                gr.Markdown("### All 80 object classes YOLOv8 can detect:")
                # Organize into 5 columns
                cols = 5
                chunk_size = len(COCO_CLASSES) // cols + 1
                with gr.Row():
                    for col_i in range(cols):
                        chunk = COCO_CLASSES[col_i*chunk_size:(col_i+1)*chunk_size]
                        with gr.Column():
                            for i, name in enumerate(chunk):
                                idx = col_i * chunk_size + i
                                color = CLASS_COLORS.get(idx, (128,128,128))
                                # Show class index and name
                                gr.Markdown(f"`{idx:2d}` {name}")

            # ════ TAB 4: HOW IT WORKS ═════════════════════════
            with gr.TabItem("⚙️ How It Works"):
                gr.Markdown("""
                ## 🔬 Object Detection Pipeline

                ### Step 1 — Input Frame
                Each frame from the video (or uploaded image) is a numpy array of shape (H, W, 3).

                ### Step 2 — YOLOv8 Detection
                ```python
                results = model.track(frame, conf=0.4, persist=True,
                                      tracker="bytetrack.yaml")
                ```
                YOLOv8 divides the image into an S×S grid. Each cell predicts:
                - **Bounding box** (x1, y1, x2, y2)
                - **Confidence score** (how sure it is)
                - **Class probabilities** (which of 80 classes)

                ### Step 3 — ByteTrack Tracking
                ByteTrack links the same physical object across frames using motion prediction.
                Every new detection is matched to an existing track (or given a new ID).

                **Result:** Each object gets a unique ID like Person #1, Car #3 that
                stays consistent throughout the video.

                ### Step 4 — Drawing Results
                ```python
                cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                cv2.putText(frame, f"person #3  87%", ...)
                ```

                ### Step 5 — Output
                All processed frames are written to a new MP4 video file.

                ---
                ## 📊 Technologies
                | Component | Tool | Purpose |
                |-----------|------|---------|
                | Detection | YOLOv8 (Ultralytics) | Identify objects in each frame |
                | Tracking | ByteTrack | Assign consistent IDs across frames |
                | Video I/O | OpenCV | Read/write video frames |
                | Interface | Gradio | Web UI |

                ## 🎯 YOLO vs Traditional Methods
                | Method | Speed | Accuracy |
                |--------|-------|----------|
                | Traditional sliding window | Very slow | Low |
                | R-CNN (2014) | Slow | Good |
                | YOLO (2016) | Fast | Good |
                | **YOLOv8 (2023)** | **Very fast** | **Excellent** |
                """)

        # ── WIRE UP EVENTS ────────────────────────────────────

        # Image detection
        detect_img_btn.click(
            fn=detect_image,
            inputs=[img_input, confidence_slider, class_filter],
            outputs=[img_output, img_stats],
        )

        # Image: also trigger when image is uploaded (for convenience)
        img_input.change(
            fn=detect_image,
            inputs=[img_input, confidence_slider, class_filter],
            outputs=[img_output, img_stats],
        )

        # Video detection + tracking
        detect_vid_btn.click(
            fn=detect_video,
            inputs=[vid_input, confidence_slider, class_filter],
            outputs=[vid_output, vid_stats],
        )

        # Load sample video button
        def load_sample():
            path = download_sample_video()
            if path:
                return path, "✅ Sample video loaded! Click **Detect & Track** to process it."
            return None, "❌ Could not download sample. Please upload your own video."

        sample_btn.click(
            fn=load_sample,
            outputs=[vid_input, vid_stats],
        )

    return demo


# ────────────────────────────────────────────────────────────────
# CELL 10 — Launch
# ────────────────────────────────────────────────────────────────
print("\n🚀 Launching Object Detection & Tracking app...")
print("   Tabs: Image Detection | Video + Tracking | 80 Classes | How It Works")
print("   ⚠️  Make sure GPU is enabled: Runtime → Change Runtime Type → T4 GPU")
print()

app = build_app()
app.launch(
    share=True,
    debug=False,
    show_error=True,
    quiet=True,
)


# ================================================================
# RUN ORDER IN COLAB:
#
# 1. Runtime → Change Runtime Type → T4 GPU → Save  ← DO THIS FIRST
# 2. Cell 1  → !pip install ultralytics gradio opencv-python-headless
# 3. Cell 2  → imports
# 4. Cell 3  → YOLO('yolov8n.pt') downloads model
# 5. Cell 4  → color system
# 6. Cell 5  → draw_box() helper
# 7. Cell 6  → detect_image()
# 8. Cell 7  → detect_video() with ByteTrack
# 9. Cell 8  → sample video downloader
# 10. Cell 9  → Gradio UI
# 11. Cell 10 → launch → get public URL
#
# TESTING:
# Image tab:
#   ✅ Upload any photo → click Detect Objects
#   ✅ Click the sample image examples
#   ✅ Try adjusting confidence slider
#   ✅ Try filtering to only "person" class
#
# Video tab:
#   ✅ Click "Load Sample" → click "Detect & Track"
#   ✅ Upload your own .mp4 video
#   ✅ Watch the progress bar fill up
#   ✅ Download the output video
#   ✅ Check the stats table for unique tracking IDs
#
# TIPS:
# • Keep videos short (5-15 sec) for fast processing
# • Lower confidence (0.25) to detect more objects
# • Filter by "person" + "car" for traffic videos
# • The Detect & Track button shows a progress bar!
# ================================================================
