"""Minimal single-image pothole detection app for model224 with fixed best.pt."""

from __future__ import annotations

import importlib
import socket
import sys
from pathlib import Path

import gradio as gr


_THIS_FILE = Path(__file__).resolve()
_SOURCE_ROOT = _THIS_FILE.parent.parent
_YOLOV12_ROOT = _SOURCE_ROOT / "yolov12"

if _YOLOV12_ROOT.exists():
    _yolo_root_str = str(_YOLOV12_ROOT)
    if _yolo_root_str not in sys.path:
        sys.path.insert(0, _yolo_root_str)

YOLO = importlib.import_module("ultralytics").YOLO
MODEL_PATH = _THIS_FILE.parent / "runs" / "detect" / "runs" / "pothole" / "yolov12_original4" / "weights" / "best.pt"


def run_inference(image):
    if image is None:
        return None

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = YOLO(str(MODEL_PATH))
    results = model.predict(source=image, imgsz=640, conf=0.25, iou=0.6, verbose=False)
    return results[0].plot()[:, :, ::-1]  # BGR -> RGB


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Pothole Detection App - model224") as app:
        gr.Markdown("# Pothole Detection - model224")
        gr.Markdown(f"Model: {MODEL_PATH}")

        with gr.Row():
            with gr.Column(scale=1):
                image_in = gr.Image(type="numpy", label="Input Image")
                run_btn = gr.Button("Detect Pothole", variant="primary")

            with gr.Column(scale=1):
                image_out = gr.Image(type="numpy", label="Annotated Image")

        run_btn.click(fn=run_inference, inputs=[image_in], outputs=[image_out])

    return app


def find_free_port(start_port: int = 7860, end_port: int = 7890) -> int:
    for port in range(start_port, end_port + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise OSError(f"Cannot find empty port in range: {start_port}-{end_port}")


if __name__ == "__main__":
    selected_port = find_free_port(7860, 7890)
    print(f"Starting app at http://127.0.0.1:{selected_port}/")
    build_app().launch(server_name="127.0.0.1", server_port=selected_port, inbrowser=True)
