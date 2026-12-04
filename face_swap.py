#!/usr/bin/env python3
"""
face_swap.py — أداة تبديل الوجوه (صور وفيديو) باستخدام InsightFace.

الاستخدام:
  # صورة:
  ./venv/bin/python face_swap.py --source photo.jpg --target photo2.jpg --output swapped.jpg
  # فيديو (يحافظ على الصوت الأصلي):
  ./venv/bin/python face_swap.py --source photo.jpg --target video.mp4 --output swapped.mp4

النماذج المطلوبة في مجلد models/:
  models/buffalo_l/*.onnx   (كشف الوجوه + البصمة)
  models/inswapper_128.onnx (نموذج التبديل)
"""
import argparse
import os
import subprocess
import sys
import time

import cv2
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")


def build_app(models_dir):
    import insightface
    from insightface.app import FaceAnalysis

    # InsightFace يبحث عن buffalo_l داخل <root>/models/buffalo_l
    # لذلك root = المجلد الأب لمجلد models
    root_dir = os.path.dirname(os.path.abspath(models_dir))
    app = FaceAnalysis(
        name="buffalo_l",
        root=root_dir,
        providers=["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=0, det_size=(640, 640))
    swapper = insightface.model_zoo.get_model(
        os.path.join(models_dir, "inswapper_128.onnx"),
        providers=["CPUExecutionProvider"],
    )
    return app, swapper


def get_source_face(app, source_path):
    img = cv2.imread(source_path)
    if img is None:
        raise SystemExit(f"Cannot read source image: {source_path}")
    faces = app.get(img)
    if not faces:
        raise SystemExit(f"No face found in source image: {source_path}")
    # أكبر وجه في الصورة المصدر
    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return face


def swap_frame(app, swapper, frame, source_face):
    faces = app.get(frame)
    if not faces:
        return frame, 0
    out = frame
    for face in faces:
        out = swapper.get(out, face, source_face, paste_back=True)
    return out, len(faces)


def swap_image(app, swapper, source_face, target_path, output_path):
    img = cv2.imread(target_path)
    if img is None:
        raise SystemExit(f"Cannot read target image: {target_path}")
    out, n = swap_frame(app, swapper, img, source_face)
    cv2.imwrite(output_path, out)
    print(f"[image] faces swapped: {n} -> {output_path}")


def swap_video(app, swapper, source_face, target_path, output_path, models_dir):
    cap = cv2.VideoCapture(target_path)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {target_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[video] {width}x{height} @ {fps:.2f} fps, {total} frames")

    tmp_video = output_path + ".noaudio.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(tmp_video, fourcc, fps, (width, height))
    if not writer.isOpened():
        raise SystemExit("Cannot open video writer")

    t0 = time.time()
    i = 0
    swapped_frames = 0
    no_face_frames = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        out, n = swap_frame(app, swapper, frame, source_face)
        if n == 0:
            no_face_frames += 1
        else:
            swapped_frames += 1
        writer.write(out)
        if i % 50 == 0 or i == total:
            elapsed = time.time() - t0
            print(f"  frame {i}/{total} ({i / total * 100:.0f}%) "
                  f"swapped={swapped_frames} noface={no_face_frames} "
                  f"elapsed={elapsed:.0f}s rate={i / max(elapsed, 1):.2f} fps", flush=True)
    cap.release()
    writer.release()

    # إعادة الصوت الأصلي إلى الفيديو الناتج
    print("[video] muxing original audio back...")
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", tmp_video,
        "-i", target_path,
        "-map", "0:v", "-map", "1:a",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-c:a", "aac", "-b:a", "128k",
        "-shortest",
        output_path,
    ]
    subprocess.run(cmd, check=True)
    os.remove(tmp_video)
    total_time = time.time() - t0
    print(f"[video] done in {total_time:.0f}s -> {output_path}")
    print(f"[video] frames: {i} total, {swapped_frames} with swap, {no_face_frames} no face")


def main():
    p = argparse.ArgumentParser(description="Face swap (photo & video) with InsightFace")
    p.add_argument("--source", required=True, help="Source face photo")
    p.add_argument("--target", required=True, help="Target image or video")
    p.add_argument("--output", required=True, help="Output path")
    p.add_argument("--models", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"),
                   help="Models directory (contains buffalo_l/ and inswapper_128.onnx)")
    args = p.parse_args()

    app, swapper = build_app(args.models)
    source_face = get_source_face(app, args.source)
    print(f"[source] face found, embedding dim={len(source_face.normed_embedding)}")

    ext = os.path.splitext(args.target)[1].lower()
    if ext in (".mp4", ".mov", ".avi", ".mkv", ".webm"):
        swap_video(app, swapper, source_face, args.target, args.output, args.models)
    else:
        swap_image(app, swapper, source_face, args.target, args.output)


if __name__ == "__main__":
    main()
