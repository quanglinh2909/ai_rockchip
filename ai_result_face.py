#!/usr/bin/env python3
import argparse
import importlib.util
import pickle
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

import cv2
import numpy as np

from ai_result_viewer import (
    AI_DET_EMBEDDING_DIM,
    AI_DET_MAX,
    AI_DET_POSE_KEYPOINTS,
    clamp_box,
    draw_label,
    frame_from_packet,
    map_orig_to_infer,
    open_packet_mmap,
    packet_from_mmap,
    packet_valid,
)


RUNNING = True
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_IMAGES_DIR = "/home/orangepi/Documents/test/images"
DEFAULT_FACE_MODEL_PATH = "/home/orangepi/Documents/test/weights/adaface_ir101_fp16.rknn"
DEFAULT_DETECTOR_MODEL_PATH = "/home/orangepi/face_inspireface/weight/yolov8n-face_rknn_model_640"
DEFAULT_ALIGN_FACE_PATH = "/home/orangepi/Documents/AdaFace/align_face.py"


@dataclass
class FaceEntry:
    name: str
    embedding: np.ndarray
    source: str


def on_signal(signum, frame):
    del signum, frame
    global RUNNING
    RUNNING = False


def parse_args():
    parser = argparse.ArgumentParser(
        description="Read AiDetPacket shared memory and match face embeddings against face_database_rknn.pkl."
    )
    parser.add_argument("--job-id", help="AI job id, maps to /ai_det_<job_id>")
    parser.add_argument(
        "--db-path",
        default="face_database_rknn.pkl",
        help="Path to face embedding database pickle",
    )
    parser.add_argument(
        "--images-dir",
        default=DEFAULT_IMAGES_DIR,
        help="Folder containing reference face images",
    )
    parser.add_argument(
        "--face-model-path",
        default=DEFAULT_FACE_MODEL_PATH,
        help="RKNN face embedding model path",
    )
    parser.add_argument(
        "--detector-model-path",
        default=DEFAULT_DETECTOR_MODEL_PATH,
        help="YOLO face pose model path used to extract landmarks",
    )
    parser.add_argument(
        "--align-face-path",
        default=DEFAULT_ALIGN_FACE_PATH,
        help="Path to AdaFace align_face.py",
    )
    parser.add_argument("--rebuild-db", action="store_true", help="Rebuild face database from images before matching")
    parser.add_argument("--prepare-db-only", action="store_true", help="Only build face_database_rknn.pkl and exit")
    parser.add_argument(
        "--match-threshold",
        type=float,
        default=0.2,
        help="Minimum cosine similarity to accept a match",
    )
    parser.add_argument("--fps-limit", type=float, default=20.0, help="Polling rate limit")
    parser.add_argument("--print-all", action="store_true", help="Print every frame instead of only changes")
    parser.add_argument("--show-window", action="store_true", help="Show realtime window")
    parser.add_argument("--window-name", default=None, help="Override display window title")
    parser.add_argument("--top-k", type=int, default=3, help="How many best matches to keep for debug output")
    return parser.parse_args()


def _normalize_embedding(values: Iterable[float]) -> Optional[np.ndarray]:
    arr = np.asarray(list(values), dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return None
    if arr.size > AI_DET_EMBEDDING_DIM:
        arr = arr[:AI_DET_EMBEDDING_DIM]
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return None
    return arr / norm


def _first_non_none(*values):
    for value in values:
        if value is not None:
            return value
    return None


def _coerce_face_entry(item, fallback_name: str) -> Optional[FaceEntry]:
    if isinstance(item, dict):
        name = _first_non_none(item.get("name"), item.get("label"), item.get("id"), fallback_name)
        embedding = _first_non_none(
            item.get("embedding"),
            item.get("emb"),
            item.get("feature"),
            item.get("features"),
            item.get("vector"),
        )
        source = str(_first_non_none(item.get("image_path"), item.get("source"), item.get("path"), ""))
        if embedding is None:
            return None
        normalized = _normalize_embedding(embedding)
        if normalized is None:
            return None
        return FaceEntry(name=str(name), embedding=normalized, source=source)

    if isinstance(item, (list, tuple)):
        if len(item) >= 2:
            name = str(item[0])
            normalized = _normalize_embedding(item[1])
            if normalized is None:
                return None
            source = str(item[2]) if len(item) >= 3 else ""
            return FaceEntry(name=name, embedding=normalized, source=source)
        return None

    return None


def _load_align_face_function(path: str):
    module_path = Path(path)
    if not module_path.exists():
        raise FileNotFoundError(f"align_face.py not found: {module_path}")

    spec = importlib.util.spec_from_file_location("adaface_align_face", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to import align_face module from {module_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "align_face"):
        raise RuntimeError(f"align_face function not found in {module_path}")
    return module.align_face


def _load_rknn_lite(model_path: str):
    from rknnlite.api import RKNNLite

    rknn = RKNNLite()
    ret = rknn.load_rknn(model_path)
    if ret != 0:
        raise RuntimeError(f"Failed to load RKNN model: {model_path} (ret={ret})")
    ret = rknn.init_runtime()
    if ret != 0:
        rknn.release()
        raise RuntimeError(f"Failed to init RKNN runtime for {model_path} (ret={ret})")
    return rknn


def _preprocess_aligned_face_for_rknn(aligned_bgr: np.ndarray) -> np.ndarray:
    bgr = aligned_bgr.astype(np.float32)
    return np.expand_dims(bgr, axis=0)


def _extract_embedding_from_image(image_path: Path,
                                  detector,
                                  align_face_fn,
                                  rknn) -> Optional[np.ndarray]:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        print(f"Skip unreadable image: {image_path}", file=sys.stderr)
        return None

    results = detector.predict(image, conf=0.5, verbose=False)
    best = None
    best_area = -1.0
    for result in results:
        boxes = getattr(result, "boxes", None)
        keypoints = getattr(result, "keypoints", None)
        if boxes is None or keypoints is None:
            continue
        xyxy = boxes.xyxy.cpu().numpy()
        kp_data = keypoints.data.cpu().numpy()
        for box, kp in zip(xyxy, kp_data):
            if len(kp) < 5:
                continue
            area = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
            if area > best_area:
                best_area = area
                best = kp

    if best is None:
        print(f"No face landmarks found in {image_path.name}", file=sys.stderr)
        return None

    aligned_bgr = align_face_fn(image, best)
    if aligned_bgr is None:
        print(f"Failed to align face in {image_path.name}", file=sys.stderr)
        return None

    input_tensor = _preprocess_aligned_face_for_rknn(aligned_bgr)
    outputs = rknn.inference(inputs=[input_tensor], data_format="nhwc")
    if not outputs:
        print(f"RKNN inference failed for {image_path.name}", file=sys.stderr)
        return None

    return _normalize_embedding(np.asarray(outputs[0]).reshape(-1))


def build_face_database(db_path: str,
                        images_dir: str,
                        detector_model_path: str,
                        face_model_path: str,
                        align_face_path: str) -> List[FaceEntry]:
    from ultralytics import YOLO

    images_root = Path(images_dir)
    if not images_root.exists():
        raise FileNotFoundError(f"Images folder not found: {images_root}")

    image_paths = sorted(
        path for path in images_root.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise RuntimeError(f"No face images found in {images_root}")

    align_face_fn = _load_align_face_function(align_face_path)
    detector = YOLO(detector_model_path, task="pose")
    rknn = _load_rknn_lite(face_model_path)
    entries: List[FaceEntry] = []

    try:
        for image_path in image_paths:
            embedding = _extract_embedding_from_image(image_path, detector, align_face_fn, rknn)
            if embedding is None:
                continue
            entries.append(FaceEntry(name=image_path.stem, embedding=embedding, source=str(image_path)))
            print(f"Added face database entry: {image_path.stem}", flush=True)
    finally:
        rknn.release()

    if not entries:
        raise RuntimeError(f"Could not build any face embeddings from {images_root}")

    serializable = {
        "entries": [
            {"name": entry.name, "embedding": entry.embedding.astype(np.float32), "image_path": entry.source}
            for entry in entries
        ]
    }
    with Path(db_path).open("wb") as fp:
        pickle.dump(serializable, fp)
    print(f"Saved {len(entries)} faces to {db_path}", flush=True)
    return entries


def load_face_database(path: str) -> List[FaceEntry]:
    db_path = Path(path)
    if not db_path.exists():
        raise FileNotFoundError(f"Face database not found: {db_path}")

    with db_path.open("rb") as fp:
        obj = pickle.load(fp)

    entries: List[FaceEntry] = []

    if isinstance(obj, dict):
        if "entries" in obj and isinstance(obj["entries"], list):
            for idx, item in enumerate(obj["entries"]):
                entry = _coerce_face_entry(item, f"person_{idx}")
                if entry is not None:
                    entries.append(entry)
        else:
            for key, value in obj.items():
                entry = _coerce_face_entry(value, str(key))
                if entry is not None and not entry.name:
                    entry.name = str(key)
                elif entry is not None and entry.name.startswith("person_"):
                    entry.name = str(key)
                if entry is not None:
                    entries.append(entry)
                else:
                    normalized = _normalize_embedding(value) if isinstance(value, (list, tuple, np.ndarray)) else None
                    if normalized is not None:
                        entries.append(FaceEntry(name=str(key), embedding=normalized, source=""))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            entry = _coerce_face_entry(item, f"person_{idx}")
            if entry is not None:
                entries.append(entry)
    else:
        raise RuntimeError(f"Unsupported pickle root type: {type(obj).__name__}")

    if not entries:
        raise RuntimeError(f"No usable face embeddings found in {db_path}")

    return entries


def match_face(query_embedding: np.ndarray, entries: List[FaceEntry], top_k: int):
    candidates = []
    for entry in entries:
        score = float(np.dot(query_embedding, entry.embedding))
        candidates.append((score, entry))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[: max(1, top_k)]


def det_embedding(det) -> Optional[np.ndarray]:
    dim = int(det.embedding_dim)
    if dim <= 0:
        return None
    dim = min(dim, AI_DET_EMBEDDING_DIM)
    return _normalize_embedding(det.embedding[:dim])


def detection_key(det, index: int) -> int:
    if int(det.tracker_id) > 0:
        return int(det.tracker_id)
    return -(index + 1)


def draw_face_overlay(frame, pkt, det, name: str, score: float, threshold: float):
    ix1, iy1 = map_orig_to_infer(pkt, det.x1, det.y1)
    ix2, iy2 = map_orig_to_infer(pkt, det.x2, det.y2)
    x1, y1, x2, y2 = clamp_box(ix1, iy1, ix2, iy2, frame.shape[1], frame.shape[0])
    matched = score >= threshold
    color = (40, 210, 40) if matched else (0, 180, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    label = f"{name} {score:.3f}" if name else f"unknown {score:.3f}"
    if det.tracker_id > 0:
        label += f" id={int(det.tracker_id)}"
    draw_label(frame, label, x1, max(16, y1), color)

    for kp_idx in range(min(int(det.keypoint_count), AI_DET_POSE_KEYPOINTS)):
        kp = det.keypoints[kp_idx]
        if kp.score <= 0:
            continue
        kfx, kfy = map_orig_to_infer(pkt, kp.x, kp.y)
        kx = int(round(kfx))
        ky = int(round(kfy))
        if 0 <= kx < frame.shape[1] and 0 <= ky < frame.shape[0]:
            cv2.circle(frame, (kx, ky), 2, (255, 80, 80), -1)


def main():
    args = parse_args()
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    try:
        if args.rebuild_db or not Path(args.db_path).exists():
            entries = build_face_database(
                db_path=args.db_path,
                images_dir=args.images_dir,
                detector_model_path=args.detector_model_path,
                face_model_path=args.face_model_path,
                align_face_path=args.align_face_path,
            )
        else:
            entries = load_face_database(args.db_path)
    except Exception as exc:
        print(f"Failed to load face database: {exc}", file=sys.stderr)
        return 1

    if args.prepare_db_only:
        print("Face database is ready.", flush=True)
        return 0

    if not args.job_id:
        print("--job-id is required unless --prepare-db-only is used", file=sys.stderr)
        return 1

    try:
        path, mm = open_packet_mmap(args.job_id)
    except FileNotFoundError:
        print(f"Shared memory for job '{args.job_id}' does not exist yet.", file=sys.stderr)
        return 1
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(f"Opened shared memory: {path}")
    print(f"Loaded {len(entries)} face embeddings from {args.db_path}")
    print(f"Reading face recognition result from AI job: {args.job_id}")

    delay = 1.0 / max(args.fps_limit, 1.0)
    last_write_id = None
    last_lines = {}
    window_name = args.window_name or f"Face Match: {args.job_id}"

    try:
        while RUNNING:
            pkt = packet_from_mmap(mm)
            if not packet_valid(pkt):
                if args.show_window and cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
                time.sleep(0.2)
                continue

            if last_write_id == pkt.write_id:
                if args.show_window and cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
                time.sleep(delay)
                continue

            last_write_id = pkt.write_id
            current_lines = {}
            frame = frame_from_packet(pkt) if args.show_window else None

            for i in range(min(pkt.det_count, AI_DET_MAX)):
                det = pkt.dets[i]
                query = det_embedding(det)
                if query is None:
                    continue

                ranked = match_face(query, entries, args.top_k)
                best_score, best_entry = ranked[0]
                matched_name = best_entry.name if best_score >= args.match_threshold else "unknown"
                key = detection_key(det, i)

                top_debug = ", ".join(f"{entry.name}:{score:.3f}" for score, entry in ranked)
                line = (
                    f"seq={pkt.frame_seq} cam={pkt.cam_id} det={i} track={key} "
                    f"name={matched_name} score={best_score:.6f} "
                    f"primary_cls={det.class_id} primary_score={det.score:.6f} "
                    f"embedding_dim={det.embedding_dim} top=[{top_debug}]"
                )
                current_lines[key] = line

                if args.print_all or last_lines.get(key) != line:
                    print(line, flush=True)

                if frame is not None:
                    draw_face_overlay(frame, pkt, det, matched_name, best_score, args.match_threshold)

            last_lines = current_lines
            if frame is not None:
                footer = (
                    f"cam={pkt.cam_id} seq={pkt.frame_seq} det={pkt.det_count} "
                    f"write={pkt.write_id} db={len(entries)} thr={args.match_threshold:.2f}"
                )
                cv2.putText(
                    frame,
                    footer,
                    (10, frame.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (30, 30, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow(window_name, frame)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break

            time.sleep(delay)
    finally:
        mm.close()
        if args.show_window:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
