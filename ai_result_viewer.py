#!/usr/bin/env python3
import argparse
import ctypes
import mmap
import os
import signal
import sys
import time

import cv2
import numpy as np


AI_DET_SHM_MAGIC = 0x41494454
AI_DET_SHM_VERSION = 7
AI_DET_ID_MAX = 64
AI_DET_MAX = 128
AI_DET_FRAME_WIDTH = 640
AI_DET_FRAME_HEIGHT = 640
AI_DET_FRAME_CH = 3
AI_DET_FRAME_BYTES = AI_DET_FRAME_WIDTH * AI_DET_FRAME_HEIGHT * AI_DET_FRAME_CH
AI_DET_SEG_MASK_BYTES = AI_DET_FRAME_WIDTH * AI_DET_FRAME_HEIGHT
AI_DET_POSE_KEYPOINTS = 17
AI_DET_EMBEDDING_DIM = 512
AI_DET_SECONDARY_MAX = 16


class AiKeypoint(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("score", ctypes.c_float),
    ]


class AiSecondaryDetection(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("x1", ctypes.c_float),
        ("y1", ctypes.c_float),
        ("x2", ctypes.c_float),
        ("y2", ctypes.c_float),
        ("score", ctypes.c_float),
        ("class_id", ctypes.c_int32),
        ("tracker_id", ctypes.c_int32),
    ]


class AiDetection(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("x1", ctypes.c_float),
        ("y1", ctypes.c_float),
        ("x2", ctypes.c_float),
        ("y2", ctypes.c_float),
        ("score", ctypes.c_float),
        ("class_id", ctypes.c_int32),
        ("tracker_id", ctypes.c_int32),
        ("keypoint_count", ctypes.c_int32),
        ("keypoints", AiKeypoint * AI_DET_POSE_KEYPOINTS),
        ("secondary_class_id", ctypes.c_int32),
        ("secondary_score", ctypes.c_float),
        ("secondary_count", ctypes.c_int32),
        ("secondary_task_type", ctypes.c_uint32),
        ("secondary_model_width", ctypes.c_int32),
        ("secondary_model_height", ctypes.c_int32),
        ("secondary_det_count", ctypes.c_int32),
        ("secondary_dets", AiSecondaryDetection * AI_DET_SECONDARY_MAX),
        ("embedding_dim", ctypes.c_int32),
        ("embedding", ctypes.c_float * AI_DET_EMBEDDING_DIM),
    ]


class AiDetPacket(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("cam_id", ctypes.c_uint32),
        ("det_count", ctypes.c_uint32),
        ("frame_seq", ctypes.c_uint64),
        ("timestamp_us", ctypes.c_int64),
        ("orig_width", ctypes.c_uint16),
        ("orig_height", ctypes.c_uint16),
        ("model_width", ctypes.c_uint16),
        ("model_height", ctypes.c_uint16),
        ("seg_width", ctypes.c_uint16),
        ("seg_height", ctypes.c_uint16),
        ("scale_x", ctypes.c_float),
        ("scale_y", ctypes.c_float),
        ("pad_top", ctypes.c_float),
        ("pad_left", ctypes.c_float),
        ("task_type", ctypes.c_uint32),
        ("seg_valid", ctypes.c_uint32),
        ("write_id", ctypes.c_uint32),
        ("detect_ai_id", ctypes.c_char * AI_DET_ID_MAX),
        ("reserved", ctypes.c_uint8 * 16),
        ("dets", AiDetection * AI_DET_MAX),
        ("seg_mask", ctypes.c_uint8 * AI_DET_SEG_MASK_BYTES),
        ("frame_bgr", ctypes.c_uint8 * AI_DET_FRAME_BYTES),
    ]


RUNNING = True


def on_signal(signum, frame):
    del signum, frame
    global RUNNING
    RUNNING = False


def parse_args():
    parser = argparse.ArgumentParser(
        description="Show AI shared-memory results and draw boxes on the 640x640 frame."
    )
    parser.add_argument("--job-id", required=True, help="AI job id, maps to /ai_det_<job_id>")
    parser.add_argument("--window-name", default=None, help="Override display window title")
    parser.add_argument("--fps-limit", type=float, default=30.0, help="UI refresh limit")
    parser.add_argument("--show-secondary", action="store_true", help="Draw secondary detections too")
    parser.add_argument("--show-keypoints", action="store_true", help="Draw pose/landmark points")
    return parser.parse_args()


def shm_path_for_job(job_id: str) -> str:
    return os.path.join("/dev/shm", f"ai_det_{job_id}")


def open_packet_mmap(job_id: str):
    path = shm_path_for_job(job_id)
    fd = os.open(path, os.O_RDONLY)
    try:
        expected_size = ctypes.sizeof(AiDetPacket)
        actual_size = os.fstat(fd).st_size
        if actual_size < expected_size:
            raise RuntimeError(
                f"shared memory {path} is too small: {actual_size} bytes, "
                f"expected at least {expected_size}. "
                "AI job is likely still writing the old packet format. "
                "Restart the AI job so it recreates /ai_det_<job_id> with the new layout."
            )
        mm = mmap.mmap(fd, expected_size, access=mmap.ACCESS_READ)
    finally:
        os.close(fd)
    return path, mm


def packet_from_mmap(mm: mmap.mmap) -> AiDetPacket:
    return AiDetPacket.from_buffer_copy(mm[: ctypes.sizeof(AiDetPacket)])


def packet_valid(pkt: AiDetPacket) -> bool:
    return pkt.magic == AI_DET_SHM_MAGIC and pkt.version == AI_DET_SHM_VERSION


def frame_from_packet(pkt: AiDetPacket) -> np.ndarray:
    frame = np.ctypeslib.as_array(pkt.frame_bgr)
    frame = frame.reshape((AI_DET_FRAME_HEIGHT, AI_DET_FRAME_WIDTH, AI_DET_FRAME_CH))
    return frame.copy()


def clamp_box(x1, y1, x2, y2, width, height):
    x1 = max(0, min(width - 1, int(round(x1))))
    y1 = max(0, min(height - 1, int(round(y1))))
    x2 = max(0, min(width - 1, int(round(x2))))
    y2 = max(0, min(height - 1, int(round(y2))))
    return x1, y1, x2, y2


def map_orig_to_infer(pkt: AiDetPacket, x: float, y: float):
    scale_x = float(pkt.scale_x) if pkt.scale_x > 1e-6 else 1.0
    scale_y = float(pkt.scale_y) if pkt.scale_y > 1e-6 else 1.0
    pad_left = float(pkt.pad_left)
    pad_top = float(pkt.pad_top)
    ix = x * scale_x + pad_left
    iy = y * scale_y + pad_top
    return ix, iy


def draw_label(frame, text, x, y, color):
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    y0 = max(th + 4, y)
    cv2.rectangle(frame, (x, y0 - th - 6), (x + tw + 6, y0 + baseline - 2), color, -1)
    cv2.putText(frame, text, (x + 3, y0 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


def draw_packet(frame: np.ndarray, pkt: AiDetPacket, show_secondary: bool, show_keypoints: bool):
    color_main = (40, 210, 40)
    color_secondary = (0, 180, 255)
    for i in range(min(pkt.det_count, AI_DET_MAX)):
        det = pkt.dets[i]
        ix1, iy1 = map_orig_to_infer(pkt, det.x1, det.y1)
        ix2, iy2 = map_orig_to_infer(pkt, det.x2, det.y2)
        x1, y1, x2, y2 = clamp_box(ix1, iy1, ix2, iy2, frame.shape[1], frame.shape[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), color_main, 2)
        label = f"cls={det.class_id} score={det.score:.2f}"
        if det.tracker_id > 0:
            label += f" id={det.tracker_id}"
        draw_label(frame, label, x1, max(16, y1), color_main)

        if show_keypoints:
            for kp_idx in range(min(det.keypoint_count, AI_DET_POSE_KEYPOINTS)):
                kp = det.keypoints[kp_idx]
                if kp.score <= 0:
                    continue
                kfx, kfy = map_orig_to_infer(pkt, kp.x, kp.y)
                kx = int(round(kfx))
                ky = int(round(kfy))
                if 0 <= kx < frame.shape[1] and 0 <= ky < frame.shape[0]:
                    cv2.circle(frame, (kx, ky), 2, (255, 80, 80), -1)

        if show_secondary:
            for sj in range(min(det.secondary_det_count, AI_DET_SECONDARY_MAX)):
                sdet = det.secondary_dets[sj]
                sox1 = sdet.x1 + det.x1
                soy1 = sdet.y1 + det.y1
                sox2 = sdet.x2 + det.x1
                soy2 = sdet.y2 + det.y1
                six1, siy1 = map_orig_to_infer(pkt, sox1, soy1)
                six2, siy2 = map_orig_to_infer(pkt, sox2, soy2)
                sx1, sy1, sx2, sy2 = clamp_box(six1, siy1, six2, siy2, frame.shape[1], frame.shape[0])
                cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), color_secondary, 1)
                slabel = f"scls={sdet.class_id} {sdet.score:.2f}"
                draw_label(frame, slabel, sx1, max(16, sy1), color_secondary)

    footer = (
        f"cam={pkt.cam_id} seq={pkt.frame_seq} det={pkt.det_count} "
        f"task={pkt.task_type} write={pkt.write_id}"
    )
    cv2.putText(frame, footer, (10, frame.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 255), 1, cv2.LINE_AA)
    return frame


def main():
    args = parse_args()
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    try:
        path, mm = open_packet_mmap(args.job_id)
    except FileNotFoundError:
        print(f"Shared memory for job '{args.job_id}' does not exist yet.", file=sys.stderr)
        print("Start or restart the AI job first so it creates /dev/shm/ai_det_<job_id>.", file=sys.stderr)
        return 1
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    window_name = args.window_name or f"AI Viewer: {args.job_id}"
    print(f"Opened shared memory: {path}")
    print(f"Showing AI job: {args.job_id}")

    last_write_id = None
    delay = 1.0 / max(args.fps_limit, 1.0)

    try:
        while RUNNING:
            pkt = packet_from_mmap(mm)
            if not packet_valid(pkt):
                print("Waiting for valid AiDetPacket ...", file=sys.stderr)
                time.sleep(0.2)
                continue

            if last_write_id == pkt.write_id:
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
                time.sleep(delay)
                continue

            last_write_id = pkt.write_id
            frame = frame_from_packet(pkt)
            frame = draw_packet(frame, pkt, args.show_secondary, args.show_keypoints)
            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            time.sleep(delay)
    finally:
        mm.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
