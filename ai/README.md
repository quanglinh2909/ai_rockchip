# AI Module

Thu muc `ai/` gom toan bo logic AI duoc tach rieng khoi producer/API hien tai de repo gon hon va de build theo huong C++/RKNN rieng.

## Cau truc

- `ai/include/detect_ai/`
  - header va kieu du lieu AI duoc dua qua tu `gstreamer-rgaconvert/rtsp_to_shm/libs/detect_ai`
- `ai/src/`
  - phan core model dispatch, YOLOv8, postprocess, tracking, face/plate align
- `ai/apps/detect_ai_legacy_main.cc`
  - entrypoint goc doc SHM cu (`/rtsp_cam_<id>`) de giu nguyen logic tham chieu
- `ai/apps/rk_rgb_detect_ai_main.cc`
  - entrypoint moi doc truc tiep tu `rk_rgb_ipc` cua `rkmpp_rgb_producer`

## Ghi chu kien truc

Module nay da duoc dua vao repo hien tai theo cau truc hop ly hon, nhung `detect_ai_legacy_main.cc` van giu input SHM cu de dam bao copy logic an toan.

Pipeline hien tai cua repo nay dung `rk_rgb_ipc.h` va `rkmpp_rgb_producer`, nen buoc tich hop tiep theo hop ly la viet mot app moi trong `ai/apps/` doc tu IPC hien tai thay vi SHM cu, nhung van tai su dung toan bo core trong `ai/src/`.

## Build

```bash
cd /home/orangepi/Documents/test/ai
make
```

Neu RKNN SDK nam o cho khac:

```bash
make RKNN_API_PATH=/path/to/rknpu2/runtime/Linux/librknn_api
```

Binary mac dinh:

```bash
./detect_ai_legacy
```

Binary moi cho pipeline hien tai:

```bash
make rk_rgb_detect_ai
./rk_rgb_detect_ai <detect_ai_id> <cam_id> <model_path> [model_type]
```

Vi du voi stage 2 OCR/plate:

```bash
./rk_rgb_detect_ai plate_job_cam2 2 /path/to/plate_detect.rknn yolov8_detect \
  --model-path-2 /path/to/plate_ocr.rknn --model-type-2 yolov8_detect --transform-data align_plate
```

Vi du voi face align:

```bash
./rk_rgb_detect_ai face_job_cam1 1 /path/to/face_detect.rknn yolov8_pose \
  --model-path-2 /path/to/face_embedding.rknn --model-type-2 face_recognition --transform-data align_face
```
