# Multi-RTSP Rockchip Sample

# Link model: https://drive.google.com/file/d/1N_WvsoeOh9nuYe02EJB8jfbHDXPoLLpf/view?usp=drive_link

This repo now includes a C producer / consumer sample that:

- reads many RTSP camera entries from `cameras.json`
- decodes with Rockchip `RKMPP`
- keeps the original full-resolution frame in `NV12 dma-buf`
- resizes and converts an inference stream to `RGB` with `RGA`
- writes frames into shared `dma-buf` slots
- lets a consumer attach by `camera id`
- lets the consumer request crop/full RGB back from the producer by `seq`
- includes a C HTTP API and web UI to manage `cameras.json`

## Files

- `cameras.json`: camera list
- `rkmpp_rgb_producer.c`: C producer using FFmpeg `rkmpp` decode and `RGA`
- `rgb_dma_consumer.c`: C consumer that receives `dma-buf` slot fds for one camera id
- `rk_rgb_ipc.h`: shared metadata for producer and consumer
- `camera_db.c` / `camera_db.h`: shared CRUD layer for `cameras.json`
- `camera_api_server.c`: C HTTP server for camera CRUD + web UI
- `camera_admin.html`: admin page served by the C API server
- `Makefile`: build rules for the C sample

## Camera JSON format

Minimal format:

```json
[
  {
    "id": 1,
    "name": "front-door",
    "uri": "rtsp://user:pass@192.168.1.10:554/stream1"
  }
]
```

Optional `codec` field if you already know the stream codec and want to skip probing:

```json
{
  "id": 1,
  "name": "front-door",
  "uri": "rtsp://user:pass@192.168.1.10:554/stream1",
  "codec": "h264"
}
```

## Zero-copy note

The Jellyfin Rockchip article is accurate that `MPP + RGA` can be used in a zero-copy pipeline on Rockchip. This sample follows that idea for:

- decode on `RKMPP`
- resize / format conversion on `RGA`

So the practical model is:

```text
RTSP -> RKMPP decode -> NV12 dma-buf ring
                        -> RGA resize/convert -> 640x640 RGB dma-buf -> consumer mmap
consumer detect -> send seq + box -> producer crop/convert from original NV12 -> RGB dma-buf response
```

The heavy inter-process copy is avoided, but the final RGB output is still CPU-visible memory in DRAM.

## C Producer / Consumer Sample

Build:

```bash
make
```

The producer is built against the local FFmpeg tree at `/home/orangepi/dev/ffmpeg`, because that tree contains the `RKMPP`-enabled FFmpeg build that matches the working CLI on this machine.

Producer for one RTSP:

```bash
./rkmpp_rgb_producer \
  --uri rtsp://192.168.103.62:8554/my_camera \
  --width 640 \
  --height 640 \
  --slots 4 \
  --socket /tmp/rk_rgb.sock \
  --shm /rk_rgb
```

Producer reading all cameras from `cameras.json`:

```bash
./rkmpp_rgb_producer
```

Equivalent explicit form:

```bash
./rkmpp_rgb_producer --config cameras.json
```

Consumer by camera id:

```bash
./rgb_dma_consumer --camera-id 2
```

Dump one frame while also showing the window:

```bash
./rgb_dma_consumer --camera-id 2 --dump cam2.ppm
```

Request the latest full-resolution RGB frame from the producer and save it:

```bash
./rgb_dma_consumer --camera-id 2 --request-full full_rgb.ppm
```

Request a crop using a detection box from the `640x640` inference image:

```bash
./rgb_dma_consumer --camera-id 2 \
  --request-crop plate.ppm \
  --box 220,260,140,60 \
  --crop-size 320,128
```

`--box` is interpreted in the `640x640` inference space. The consumer maps it back to the original frame size before asking the producer to crop from the stored `NV12 dma-buf`.

The naming convention is:

- socket: `/tmp/rk_rgb_cam_<camera_id>.sock`
- shared memory: `/rk_rgb_cam_<camera_id>`

Now `rkmpp_rgb_producer` defaults to `cameras.json` and runs all cameras inside one process using worker threads. `rgb_dma_consumer --camera-id N` attaches to the corresponding camera stream.

Pipeline of the C sample:

```text
RTSP -> FFmpeg demux -> RKMPP decode -> DRM_PRIME frame
     -> RGA copy -> original NV12 dma-buf ring
     -> RGA resize + RGB convert -> inference RGB dma-buf -> consumer mmap
     -> on demand: crop/convert from original NV12 -> RGB dma-buf response
```

Important practical note:

- the original frame is retained in `NV12 dma-buf`, not copied through CPU memory
- the inference stream is a separate `640x640 RGB dma-buf` ring for detection
- when the consumer needs a crop or the original image, it sends `seq` back to the producer and the producer converts only that requested image
- the inter-process copy through `pipe:1` is removed
- the consumer opens an SDL2 window and shows the selected camera in realtime

## Camera CRUD API And UI

The repo also includes a small C HTTP server that edits `cameras.json` directly with atomic writes.

AI logic from `/home/orangepi/gstreamer-rgaconvert/rtsp_to_shm/libs/detect_ai` has been moved into the local `ai/` module with a cleaner split:

- `ai/include/detect_ai/`: headers and shared AI data structures
- `ai/src/`: RKNN/YOLO/tracking/postprocess core
- `ai/apps/detect_ai_legacy_main.cc`: legacy SHM-based app kept as a reference entrypoint

Build the copied AI module with:

```bash
make ai_detect_legacy
```

For the current IPC-based pipeline, build the new AI app with:

```bash
make ai_detect_ipc
```

The producer now writes runtime camera state directly into each camera entry inside `cameras.json`, so there is no separate status database by default.

Run the API server:

```bash
./camera_api_server
```

By default, `camera_api_server` now starts the producer internally in the same program, so you no longer need to launch `rkmpp_rgb_producer` separately for the normal workflow.

Camera worker lifecycle is now dynamic:

- add camera: starts only the new camera worker
- edit camera: restarts only the edited camera worker
- delete camera: stops only that camera worker
- start camera: starts only that stopped camera worker
- stop camera: stops only that running camera worker

AI job lifecycle is also dynamic and separate from cameras:

- one camera can have many AI jobs
- AI jobs are stored in `ai_jobs.json`
- each AI job runs as its own `ai/rk_rgb_detect_ai` process
- add AI job: creates only that job
- edit AI job: restarts only the edited job
- delete AI job: stops only that job
- start AI job: starts only that stopped job
- stop AI job: stops only that running job

When a camera is started or stopped, the server also starts or stops the enabled AI jobs attached to that camera so the process set stays clean.

Manual control is available from both the web UI and HTTP API:

- `POST /api/cameras/<id>/start`
- `POST /api/cameras/<id>/stop`

Start/stop is persisted in `cameras.json` through the per-camera `enabled` flag, so the next server startup restores the same on/off camera set.

Open the UI in a browser:

```text
http://127.0.0.1:8080
```

Optional flags:

```bash
./camera_api_server --host 0.0.0.0 --port 8080 --config cameras.json --status-file cameras.json --ai-jobs ai_jobs.json --ai-binary ./ai/rk_rgb_detect_ai --ui camera_admin.html
```

If you want to run only the API/UI without the embedded producer:

```bash
./camera_api_server --no-producer
```

API endpoints:

```text
GET    /api/cameras
POST   /api/cameras
PUT    /api/cameras/<id>
DELETE /api/cameras/<id>
GET    /api/ai-jobs
POST   /api/ai-jobs
PUT    /api/ai-jobs/<job_id>
DELETE /api/ai-jobs/<job_id>
POST   /api/ai-jobs/<job_id>/start
POST   /api/ai-jobs/<job_id>/stop
```

Create example:

```bash
curl -X POST http://127.0.0.1:8080/api/cameras \
  -H 'Content-Type: application/json' \
  -d '{"name":"front-door","uri":"rtsp://user:pass@192.168.1.10:554/stream1","codec":"h264"}'
```

Update example:

```bash
curl -X PUT http://127.0.0.1:8080/api/cameras/2 \
  -H 'Content-Type: application/json' \
  -d '{"name":"front-door-updated","uri":"rtsp://user:pass@192.168.1.10:554/stream2","codec":"h265"}'
```

Delete example:

```bash
curl -X DELETE http://127.0.0.1:8080/api/cameras/2
```

Create AI job example:

```bash
curl -X POST http://127.0.0.1:8080/api/ai-jobs \
  -H 'Content-Type: application/json' \
  -d '{"job_id":"plate_cam2","name":"Plate Detect Cam 2","camera_id":2,"enabled":true,"model_path":"/models/plate_detect.rknn","model_type":"yolov8_detect","class_filter":"all","model_path_2":"/models/plate_ocr.rknn","model_type_2":"yolov8_detect","transform_data":"align_plate"}'
```

Start and stop AI job:

```bash
curl -X POST http://127.0.0.1:8080/api/ai-jobs/plate_cam2/start
curl -X POST http://127.0.0.1:8080/api/ai-jobs/plate_cam2/stop
```

The producer now loads `cameras.json` through `camera_db.c` too, so the web API, runtime state, and the RTSP pipeline share the same schema and parsing rules.

Runtime status fields now exposed by `GET /api/cameras`:

```text
runtime.state
runtime.connected
runtime.reconnect_attempts
runtime.produced_frames
runtime.last_error
runtime.updated_at_epoch_ms
```

Reconnect behavior:

- when a camera cannot open, producer marks it `connecting` or `reconnecting`
- when decode is running, producer marks it `connected`
- if the stream ends or drops, producer marks it `disconnected`, waits 2 seconds, and retries
- the web UI polls every 3 seconds and shows the latest state
