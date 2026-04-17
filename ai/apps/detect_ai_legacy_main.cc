#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <set>
#include <string>
#include <vector>

#include "ai_result_shm.h"
#include "bytetrack_lite.h"
#include "face_align.h"
#include "plate_align.h"
#include "model_dispatch.h"
#include "model_type.h"
#include "shm_input_layout.h"

static volatile sig_atomic_t g_running = 1;
static const uint64_t FRAME_STALL_RECONNECT_MS = 5000;

static void signal_handler(int signo) {
    if (signo == SIGINT || signo == SIGTERM) {
        g_running = 0;
    }
}

static uint64_t now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

static uint32_t read_u32(const uint8_t* p, size_t off) {
    uint32_t v;
    memcpy(&v, p + off, sizeof(v));
    return v;
}

static int parse_class_filter(const char* arg, std::set<int>& out) {
    if (!arg || strcmp(arg, "all") == 0) {
        return 0;
    }
    std::string s(arg);
    size_t start = 0;
    while (start < s.size()) {
        size_t pos = s.find(',', start);
        std::string tok = s.substr(start, (pos == std::string::npos) ? std::string::npos : (pos - start));
        if (!tok.empty()) {
            out.insert(atoi(tok.c_str()));
        }
        if (pos == std::string::npos) break;
        start = pos + 1;
    }
    return 0;
}

static void close_input_shm(int* fd, uint8_t** base, size_t* size) {
    if (*base) {
        munmap(*base, *size);
        *base = nullptr;
    }
    if (*fd >= 0) {
        close(*fd);
        *fd = -1;
    }
    *size = 0;
}

static bool open_input_shm(const char* in_name, int* fd, uint8_t** base, size_t* size) {
    int in_fd = shm_open(in_name, O_RDWR, 0666);
    if (in_fd < 0) {
        return false;
    }

    struct stat st;
    if (fstat(in_fd, &st) != 0) {
        close(in_fd);
        return false;
    }

    size_t in_size = (size_t)st.st_size;
    if (in_size < SHM_META_SIZE + SHM_FRAME_SIZE) {
        close(in_fd);
        return false;
    }

    uint8_t* in_base = (uint8_t*)mmap(NULL, in_size, PROT_READ | PROT_WRITE, MAP_SHARED, in_fd, 0);
    if (in_base == MAP_FAILED) {
        close(in_fd);
        return false;
    }

    uint32_t meta_magic = read_u32(in_base, 0);
    if (meta_magic != SHM_META_MAGIC) {
        munmap(in_base, in_size);
        close(in_fd);
        return false;
    }

    *fd = in_fd;
    *base = in_base;
    *size = in_size;
    return true;
}

static bool is_align_face_transform(const char* transform_data) {
    return transform_data != nullptr && strcmp(transform_data, "align_face") == 0;
}

static bool is_align_plate_transform(const char* transform_data) {
    return transform_data != nullptr && strcmp(transform_data, "align_plate") == 0;
}

static bool is_supported_transform(const char* transform_data) {
    return transform_data == nullptr || is_align_face_transform(transform_data) || is_align_plate_transform(transform_data);
}

static float bilinear_sample_rgb(const uint8_t* src, int src_stride, int src_width, int src_height, float x, float y, int channel) {
    if (x < 0.0f || y < 0.0f || x > static_cast<float>(src_width - 1) || y > static_cast<float>(src_height - 1)) {
        return 0.0f;
    }

    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, src_width - 1);
    const int y1 = std::min(y0 + 1, src_height - 1);
    const float dx = x - static_cast<float>(x0);
    const float dy = y - static_cast<float>(y0);

    const uint8_t* p00 = src + y0 * src_stride + x0 * 3;
    const uint8_t* p01 = src + y0 * src_stride + x1 * 3;
    const uint8_t* p10 = src + y1 * src_stride + x0 * 3;
    const uint8_t* p11 = src + y1 * src_stride + x1 * 3;

    const float top = static_cast<float>(p00[channel]) +
                      (static_cast<float>(p01[channel]) - static_cast<float>(p00[channel])) * dx;
    const float bottom = static_cast<float>(p10[channel]) +
                         (static_cast<float>(p11[channel]) - static_cast<float>(p10[channel])) * dx;
    return top + (bottom - top) * dy;
}

static bool crop_resize_rgb_u8c3(const uint8_t* src,
                                 int src_width,
                                 int src_height,
                                 int src_stride,
                                 float x1,
                                 float y1,
                                 float x2,
                                 float y2,
                                 uint8_t* dst,
                                 int dst_width,
                                 int dst_height,
                                 int dst_stride) {
    if (!src || !dst || src_width <= 0 || src_height <= 0 || dst_width <= 0 || dst_height <= 0) {
        return false;
    }
    if (src_stride <= 0) {
        src_stride = src_width * 3;
    }
    if (dst_stride <= 0) {
        dst_stride = dst_width * 3;
    }

    x1 = std::max(0.0f, std::min(x1, static_cast<float>(src_width - 1)));
    y1 = std::max(0.0f, std::min(y1, static_cast<float>(src_height - 1)));
    x2 = std::max(0.0f, std::min(x2, static_cast<float>(src_width)));
    y2 = std::max(0.0f, std::min(y2, static_cast<float>(src_height)));
    const float crop_w = x2 - x1;
    const float crop_h = y2 - y1;
    if (crop_w < 1.0f || crop_h < 1.0f) {
        return false;
    }

    for (int dy = 0; dy < dst_height; ++dy) {
        uint8_t* row = dst + dy * dst_stride;
        const float sy = y1 + ((static_cast<float>(dy) + 0.5f) * crop_h / static_cast<float>(dst_height)) - 0.5f;
        for (int dx = 0; dx < dst_width; ++dx) {
            const float sx = x1 + ((static_cast<float>(dx) + 0.5f) * crop_w / static_cast<float>(dst_width)) - 0.5f;
            for (int c = 0; c < 3; ++c) {
                float v = bilinear_sample_rgb(src, src_stride, src_width, src_height, sx, sy, c);
                v = std::max(0.0f, std::min(255.0f, v));
                row[dx * 3 + c] = static_cast<uint8_t>(v + 0.5f);
            }
        }
    }
    return true;
}


static bool extract_plate_points_from_seg_mask(const uint8_t* seg_mask,
                                               int seg_width,
                                               int seg_height,
                                               int cls_id,
                                               const object_detect_result* det,
                                               float pad_left,
                                               float pad_top,
                                               float scale_x,
                                               float scale_y,
                                               float orig_x1,
                                               float orig_y1,
                                               float orig_x2,
                                               float orig_y2,
                                               bool crop_from_original,
                                               int stage2_src_w,
                                               int stage2_src_h,
                                               PlatePoint2f out_pts[4]) {
    if (!seg_mask || !det || !out_pts || seg_width <= 0 || seg_height <= 0) {
        return false;
    }

    const int mask_value = cls_id + 1;
    const int left = std::max(0, std::min(seg_width - 1, static_cast<int>(std::floor(det->box.left))));
    const int top = std::max(0, std::min(seg_height - 1, static_cast<int>(std::floor(det->box.top))));
    const int right = std::max(left + 1, std::min(seg_width, static_cast<int>(std::ceil(det->box.right))));
    const int bottom = std::max(top + 1, std::min(seg_height, static_cast<int>(std::ceil(det->box.bottom))));
    const int roi_w = right - left;
    const int roi_h = bottom - top;
    if (roi_w <= 1 || roi_h <= 1) {
        return false;
    }

    cv::Mat roi_mask(roi_h, roi_w, CV_8UC1, cv::Scalar(0));
    for (int y = 0; y < roi_h; ++y) {
        const uint8_t* src_row = seg_mask + (top + y) * seg_width + left;
        uint8_t* dst_row = roi_mask.ptr<uint8_t>(y);
        for (int x = 0; x < roi_w; ++x) {
            if (src_row[x] == mask_value) {
                dst_row[x] = 255;
            }
        }
    }

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(roi_mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty()) {
        return false;
    }

    size_t best_index = 0;
    double best_area = 0.0;
    for (size_t i = 0; i < contours.size(); ++i) {
        const double area = cv::contourArea(contours[i]);
        if (area > best_area) {
            best_area = area;
            best_index = i;
        }
    }

    std::vector<cv::Point> contour = contours[best_index];
    std::vector<cv::Point> approx;
    std::vector<cv::Point> best_quad;
    double best_score = std::numeric_limits<double>::max();
    const double arc = cv::arcLength(contour, true);
    for (double epsilon_factor : {0.01, 0.02, 0.03, 0.04, 0.05}) {
        std::vector<cv::Point> candidate;
        cv::approxPolyDP(contour, candidate, epsilon_factor * arc, true);
        if (candidate.size() == 4) {
            const double area = std::fabs(cv::contourArea(candidate));
            const double perimeter = cv::arcLength(candidate, true);
            if (perimeter > 1e-6) {
                const double side = perimeter / 4.0;
                const double score = std::fabs(area - side * side);
                if (score < best_score) {
                    best_score = score;
                    best_quad = candidate;
                }
            }
        }
    }

    if (!best_quad.empty()) {
        approx = best_quad;
    } else {
        cv::approxPolyDP(contour, approx, 0.04 * arc, true);
        if (approx.size() > 4) {
            std::vector<cv::Point> hull;
            cv::convexHull(approx, hull);
            const double hull_arc = cv::arcLength(hull, true);
            cv::approxPolyDP(hull, approx, 0.02 * hull_arc, true);
        }
        if (approx.size() != 4) {
            const cv::Rect rect = cv::boundingRect(contour);
            approx = {
                cv::Point(rect.x, rect.y),
                cv::Point(rect.x + rect.width, rect.y),
                cv::Point(rect.x + rect.width, rect.y + rect.height),
                cv::Point(rect.x, rect.y + rect.height),
            };
        }
    }

    if (approx.size() != 4) {
        return false;
    }

    std::vector<cv::Point2f> pts(4);
    for (int i = 0; i < 4; ++i) {
        pts[i] = cv::Point2f(static_cast<float>(left + approx[i].x), static_cast<float>(top + approx[i].y));
    }

    std::sort(pts.begin(), pts.end(), [](const cv::Point2f& a, const cv::Point2f& b) {
        return a.y < b.y;
    });
    std::vector<cv::Point2f> top_pts = {pts[0], pts[1]};
    std::vector<cv::Point2f> bottom_pts = {pts[2], pts[3]};
    std::sort(top_pts.begin(), top_pts.end(), [](const cv::Point2f& a, const cv::Point2f& b) {
        return a.x < b.x;
    });
    std::sort(bottom_pts.begin(), bottom_pts.end(), [](const cv::Point2f& a, const cv::Point2f& b) {
        return a.x < b.x;
    });

    cv::Point2f ordered[4] = {top_pts[0], top_pts[1], bottom_pts[1], bottom_pts[0]};
    for (int i = 0; i < 4; ++i) {
        if (crop_from_original) {
            const float orig_x = (ordered[i].x - pad_left) / (scale_x > 1e-6f ? scale_x : 1.0f);
            const float orig_y = (ordered[i].y - pad_top) / (scale_y > 1e-6f ? scale_y : 1.0f);
            const float sx = (orig_x2 - orig_x1) > 1e-6f ? static_cast<float>(stage2_src_w) / (orig_x2 - orig_x1) : 1.0f;
            const float sy = (orig_y2 - orig_y1) > 1e-6f ? static_cast<float>(stage2_src_h) / (orig_y2 - orig_y1) : 1.0f;
            out_pts[i].x = (orig_x - orig_x1) * sx;
            out_pts[i].y = (orig_y - orig_y1) * sy;
        } else {
            out_pts[i].x = ordered[i].x;
            out_pts[i].y = ordered[i].y;
        }
    }
    return true;
}

static constexpr uint32_t kNeedNv12Offset = 44u;
static constexpr int kNv12RingSlots = 4;
static constexpr int kCropMaxBatch = 8;
static constexpr int kCropW = 256;
static constexpr int kCropH = 256;
static constexpr size_t kNv12MaxBytes = static_cast<size_t>(1920) * 1080 * 3u / 2u;
static constexpr size_t kNv12RingSlotSize = 64u + kNv12MaxBytes;
static constexpr size_t kCropBytes = static_cast<size_t>(kCropW) * kCropH * 3u;

struct CropRequestCompat {
    uint16_t x1, y1, x2, y2;
    uint16_t out_w, out_h;
    uint16_t _pad;
    uint16_t _pad2;
    uint64_t frame_seq;
    uint64_t req_id;
};

struct CropBatchCompat {
    uint32_t batch_pending;
    uint32_t _pad[15];
    CropRequestCompat requests[kCropMaxBatch];
};

struct CropSlotCompat {
    uint32_t ready;
    uint16_t out_w, out_h;
    uint16_t _pad;
    uint64_t req_id;
    uint64_t actual_seq;
    uint8_t data[kCropBytes];
};

static size_t align64_size(size_t value) {
    return (value + 63u) & ~static_cast<size_t>(63u);
}

static size_t crop_batch_offset() {
    const size_t frames_offset = SHM_META_SIZE;
    const size_t frames_size = static_cast<size_t>(SHM_RING_SLOTS) * SHM_FRAME_SIZE;
    const size_t nv12_ring_offset = frames_offset + frames_size;
    const size_t nv12_ring_size = static_cast<size_t>(kNv12RingSlots) * kNv12RingSlotSize;
    return align64_size(nv12_ring_offset + nv12_ring_size);
}

static size_t crop_slot_offset(unsigned idx) {
    const size_t batch_off = crop_batch_offset();
    const size_t slots_off = align64_size(batch_off + sizeof(CropBatchCompat));
    return slots_off + static_cast<size_t>(idx) * sizeof(CropSlotCompat);
}

static void enable_original_frame_requests(uint8_t* in_base, size_t in_size) {
    if (!in_base || in_size <= kNeedNv12Offset + sizeof(uint32_t)) {
        return;
    }
    uint32_t* need_nv12 = reinterpret_cast<uint32_t*>(in_base + kNeedNv12Offset);
    __atomic_store_n(need_nv12, 1u, __ATOMIC_RELEASE);
}

static bool request_crop_bgr(uint8_t* in_base,
                             size_t in_size,
                             uint64_t frame_seq,
                             uint64_t req_id,
                             float x1,
                             float y1,
                             float x2,
                             float y2,
                             std::vector<uint8_t>& out_bgr,
                             int* out_w,
                             int* out_h) {
    const size_t batch_off = crop_batch_offset();
    const size_t slot_off = crop_slot_offset(0);
    if (!in_base || in_size < slot_off + sizeof(CropSlotCompat)) {
        return false;
    }

    enable_original_frame_requests(in_base, in_size);
    auto* batch = reinterpret_cast<CropBatchCompat*>(in_base + batch_off);
    auto* slot = reinterpret_cast<CropSlotCompat*>(in_base + slot_off);

    const uint16_t ix1 = static_cast<uint16_t>(std::max(0.0f, std::min(x1, 65535.0f)));
    const uint16_t iy1 = static_cast<uint16_t>(std::max(0.0f, std::min(y1, 65535.0f)));
    const uint16_t ix2 = static_cast<uint16_t>(std::max(0.0f, std::min(x2, 65535.0f)));
    const uint16_t iy2 = static_cast<uint16_t>(std::max(0.0f, std::min(y2, 65535.0f)));
    if (ix2 <= ix1 || iy2 <= iy1) {
        return false;
    }

    for (int attempt = 0; attempt < 50; ++attempt) {
        if (__atomic_load_n(&batch->batch_pending, __ATOMIC_ACQUIRE) == 0u) {
            break;
        }
        usleep(1000);
    }
    if (__atomic_load_n(&batch->batch_pending, __ATOMIC_ACQUIRE) != 0u) {
        return false;
    }

    memset(batch->requests, 0, sizeof(batch->requests));
    __atomic_store_n(&slot->ready, 0u, __ATOMIC_RELAXED);
    batch->requests[0].x1 = ix1;
    batch->requests[0].y1 = iy1;
    batch->requests[0].x2 = ix2;
    batch->requests[0].y2 = iy2;
    batch->requests[0].out_w = 0;
    batch->requests[0].out_h = 0;
    batch->requests[0].frame_seq = frame_seq;
    batch->requests[0].req_id = req_id;
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __atomic_store_n(&batch->batch_pending, 1u, __ATOMIC_RELEASE);

    for (int attempt = 0; attempt < 50; ++attempt) {
        if (__atomic_load_n(&slot->ready, __ATOMIC_ACQUIRE) == 1u && slot->req_id == req_id) {
            const int cw = slot->out_w;
            const int ch = slot->out_h;
            if (cw <= 0 || ch <= 0 || cw > kCropW || ch > kCropH) {
                return false;
            }
            const size_t bytes = static_cast<size_t>(cw) * ch * 3u;
            out_bgr.resize(bytes);
            memcpy(out_bgr.data(), slot->data, bytes);
            if (out_w) *out_w = cw;
            if (out_h) *out_h = ch;
            return true;
        }
        usleep(1000);
    }
    return false;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        printf("Usage: %s <detect_ai_id:str> <cam_id:int> <model_path> [model_type] [class_ids_csv|all] [--class-filter csv|all] [--model-path-2 path --model-type-2 type [--transform-data name]]\n", argv[0]);
        printf("Example: %s 8f4533b2-5422-4cac-bf3f-18c15ed33299 0 ../rtsp_to_shm/weights/yolov8.rknn yolov8_detect 0,3,5\n", argv[0]);
        return -1;
    }

    const char* detect_ai_id = argv[1];
    const int cam_id = atoi(argv[2]);
    const char* model_path = argv[3];
    detect_ai_model_type_t model_type = DETECT_AI_MODEL_YOLOV8_DETECT;
    const char* model_path_2 = nullptr;
    const char* transform_data = nullptr;
    detect_ai_model_type_t model_type_2 = DETECT_AI_MODEL_YOLOV8_DETECT;
    bool has_model_type_2 = false;

    int argi = 4;
    if (argi < argc && argv[argi][0] != '-') {
        if (!parse_detect_ai_model_type(argv[argi], &model_type)) {
            fprintf(stderr, "Unsupported model_type: %s\n", argv[argi]);
            return -1;
        }
        ++argi;
    }

    std::set<int> class_filter;
    if (argi < argc && argv[argi][0] != '-') {
        if (parse_class_filter(argv[argi], class_filter) != 0) {
            fprintf(stderr, "Invalid class filter: %s\n", argv[argi]);
            return -1;
        }
        ++argi;
    }

    while (argi < argc) {
        const char* opt = argv[argi++];
        if (strcmp(opt, "--class-filter") == 0) {
            if (argi >= argc) {
                fprintf(stderr, "Missing value for --class-filter\n");
                return -1;
            }
            if (parse_class_filter(argv[argi++], class_filter) != 0) {
                fprintf(stderr, "Invalid class filter\n");
                return -1;
            }
            continue;
        }
        if (strcmp(opt, "--model-path-2") == 0) {
            if (argi >= argc) {
                fprintf(stderr, "Missing value for --model-path-2\n");
                return -1;
            }
            model_path_2 = argv[argi++];
            continue;
        }
        if (strcmp(opt, "--model-type-2") == 0) {
            if (argi >= argc) {
                fprintf(stderr, "Missing value for --model-type-2\n");
                return -1;
            }
            if (!parse_detect_ai_model_type(argv[argi], &model_type_2)) {
                fprintf(stderr, "Unsupported model_type_2: %s\n", argv[argi]);
                return -1;
            }
            has_model_type_2 = true;
            ++argi;
            continue;
        }
        if (strcmp(opt, "--transform-data") == 0) {
            if (argi >= argc) {
                fprintf(stderr, "Missing value for --transform-data\n");
                return -1;
            }
            transform_data = argv[argi++];
            continue;
        }
        fprintf(stderr, "Unknown argument: %s\n", opt);
        return -1;
    }

    const bool has_model_2 = model_path_2 != nullptr;
    if (has_model_2 != has_model_type_2) {
        fprintf(stderr, "model_path_2 and model_type_2 must be provided together\n");
        return -1;
    }
    if (transform_data != nullptr && !has_model_2) {
        fprintf(stderr, "transform_data requires model 2\n");
        return -1;
    }
    if (!is_supported_transform(transform_data)) {
        fprintf(stderr, "Unsupported transform_data: %s\n", transform_data);
        return -1;
    }
    if (model_type == DETECT_AI_MODEL_FACE_RECOGNITION) {
        fprintf(stderr, "face_recognition chi ho tro cho model 2\n");
        return -1;
    }

    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);

    // Open input SHM from producer.
    char in_name[64];
    snprintf(in_name, sizeof(in_name), SHM_NAME_FMT, cam_id);
    int in_fd = -1;
    uint8_t* in_base = nullptr;
    size_t in_size = 0;

    // Retry loop for input shm.
    while (g_running && !open_input_shm(in_name, &in_fd, &in_base, &in_size)) {
        usleep(200 * 1000);
    }

    if (!in_base) {
        fprintf(stderr, "Cannot map input shm %s\n", in_name);
        return -1;
    }

    // Create output SHM for Python.
    char out_name[AI_DET_ID_MAX + 16];
    snprintf(out_name, sizeof(out_name), "/ai_det_%s", detect_ai_id);
    int out_fd = shm_open(out_name, O_CREAT | O_RDWR, 0666);
    if (out_fd < 0) {
        perror("shm_open output");
        munmap(in_base, in_size);
        close(in_fd);
        return -1;
    }
    size_t out_size = sizeof(AiDetPacket);
    if (ftruncate(out_fd, (off_t)out_size) != 0) {
        perror("ftruncate output");
        munmap(in_base, in_size);
        close(in_fd);
        close(out_fd);
        return -1;
    }
    auto* out_pkt = (AiDetPacket*)mmap(NULL, out_size, PROT_READ | PROT_WRITE, MAP_SHARED, out_fd, 0);
    if (out_pkt == MAP_FAILED) {
        perror("mmap output");
        munmap(in_base, in_size);
        close(in_fd);
        close(out_fd);
        return -1;
    }
    memset(out_pkt, 0, out_size);

    // Init RKNN models.
    rknn_app_context_t rknn_ctx;
    memset(&rknn_ctx, 0, sizeof(rknn_ctx));
    rknn_app_context_t rknn_ctx_2;
    memset(&rknn_ctx_2, 0, sizeof(rknn_ctx_2));
    init_post_process();
    if (init_detect_ai_model(model_type, model_path, &rknn_ctx) != 0) {
        fprintf(stderr, "Failed to init model: %s\n", model_path);
        munmap(out_pkt, out_size);
        munmap(in_base, in_size);
        close(out_fd);
        close(in_fd);
        return -1;
    }

    bool model2_ready = false;
    if (has_model_2) {
        if (init_detect_ai_model(model_type_2, model_path_2, &rknn_ctx_2) != 0) {
            fprintf(stderr, "Failed to init model 2: %s\n", model_path_2);
            release_detect_ai_model(model_type, &rknn_ctx);
            deinit_post_process();
            munmap(out_pkt, out_size);
            munmap(in_base, in_size);
            close(out_fd);
            close(in_fd);
            return -1;
        }
        model2_ready = true;
    }

    std::vector<uint8_t> rgb_buf(SHM_FRAME_BYTES);
    std::vector<uint8_t> stage2_rgb_buf;
    std::vector<uint8_t> producer_crop_bgr_buf;
    if (model2_ready) {
        stage2_rgb_buf.resize(static_cast<size_t>(rknn_ctx_2.model_width) * rknn_ctx_2.model_height * 3);
        producer_crop_bgr_buf.reserve(kCropBytes);
    }
    std::unique_ptr<AiDetPacket> pkt(new AiDetPacket());

    uint64_t last_seq = 0;
    uint32_t write_id = 0;
    uint64_t stat_t0 = now_ms();
    uint64_t last_new_frame_ms = stat_t0;
    uint32_t stat_frames = 0;
    uint32_t bad_header_count = 0;
    uint64_t crop_req_id = 1;
    ByteTrackLite tracker;

    printf("detect_ai started: detect_ai_id=%s cam=%d type=%s input=%s output=%s",
           detect_ai_id, cam_id, detect_ai_model_type_name(model_type), in_name, out_name);
    if (has_model_2) {
        printf(" stage2_path=%s stage2_type=%s",
               model_path_2, detect_ai_model_type_name(model_type_2));
        if (transform_data != nullptr) {
            printf(" transform=%s", transform_data);
        }
    }
    printf("\n");

    while (g_running) {
        if (!in_base) {
            while (g_running && !open_input_shm(in_name, &in_fd, &in_base, &in_size)) {
                usleep(200 * 1000);
            }
            if (!in_base) {
                continue;
            }
            last_seq = 0;
            bad_header_count = 0;
            last_new_frame_ms = now_ms();
            printf("[cam%d] input shm reconnected\n", cam_id);
        }

        if (in_size < SHM_META_SIZE + SHM_FRAME_SIZE * SHM_RING_SLOTS) {
            usleep(2000);
            continue;
        }

        uint32_t write_idx = read_u32(in_base, 16);
        uint32_t slot = write_idx % SHM_RING_SLOTS;
        size_t frame_off = SHM_META_SIZE + (size_t)slot * SHM_FRAME_SIZE;
        if (frame_off + SHM_FRAME_SIZE > in_size) {
            usleep(1000);
            continue;
        }

        const FrameHeaderIn* hdr = (const FrameHeaderIn*)(in_base + frame_off);
        if (hdr->magic != SHM_FRAME_MAGIC) {
            bad_header_count++;
            if (bad_header_count > 200) {
                close_input_shm(&in_fd, &in_base, &in_size);
                usleep(50 * 1000);
            } else {
                usleep(1000);
            }
            continue;
        }
        bad_header_count = 0;

        if (hdr->frame_seq == last_seq) {
            if (now_ms() - last_new_frame_ms > FRAME_STALL_RECONNECT_MS) {
                close_input_shm(&in_fd, &in_base, &in_size);
                usleep(50 * 1000);
            } else {
                usleep(1000);
            }
            continue;
        }
        last_new_frame_ms = now_ms();

        // Convert BGR frame in SHM to RGB for RKNN input.
        const uint8_t* bgr = in_base + frame_off + SHM_FRAME_HDR_SIZE;
        const int px = SHM_OUT_WIDTH * SHM_OUT_HEIGHT;
        for (int i = 0; i < px; ++i) {
            int j = i * 3;
            rgb_buf[j + 0] = bgr[j + 2];
            rgb_buf[j + 1] = bgr[j + 1];
            rgb_buf[j + 2] = bgr[j + 0];
        }

        image_buffer_t img;
        memset(&img, 0, sizeof(img));
        img.width = SHM_OUT_WIDTH;
        img.height = SHM_OUT_HEIGHT;
        img.width_stride = SHM_OUT_WIDTH;
        img.height_stride = SHM_OUT_HEIGHT;
        img.format = IMAGE_FORMAT_RGB888;
        img.size = SHM_FRAME_BYTES;
        img.virt_addr = rgb_buf.data();
        img.fd = -1;

        std::unique_ptr<object_detect_result_list> results(new object_detect_result_list());
        memset(results.get(), 0, sizeof(*results));

        int ret = inference_detect_ai_model(model_type, &rknn_ctx, &img, results.get());
        if (ret != 0) {
            fprintf(stderr, "[cam%d] inference_detect_ai_model failed ret=%d frame_seq=%lu model=%s\n",
                    cam_id, ret, (unsigned long)hdr->frame_seq, detect_ai_model_type_name(model_type));
            usleep(1000);
            continue;
        }
        tracker.update(results.get());

        memset(pkt.get(), 0, sizeof(*pkt));
        pkt->magic = AI_DET_SHM_MAGIC;
        pkt->version = AI_DET_SHM_VERSION;
        pkt->cam_id = (uint32_t)cam_id;
        pkt->frame_seq = hdr->frame_seq;
        pkt->timestamp_us = hdr->timestamp_us;
        pkt->orig_width = hdr->orig_width;
        pkt->orig_height = hdr->orig_height;
        pkt->model_width = SHM_OUT_WIDTH;
        pkt->model_height = SHM_OUT_HEIGHT;
        pkt->seg_width = SHM_OUT_WIDTH;
        pkt->seg_height = SHM_OUT_HEIGHT;
        pkt->scale_x = hdr->scale;
        pkt->scale_y = hdr->scale;
        pkt->pad_top = hdr->pad_top;
        pkt->pad_left = hdr->pad_left;
        pkt->task_type = (uint32_t)model_type;
        pkt->seg_valid = results->seg_valid ? 1u : 0u;
        snprintf(pkt->detect_ai_id, sizeof(pkt->detect_ai_id), "%s", detect_ai_id);
        memcpy(pkt->frame_bgr, bgr, SHM_FRAME_BYTES);
        if (results->seg_valid) {
            memcpy(pkt->seg_mask, results->seg_mask, AI_DET_SEG_MASK_BYTES);
            if (!class_filter.empty()) {
                for (int i = 0; i < AI_DET_SEG_MASK_BYTES; ++i) {
                    if (pkt->seg_mask[i] == 0) {
                        continue;
                    }
                    const int cls_id = (int)pkt->seg_mask[i] - 1;
                    if (class_filter.find(cls_id) == class_filter.end()) {
                        pkt->seg_mask[i] = 0;
                    }
                }
            }
        }

        for (int i = 0; i < results->count && pkt->det_count < AI_DET_MAX; ++i) {
            const object_detect_result* d = &results->results[i];
            if (!class_filter.empty() && class_filter.find(d->cls_id) == class_filter.end()) {
                continue;
            }

            float scale = hdr->scale > 1e-6f ? hdr->scale : 1.0f;
            float x1 = (d->box.left - hdr->pad_left) / scale;
            float y1 = (d->box.top - hdr->pad_top) / scale;
            float x2 = (d->box.right - hdr->pad_left) / scale;
            float y2 = (d->box.bottom - hdr->pad_top) / scale;

            x1 = std::max(0.0f, std::min(x1, (float)hdr->orig_width));
            y1 = std::max(0.0f, std::min(y1, (float)hdr->orig_height));
            x2 = std::max(0.0f, std::min(x2, (float)hdr->orig_width));
            y2 = std::max(0.0f, std::min(y2, (float)hdr->orig_height));
            if (x2 <= x1 || y2 <= y1) {
                continue;
            }

            AiDetection* od = &pkt->dets[pkt->det_count++];
            od->x1 = x1;
            od->y1 = y1;
            od->x2 = x2;
            od->y2 = y2;
            od->score = d->prop;
            od->class_id = d->cls_id;
            od->tracker_id = d->tracker_id;
            od->keypoint_count = d->keypoint_count;
            od->secondary_class_id = -1;
            od->secondary_score = 0.0f;
            od->secondary_count = 0;
            od->secondary_task_type = model2_ready ? static_cast<uint32_t>(model_type_2) : 0u;
            od->secondary_model_width = 0;
            od->secondary_model_height = 0;
            od->secondary_det_count = 0;
            memset(od->secondary_dets, 0, sizeof(od->secondary_dets));
            od->embedding_dim = 0;
            memset(od->embedding, 0, sizeof(od->embedding));
            for (int kp = 0; kp < d->keypoint_count && kp < AI_DET_POSE_KEYPOINTS; ++kp) {
                od->keypoints[kp].x = (d->keypoints[kp].x - hdr->pad_left) / scale;
                od->keypoints[kp].y = (d->keypoints[kp].y - hdr->pad_top) / scale;
                od->keypoints[kp].score = d->keypoints[kp].score;
                od->keypoints[kp].x = std::max(0.0f, std::min(od->keypoints[kp].x, (float)hdr->orig_width));
                od->keypoints[kp].y = std::max(0.0f, std::min(od->keypoints[kp].y, (float)hdr->orig_height));
            }

            if (model2_ready) {
                const int stage2_w = rknn_ctx_2.model_width;
                const int stage2_h = rknn_ctx_2.model_height;
                const int stage2_stride = stage2_w * 3;
                int crop_src_w = 0;
                int crop_src_h = 0;
                const bool crop_from_original = request_crop_bgr(in_base,
                                                                 in_size,
                                                                 hdr->frame_seq,
                                                                 crop_req_id++,
                                                                 x1,
                                                                 y1,
                                                                 x2,
                                                                 y2,
                                                                 producer_crop_bgr_buf,
                                                                 &crop_src_w,
                                                                 &crop_src_h);
                const uint8_t* stage2_src = crop_from_original
                    ? producer_crop_bgr_buf.data()
                    : ((model_type_2 == DETECT_AI_MODEL_FACE_RECOGNITION) ? bgr : rgb_buf.data());
                const int stage2_src_w = crop_from_original ? crop_src_w : SHM_OUT_WIDTH;
                const int stage2_src_h = crop_from_original ? crop_src_h : SHM_OUT_HEIGHT;
                const int stage2_src_stride = stage2_src_w * 3;
                bool prepared = false;

                if (is_align_face_transform(transform_data) && d->keypoint_count >= 5) {
                    FacePoint2f face_pts[5];
                    for (int kp = 0; kp < 5; ++kp) {
                        if (crop_from_original) {
                            const float sx = (x2 - x1) > 1e-6f ? static_cast<float>(stage2_src_w) / (x2 - x1) : 1.0f;
                            const float sy = (y2 - y1) > 1e-6f ? static_cast<float>(stage2_src_h) / (y2 - y1) : 1.0f;
                            face_pts[kp].x = (od->keypoints[kp].x - x1) * sx;
                            face_pts[kp].y = (od->keypoints[kp].y - y1) * sy;
                        } else {
                            face_pts[kp].x = d->keypoints[kp].x;
                            face_pts[kp].y = d->keypoints[kp].y;
                        }
                    }
                    prepared = align_face_u8c3(stage2_src,
                                              stage2_src_w,
                                              stage2_src_h,
                                              stage2_src_stride,
                                              face_pts,
                                              stage2_rgb_buf.data(),
                                              stage2_w,
                                              stage2_h,
                                              stage2_stride);
                } else if (is_align_plate_transform(transform_data)) {
                    PlatePoint2f plate_pts[4];
                    bool has_plate_points = false;
                    if (d->keypoint_count >= 4) {
                        for (int kp = 0; kp < 4; ++kp) {
                            if (crop_from_original) {
                                const float sx = (x2 - x1) > 1e-6f ? static_cast<float>(stage2_src_w) / (x2 - x1) : 1.0f;
                                const float sy = (y2 - y1) > 1e-6f ? static_cast<float>(stage2_src_h) / (y2 - y1) : 1.0f;
                                plate_pts[kp].x = (od->keypoints[kp].x - x1) * sx;
                                plate_pts[kp].y = (od->keypoints[kp].y - y1) * sy;
                            } else {
                                plate_pts[kp].x = d->keypoints[kp].x;
                                plate_pts[kp].y = d->keypoints[kp].y;
                            }
                        }
                        has_plate_points = true;
                    } else if (results->seg_valid) {
                        has_plate_points = extract_plate_points_from_seg_mask(results->seg_mask,
                                                                             results->seg_width,
                                                                             results->seg_height,
                                                                             d->cls_id,
                                                                             d,
                                                                             hdr->pad_left,
                                                                             hdr->pad_top,
                                                                             scale,
                                                                             scale,
                                                                             x1,
                                                                             y1,
                                                                             x2,
                                                                             y2,
                                                                             crop_from_original,
                                                                             stage2_src_w,
                                                                             stage2_src_h,
                                                                             plate_pts);
                    }
                    if (has_plate_points) {
                        prepared = align_plate_u8c3(stage2_src,
                                                   stage2_src_w,
                                                   stage2_src_h,
                                                   stage2_src_stride,
                                                   plate_pts,
                                                   stage2_rgb_buf.data(),
                                                   stage2_w,
                                                   stage2_h,
                                                   stage2_stride);
                    }
                }

                if (!prepared) {
                    if (crop_from_original) {
                        prepared = crop_resize_rgb_u8c3(stage2_src,
                                                        stage2_src_w,
                                                        stage2_src_h,
                                                        stage2_src_stride,
                                                        0.0f,
                                                        0.0f,
                                                        static_cast<float>(stage2_src_w),
                                                        static_cast<float>(stage2_src_h),
                                                        stage2_rgb_buf.data(),
                                                        stage2_w,
                                                        stage2_h,
                                                        stage2_stride);
                    } else {
                        prepared = crop_resize_rgb_u8c3(stage2_src,
                                                        stage2_src_w,
                                                        stage2_src_h,
                                                        stage2_src_stride,
                                                        static_cast<float>(d->box.left),
                                                        static_cast<float>(d->box.top),
                                                        static_cast<float>(d->box.right),
                                                        static_cast<float>(d->box.bottom),
                                                        stage2_rgb_buf.data(),
                                                        stage2_w,
                                                        stage2_h,
                                                        stage2_stride);
                    }
                }

                if (prepared) {
                    image_buffer_t stage2_img;
                    memset(&stage2_img, 0, sizeof(stage2_img));
                    stage2_img.width = stage2_w;
                    stage2_img.height = stage2_h;
                    stage2_img.width_stride = stage2_w;
                    stage2_img.height_stride = stage2_h;
                    stage2_img.format = IMAGE_FORMAT_RGB888;
                    stage2_img.size = stage2_w * stage2_h * 3;
                    stage2_img.virt_addr = stage2_rgb_buf.data();
                    stage2_img.fd = -1;

                    od->secondary_task_type = static_cast<uint32_t>(model_type_2);
                    od->secondary_model_width = stage2_w;
                    od->secondary_model_height = stage2_h;
                    if (model_type_2 == DETECT_AI_MODEL_FACE_RECOGNITION) {
                        face_embedding_result_t embedding_result;
                        memset(&embedding_result, 0, sizeof(embedding_result));
                        if (inference_detect_ai_embedding_model(model_type_2, &rknn_ctx_2, &stage2_img, &embedding_result) == 0 && embedding_result.valid) {
                            od->secondary_count = 1;
                            od->embedding_dim = std::min(embedding_result.dim, AI_DET_EMBEDDING_DIM);
                            for (int ei = 0; ei < od->embedding_dim; ++ei) {
                                od->embedding[ei] = embedding_result.embedding[ei];
                            }
                        }
                    } else {
                        object_detect_result_list secondary_results;
                        memset(&secondary_results, 0, sizeof(secondary_results));
                        if (inference_detect_ai_model(model_type_2, &rknn_ctx_2, &stage2_img, &secondary_results) == 0) {
                            od->secondary_count = secondary_results.count;
                            od->secondary_det_count = std::min(secondary_results.count, AI_DET_SECONDARY_MAX);
                            float best_score = 0.0f;
                            int best_class = -1;
                            for (int sj = 0; sj < secondary_results.count; ++sj) {
                                const object_detect_result* s = &secondary_results.results[sj];
                                if (sj < AI_DET_SECONDARY_MAX) {
                                    od->secondary_dets[sj].x1 = static_cast<float>(s->box.left);
                                    od->secondary_dets[sj].y1 = static_cast<float>(s->box.top);
                                    od->secondary_dets[sj].x2 = static_cast<float>(s->box.right);
                                    od->secondary_dets[sj].y2 = static_cast<float>(s->box.bottom);
                                    od->secondary_dets[sj].score = s->prop;
                                    od->secondary_dets[sj].class_id = s->cls_id;
                                    od->secondary_dets[sj].tracker_id = od->tracker_id;
                                }
                                if (sj == 0 || s->prop > best_score) {
                                    best_score = s->prop;
                                    best_class = s->cls_id;
                                }
                            }
                            if (best_class >= 0) {
                                od->secondary_class_id = best_class;
                                od->secondary_score = best_score;
                            }
                        }
                    }
                }
            }
        }

        pkt->write_id = ++write_id;

        memcpy(out_pkt, pkt.get(), sizeof(*pkt));
        __sync_synchronize();

        last_seq = hdr->frame_seq;
        stat_frames++;

        uint64_t t = now_ms();
        if (t - stat_t0 >= 1000) {
            double fps = (double)stat_frames * 1000.0 / (double)(t - stat_t0);
            printf("[cam%d] type=%s fps=%.1f frame_seq=%lu det=%u\n",
                   cam_id, detect_ai_model_type_name(model_type), fps, (unsigned long)last_seq, pkt->det_count);
            stat_t0 = t;
            stat_frames = 0;
        }
    }

    if (model2_ready) {
        release_detect_ai_model(model_type_2, &rknn_ctx_2);
    }
    release_detect_ai_model(model_type, &rknn_ctx);
    deinit_post_process();

    munmap(out_pkt, out_size);
    close_input_shm(&in_fd, &in_base, &in_size);
    close(out_fd);
    return 0;
}
