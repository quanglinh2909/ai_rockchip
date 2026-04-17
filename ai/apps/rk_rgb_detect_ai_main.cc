#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "ai_result_shm.h"
#include "bytetrack_lite.h"
#include "face_align.h"
#include "model_dispatch.h"
#include "model_type.h"
#include "plate_align.h"

static volatile sig_atomic_t g_running = 1;
static const char* RK_RGB_IPC_MAGIC = "RKRGB1";
static const uint32_t RK_RGB_IPC_VERSION = 3u;
static const uint32_t RK_RGB_IPC_MAX_SLOTS = 8u;
static const uint32_t RK_RGB_CMD_GET_FULL_RGB = 1u;
static const uint32_t RK_RGB_CMD_CROP_RGB = 2u;
static const uint32_t RK_RGB_IPC_SHM_NAME_LEN = 64u;
static const float RK_SAFE_ORIG_CROP_MIN = 128.0f;

struct rk_rgb_slot_meta_t {
    uint64_t seq;
    uint64_t pts_us;
    uint32_t bytes_used;
};

struct rk_rgb_shared_state_t {
    char magic[8];
    uint32_t version;
    uint32_t infer_width;
    uint32_t infer_height;
    uint32_t infer_stride;
    uint32_t infer_pixel_format;
    uint32_t infer_slot_count;
    uint32_t infer_slot_bytes;
    uint32_t infer_content_x;
    uint32_t infer_content_y;
    uint32_t infer_content_width;
    uint32_t infer_content_height;
    uint32_t orig_width;
    uint32_t orig_height;
    uint32_t orig_stride;
    uint32_t orig_height_stride;
    uint32_t orig_pixel_format;
    uint32_t orig_slot_count;
    uint32_t orig_slot_bytes;
    uint32_t latest_slot;
    uint64_t produced_frames;
    rk_rgb_slot_meta_t infer_slots[RK_RGB_IPC_MAX_SLOTS];
    rk_rgb_slot_meta_t orig_slots[RK_RGB_IPC_MAX_SLOTS];
};

struct rk_rgb_init_msg_t {
    char magic[8];
    uint32_t version;
    uint32_t infer_width;
    uint32_t infer_height;
    uint32_t infer_stride;
    uint32_t infer_pixel_format;
    uint32_t infer_slot_count;
    uint32_t infer_slot_bytes;
    uint32_t infer_content_x;
    uint32_t infer_content_y;
    uint32_t infer_content_width;
    uint32_t infer_content_height;
    uint32_t orig_width;
    uint32_t orig_height;
    uint32_t orig_stride;
    uint32_t orig_height_stride;
    uint32_t orig_pixel_format;
    uint32_t orig_slot_count;
    uint32_t orig_slot_bytes;
    char shm_name[RK_RGB_IPC_SHM_NAME_LEN];
};

struct rk_rgb_cmd_msg_t {
    char magic[8];
    uint32_t version;
    uint32_t type;
    uint32_t request_id;
    uint64_t seq;
    uint32_t x;
    uint32_t y;
    uint32_t width;
    uint32_t height;
    uint32_t out_width;
    uint32_t out_height;
};

struct rk_rgb_resp_msg_t {
    char magic[8];
    uint32_t version;
    uint32_t type;
    uint32_t request_id;
    int32_t status;
    uint32_t width;
    uint32_t height;
    uint32_t stride;
    uint32_t pixel_format;
    uint32_t bytes_used;
    uint64_t seq;
};

struct MappedSlot {
    int fd;
    void* map;
};

struct AppConfig {
    std::string detect_ai_id;
    int cam_id = 0;
    std::string model_path;
    detect_ai_model_type_t model_type = DETECT_AI_MODEL_YOLOV8_DETECT;
    float primary_conf = 0.25f;
    float secondary_conf = 0.25f;
    std::set<int> class_filter;
    std::string model_path_2;
    detect_ai_model_type_t model_type_2 = DETECT_AI_MODEL_YOLOV8_DETECT;
    bool has_model_2 = false;
    std::string transform_data;
    bool profile_cpu = false;
    bool disable_frame_bgr_copy = false;
    std::string debug_face_dump_dir;
    int debug_face_dump_limit = 0;
};

struct PerfStats {
    uint64_t frames = 0;
    uint64_t inference_us = 0;
    uint64_t tracking_us = 0;
    uint64_t frame_copy_us = 0;
    uint64_t stage2_us = 0;
    uint64_t publish_us = 0;
};

static void signal_handler(int signo) {
    if (signo == SIGINT || signo == SIGTERM) {
        g_running = 0;
    }
}

static int g_stage2_debug_frames_remaining = 8;

static uint64_t now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

static uint64_t now_us() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

static void swap_rgb_bgr_inplace(uint8_t* data, size_t pixel_count) {
    if (!data) {
        return;
    }
    for (size_t i = 0; i < pixel_count; ++i) {
        uint8_t* px = data + i * 3u;
        const uint8_t tmp = px[0];
        px[0] = px[2];
        px[2] = tmp;
    }
}

static bool ensure_directory_exists(const std::string& path) {
    if (path.empty()) {
        return false;
    }
    struct stat st;
    if (stat(path.c_str(), &st) == 0) {
        return S_ISDIR(st.st_mode);
    }
    if (mkdir(path.c_str(), 0777) == 0) {
        return true;
    }
    if (errno == EEXIST) {
        return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
    }
    return false;
}

static bool save_rgb_u8c3_png(const std::string& path,
                              const uint8_t* data,
                              int width,
                              int height,
                              int stride) {
    if (!data || width <= 0 || height <= 0 || stride < width * 3) {
        return false;
    }
    cv::Mat rgb(height, width, CV_8UC3, const_cast<uint8_t*>(data), (size_t)stride);
    cv::Mat bgr;
    cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
    return cv::imwrite(path, bgr);
}

static bool save_bgr_u8c3_png(const std::string& path,
                              const uint8_t* data,
                              int width,
                              int height,
                              int stride) {
    if (!data || width <= 0 || height <= 0 || stride < width * 3) {
        return false;
    }
    cv::Mat bgr(height, width, CV_8UC3, const_cast<uint8_t*>(data), (size_t)stride);
    return cv::imwrite(path, bgr);
}

static void dump_face_debug_artifacts(const AppConfig& cfg,
                                      uint64_t seq,
                                      int det_index,
                                      bool crop_from_original,
                                      const uint8_t* crop_rgb,
                                      int crop_w,
                                      int crop_h,
                                      int crop_stride,
                                      const uint8_t* aligned_bgr,
                                      int aligned_w,
                                      int aligned_h,
                                      int aligned_stride,
                                      const object_detect_result* d,
                                      const AiDetection* od) {
    if (cfg.debug_face_dump_dir.empty() || cfg.debug_face_dump_limit <= 0) {
        return;
    }
    if (!ensure_directory_exists(cfg.debug_face_dump_dir)) {
        fprintf(stderr, "failed to create debug_face_dump_dir: %s\n", cfg.debug_face_dump_dir.c_str());
        return;
    }

    char stem[256];
    snprintf(stem, sizeof(stem), "seq_%010llu_det_%02d", (unsigned long long)seq, det_index);
    const std::string base = cfg.debug_face_dump_dir + "/" + stem;

    save_rgb_u8c3_png(base + "_crop.png", crop_rgb, crop_w, crop_h, crop_stride);
    save_bgr_u8c3_png(base + "_aligned_bgr.png", aligned_bgr, aligned_w, aligned_h, aligned_stride);

    std::ofstream meta(base + "_meta.txt");
    if (meta.is_open()) {
        meta << "seq " << seq << "\n";
        meta << "det_index " << det_index << "\n";
        meta << "crop_from_original " << (crop_from_original ? 1 : 0) << "\n";
        meta << "orig_box " << od->x1 << " " << od->y1 << " " << od->x2 << " " << od->y2 << "\n";
        meta << "infer_box " << d->box.left << " " << d->box.top << " " << d->box.right << " " << d->box.bottom << "\n";
        meta << "keypoint_count " << d->keypoint_count << "\n";
        for (int kp = 0; kp < d->keypoint_count && kp < AI_DET_POSE_KEYPOINTS; ++kp) {
            meta << "kp" << kp << " "
                 << od->keypoints[kp].x << " "
                 << od->keypoints[kp].y << " "
                 << od->keypoints[kp].score << "\n";
        }
    }

    if (od->embedding_dim > 0) {
        std::ofstream emb(base + "_embedding.txt");
        if (emb.is_open()) {
            emb << "dim " << od->embedding_dim << "\n";
            emb << "embedding";
            for (int i = 0; i < od->embedding_dim; ++i) {
                emb << " " << od->embedding[i];
            }
            emb << "\n";
        }
    }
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
        if (pos == std::string::npos) {
            break;
        }
        start = pos + 1;
    }
    return 0;
}

static bool is_align_face_transform(const std::string& transform_data) {
    return transform_data == "align_face";
}

static bool is_align_plate_transform(const std::string& transform_data) {
    return transform_data == "align_plate";
}

static bool is_supported_transform(const std::string& transform_data) {
    return transform_data.empty() ||
           is_align_face_transform(transform_data) ||
           is_align_plate_transform(transform_data);
}

static int connect_socket_for_camera(int cam_id) {
    struct sockaddr_un addr;
    char path[128];
    int fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);

    if (fd < 0) {
        perror("socket");
        return -1;
    }
    snprintf(path, sizeof(path), "/tmp/rk_rgb_cam_%d.sock", cam_id);
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(path) >= sizeof(addr.sun_path)) {
        fprintf(stderr, "socket path too long: %s\n", path);
        close(fd);
        return -1;
    }
    memcpy(addr.sun_path, path, strlen(path) + 1u);
    if (connect(fd, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
        perror("connect");
        close(fd);
        return -1;
    }
    return fd;
}

static int receive_init(int sock_fd, rk_rgb_init_msg_t* init_msg, int* fds) {
    struct msghdr msg;
    struct iovec iov;
    char cmsg_buffer[CMSG_SPACE(sizeof(int) * RK_RGB_IPC_MAX_SLOTS)];
    struct cmsghdr* cmsg;
    ssize_t bytes;

    memset(&msg, 0, sizeof(msg));
    memset(cmsg_buffer, 0, sizeof(cmsg_buffer));
    iov.iov_base = init_msg;
    iov.iov_len = sizeof(*init_msg);
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buffer;
    msg.msg_controllen = sizeof(cmsg_buffer);

    bytes = recvmsg(sock_fd, &msg, 0);
    if (bytes < 0) {
        perror("recvmsg");
        return -1;
    }
    if ((size_t)bytes != sizeof(*init_msg)) {
        fprintf(stderr, "Unexpected init size %zd\n", bytes);
        return -1;
    }
    if (strncmp(init_msg->magic, RK_RGB_IPC_MAGIC, strlen(RK_RGB_IPC_MAGIC)) != 0 ||
        init_msg->version != RK_RGB_IPC_VERSION) {
        fprintf(stderr, "Bad init message from producer\n");
        return -1;
    }

    cmsg = CMSG_FIRSTHDR(&msg);
    if (!cmsg || cmsg->cmsg_level != SOL_SOCKET || cmsg->cmsg_type != SCM_RIGHTS) {
        fprintf(stderr, "Producer did not send dma-buf fds\n");
        return -1;
    }
    memcpy(fds, CMSG_DATA(cmsg), init_msg->infer_slot_count * sizeof(int));
    return 0;
}

static void map_infer_box_to_orig(const rk_rgb_init_msg_t* init_msg,
                                  float infer_x1,
                                  float infer_y1,
                                  float infer_x2,
                                  float infer_y2,
                                  float* orig_x1,
                                  float* orig_y1,
                                  float* orig_x2,
                                  float* orig_y2) {
    const float content_x = (float)init_msg->infer_content_x;
    const float content_y = (float)init_msg->infer_content_y;
    const float content_w = init_msg->infer_content_width ? (float)init_msg->infer_content_width : (float)init_msg->infer_width;
    const float content_h = init_msg->infer_content_height ? (float)init_msg->infer_content_height : (float)init_msg->infer_height;
    const float scale_x = content_w > 1e-6f ? (float)init_msg->orig_width / content_w : 1.0f;
    const float scale_y = content_h > 1e-6f ? (float)init_msg->orig_height / content_h : 1.0f;

    infer_x1 = std::max(content_x, std::min(infer_x1, content_x + content_w));
    infer_y1 = std::max(content_y, std::min(infer_y1, content_y + content_h));
    infer_x2 = std::max(content_x, std::min(infer_x2, content_x + content_w));
    infer_y2 = std::max(content_y, std::min(infer_y2, content_y + content_h));

    *orig_x1 = std::max(0.0f, std::min((infer_x1 - content_x) * scale_x, (float)init_msg->orig_width));
    *orig_y1 = std::max(0.0f, std::min((infer_y1 - content_y) * scale_y, (float)init_msg->orig_height));
    *orig_x2 = std::max(0.0f, std::min((infer_x2 - content_x) * scale_x, (float)init_msg->orig_width));
    *orig_y2 = std::max(0.0f, std::min((infer_y2 - content_y) * scale_y, (float)init_msg->orig_height));
}

static void expand_orig_crop_box_to_min_size(float frame_width,
                                             float frame_height,
                                             float min_size,
                                             float* io_x1,
                                             float* io_y1,
                                             float* io_x2,
                                             float* io_y2) {
    float x1;
    float y1;
    float x2;
    float y2;
    float width;
    float height;
    float center_x;
    float center_y;
    float target_w;
    float target_h;

    if (!io_x1 || !io_y1 || !io_x2 || !io_y2 || frame_width <= 0.0f || frame_height <= 0.0f || min_size <= 1.0f) {
        return;
    }

    x1 = std::max(0.0f, std::min(*io_x1, frame_width));
    y1 = std::max(0.0f, std::min(*io_y1, frame_height));
    x2 = std::max(x1 + 1.0f, std::min(*io_x2, frame_width));
    y2 = std::max(y1 + 1.0f, std::min(*io_y2, frame_height));
    width = x2 - x1;
    height = y2 - y1;

    target_w = std::min(frame_width, std::max(width, min_size));
    target_h = std::min(frame_height, std::max(height, min_size));
    center_x = 0.5f * (x1 + x2);
    center_y = 0.5f * (y1 + y2);

    x1 = center_x - 0.5f * target_w;
    y1 = center_y - 0.5f * target_h;
    x2 = x1 + target_w;
    y2 = y1 + target_h;

    if (x1 < 0.0f) {
        x2 -= x1;
        x1 = 0.0f;
    }
    if (y1 < 0.0f) {
        y2 -= y1;
        y1 = 0.0f;
    }
    if (x2 > frame_width) {
        x1 -= (x2 - frame_width);
        x2 = frame_width;
    }
    if (y2 > frame_height) {
        y1 -= (y2 - frame_height);
        y2 = frame_height;
    }

    *io_x1 = std::max(0.0f, x1);
    *io_y1 = std::max(0.0f, y1);
    *io_x2 = std::min(frame_width, std::max(*io_x1 + 1.0f, x2));
    *io_y2 = std::min(frame_height, std::max(*io_y1 + 1.0f, y2));
}

static bool request_crop_rgb(int sock_fd,
                             uint64_t seq,
                             uint32_t frame_width,
                             uint32_t frame_height,
                             float* io_x1,
                             float* io_y1,
                             float* io_x2,
                             float* io_y2,
                             std::vector<uint8_t>& out_rgb,
                             int* out_w,
                             int* out_h,
                             uint32_t request_id) {
    rk_rgb_cmd_msg_t cmd;
    rk_rgb_resp_msg_t resp;
    struct msghdr msg;
    struct iovec iov;
    char cmsg_buffer[CMSG_SPACE(sizeof(int))];
    struct cmsghdr* cmsg;
    int response_fd = -1;
    void* map = NULL;
    uint32_t crop_x;
    uint32_t crop_y;
    uint32_t crop_w;
    uint32_t crop_h;
    float x1;
    float y1;
    float x2;
    float y2;

    if (!io_x1 || !io_y1 || !io_x2 || !io_y2) {
        return false;
    }

    x1 = *io_x1;
    y1 = *io_y1;
    x2 = *io_x2;
    y2 = *io_y2;

    expand_orig_crop_box_to_min_size((float)frame_width,
                                     (float)frame_height,
                                     RK_SAFE_ORIG_CROP_MIN,
                                     &x1,
                                     &y1,
                                     &x2,
                                     &y2);

    x1 = std::max(0.0f, x1);
    y1 = std::max(0.0f, y1);
    x2 = std::max(x1 + 1.0f, x2);
    y2 = std::max(y1 + 1.0f, y2);
    *io_x1 = x1;
    *io_y1 = y1;
    *io_x2 = x2;
    *io_y2 = y2;

    crop_x = (uint32_t)std::floor(x1);
    crop_y = (uint32_t)std::floor(y1);
    crop_w = (uint32_t)std::ceil(x2) - crop_x;
    crop_h = (uint32_t)std::ceil(y2) - crop_y;
    if (crop_w == 0u || crop_h == 0u) {
        return false;
    }

    memset(&cmd, 0, sizeof(cmd));
    snprintf(cmd.magic, sizeof(cmd.magic), "%s", RK_RGB_IPC_MAGIC);
    cmd.version = RK_RGB_IPC_VERSION;
    cmd.type = RK_RGB_CMD_CROP_RGB;
    cmd.request_id = request_id;
    cmd.seq = seq;
    cmd.x = crop_x;
    cmd.y = crop_y;
    cmd.width = crop_w;
    cmd.height = crop_h;
    cmd.out_width = crop_w;
    cmd.out_height = crop_h;

    if (send(sock_fd, &cmd, sizeof(cmd), 0) != (ssize_t)sizeof(cmd)) {
        perror("send crop request");
        return false;
    }

    memset(&msg, 0, sizeof(msg));
    memset(cmsg_buffer, 0, sizeof(cmsg_buffer));
    iov.iov_base = &resp;
    iov.iov_len = sizeof(resp);
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buffer;
    msg.msg_controllen = sizeof(cmsg_buffer);
    if (recvmsg(sock_fd, &msg, 0) != (ssize_t)sizeof(resp)) {
        return false;
    }
    if (resp.status != 0) {
        return false;
    }

    cmsg = CMSG_FIRSTHDR(&msg);
    if (!cmsg || cmsg->cmsg_level != SOL_SOCKET || cmsg->cmsg_type != SCM_RIGHTS) {
        return false;
    }
    memcpy(&response_fd, CMSG_DATA(cmsg), sizeof(response_fd));
    map = mmap(NULL, resp.bytes_used, PROT_READ, MAP_SHARED, response_fd, 0);
    if (map == MAP_FAILED) {
        close(response_fd);
        return false;
    }

    out_rgb.resize((size_t)resp.width * resp.height * 3u);
    for (uint32_t row = 0; row < resp.height; ++row) {
        memcpy(out_rgb.data() + row * resp.width * 3u,
               (const uint8_t*)map + row * resp.stride * 3u,
               resp.width * 3u);
    }
    *out_w = (int)resp.width;
    *out_h = (int)resp.height;
    munmap(map, resp.bytes_used);
    close(response_fd);
    return true;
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

    x1 = std::max(0.0f, std::min(x1, (float)(src_width - 1)));
    y1 = std::max(0.0f, std::min(y1, (float)(src_height - 1)));
    x2 = std::max(0.0f, std::min(x2, (float)src_width));
    y2 = std::max(0.0f, std::min(y2, (float)src_height));
    if (x2 <= x1 || y2 <= y1) {
        return false;
    }

    const float crop_w = x2 - x1;
    const float crop_h = y2 - y1;
    for (int dy = 0; dy < dst_height; ++dy) {
        uint8_t* row = dst + dy * dst_stride;
        const float sy = y1 + ((dy + 0.5f) * crop_h / dst_height) - 0.5f;
        int y0 = std::max(0, std::min((int)sy, src_height - 1));
        for (int dx = 0; dx < dst_width; ++dx) {
            const float sx = x1 + ((dx + 0.5f) * crop_w / dst_width) - 0.5f;
            int x0 = std::max(0, std::min((int)sx, src_width - 1));
            const uint8_t* p = src + y0 * src_stride + x0 * 3;
            row[dx * 3 + 0] = p[0];
            row[dx * 3 + 1] = p[1];
            row[dx * 3 + 2] = p[2];
        }
    }
    return true;
}

static bool letterbox_rgb_u8c3(const uint8_t* src,
                               int src_width,
                               int src_height,
                               int src_stride,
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

    cv::Mat src_mat(src_height, src_width, CV_8UC3, const_cast<uint8_t*>(src), static_cast<size_t>(src_stride));
    cv::Mat dst_mat(dst_height, dst_width, CV_8UC3, dst, static_cast<size_t>(dst_stride));
    dst_mat.setTo(cv::Scalar(0, 0, 0));

    const float r = std::min(static_cast<float>(dst_width) / static_cast<float>(src_width),
                             static_cast<float>(dst_height) / static_cast<float>(src_height));
    const int new_w = std::max(1, static_cast<int>(std::round(src_width * r)));
    const int new_h = std::max(1, static_cast<int>(std::round(src_height * r)));
    const int dw = dst_width - new_w;
    const int dh = dst_height - new_h;
    const int left = static_cast<int>(std::round(dw / 2.0f - 0.1f));
    const int top = static_cast<int>(std::round(dh / 2.0f - 0.1f));

    cv::Mat resized;
    if (src_width != new_w || src_height != new_h) {
        cv::resize(src_mat, resized, cv::Size(new_w, new_h), 0.0, 0.0, cv::INTER_LINEAR);
    } else {
        resized = src_mat;
    }

    resized.copyTo(dst_mat(cv::Rect(left, top, resized.cols, resized.rows)));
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
                                               int orig_frame_w,
                                               int orig_frame_h,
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
    const int left = std::max(0, std::min(seg_width - 1, (int)std::floor(det->box.left)));
    const int top = std::max(0, std::min(seg_height - 1, (int)std::floor(det->box.top)));
    const int right = std::max(left + 1, std::min(seg_width, (int)std::ceil(det->box.right)));
    const int bottom = std::max(top + 1, std::min(seg_height, (int)std::ceil(det->box.bottom)));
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

    cv::Mat contour_mask = roi_mask;
    std::vector<cv::Point> contour;
    bool contour_in_original_space = false;
    int crop_x0 = 0;
    int crop_y0 = 0;
    if (crop_from_original && stage2_src_w > 1 && stage2_src_h > 1) {
        cv::Mat full_mask(seg_height, seg_width, CV_8UC1, cv::Scalar(0));
        for (int y = 0; y < seg_height; ++y) {
            uint8_t* dst_row = full_mask.ptr<uint8_t>(y);
            const uint8_t* src_row = seg_mask + y * seg_width;
            for (int x = 0; x < seg_width; ++x) {
                if (src_row[x] == mask_value) {
                    dst_row[x] = 255;
                }
            }
        }

        const int content_x = std::max(0, std::min(seg_width - 1, (int)std::floor(pad_left)));
        const int content_y = std::max(0, std::min(seg_height - 1, (int)std::floor(pad_top)));
        const int content_w = std::max(1, std::min(seg_width - content_x, (int)std::round(orig_frame_w * (scale_x > 1e-6f ? scale_x : 1.0f))));
        const int content_h = std::max(1, std::min(seg_height - content_y, (int)std::round(orig_frame_h * (scale_y > 1e-6f ? scale_y : 1.0f))));
        cv::Mat content_mask = full_mask(cv::Rect(content_x, content_y, content_w, content_h));
        cv::Mat orig_mask;
        cv::resize(content_mask, orig_mask, cv::Size(orig_frame_w, orig_frame_h), 0.0, 0.0, cv::INTER_LINEAR);
        cv::threshold(orig_mask, orig_mask, 1, 255, cv::THRESH_BINARY);
        crop_x0 = std::max(0, std::min(orig_frame_w - 1, (int)std::floor(orig_x1)));
        crop_y0 = std::max(0, std::min(orig_frame_h - 1, (int)std::floor(orig_y1)));

        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(orig_mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        if (contours.empty()) {
            return false;
        }

        const int det_x1 = std::max(0, std::min(orig_frame_w - 1, (int)std::floor(orig_x1)));
        const int det_y1 = std::max(0, std::min(orig_frame_h - 1, (int)std::floor(orig_y1)));
        const int det_x2 = std::max(det_x1 + 1, std::min(orig_frame_w, (int)std::ceil(orig_x2)));
        const int det_y2 = std::max(det_y1 + 1, std::min(orig_frame_h, (int)std::ceil(orig_y2)));
        const cv::Rect det_rect(det_x1, det_y1, det_x2 - det_x1, det_y2 - det_y1);

        size_t best_index = 0;
        double best_intersection = -1.0;
        double best_area = 0.0;
        for (size_t i = 0; i < contours.size(); ++i) {
            const cv::Rect rect = cv::boundingRect(contours[i]);
            const cv::Rect inter = rect & det_rect;
            const double intersection = (double)inter.area();
            const double area = cv::contourArea(contours[i]);
            if (intersection > best_intersection || (std::abs(intersection - best_intersection) < 1e-6 && area > best_area)) {
                best_intersection = intersection;
                best_area = area;
                best_index = i;
            }
        }

        contour = contours[best_index];
        contour_in_original_space = true;
    } else {
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(contour_mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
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

        contour = contours[best_index];
    }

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
        if (contour_in_original_space) {
            pts[i] = cv::Point2f((float)approx[i].x, (float)approx[i].y);
        } else {
            pts[i] = cv::Point2f((float)(left + approx[i].x), (float)(top + approx[i].y));
        }
    }

    std::sort(pts.begin(), pts.end(), [](const cv::Point2f& a, const cv::Point2f& b) { return a.y < b.y; });
    std::vector<cv::Point2f> top_pts = {pts[0], pts[1]};
    std::vector<cv::Point2f> bottom_pts = {pts[2], pts[3]};
    std::sort(top_pts.begin(), top_pts.end(), [](const cv::Point2f& a, const cv::Point2f& b) { return a.x < b.x; });
    std::sort(bottom_pts.begin(), bottom_pts.end(), [](const cv::Point2f& a, const cv::Point2f& b) { return a.x < b.x; });

    cv::Point2f ordered[4] = {top_pts[0], top_pts[1], bottom_pts[1], bottom_pts[0]};
    for (int i = 0; i < 4; ++i) {
        if (crop_from_original) {
            out_pts[i].x = ordered[i].x - (float)crop_x0;
            out_pts[i].y = ordered[i].y - (float)crop_y0;
        } else {
            out_pts[i].x = ordered[i].x - det->box.left;
            out_pts[i].y = ordered[i].y - det->box.top;
        }
    }
    return true;
}

static void fill_output_packet_frame_bgr(AiDetPacket* pkt, const uint8_t* infer_rgb, uint32_t width, uint32_t height, uint32_t stride) {
    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t* src = infer_rgb + y * stride * 3u;
        uint8_t* dst = pkt->frame_bgr + y * width * 3u;
        for (uint32_t x = 0; x < width; ++x) {
            dst[x * 3 + 0] = src[x * 3 + 2];
            dst[x * 3 + 1] = src[x * 3 + 1];
            dst[x * 3 + 2] = src[x * 3 + 0];
        }
    }
}

static int parse_args(int argc, char** argv, AppConfig* cfg) {
    int argi = 4;

    if (argc < 4) {
        fprintf(stderr,
                "Usage: %s <detect_ai_id:str> <cam_id:int> <model_path> [model_type] [class_ids_csv|all] "
                "[--class-filter csv|all] [--model-path-2 path --model-type-2 type [--transform-data name]] "
                "[--profile-cpu] [--disable-frame-bgr-copy]\n",
                argv[0]);
        return -1;
    }

    cfg->detect_ai_id = argv[1];
    cfg->cam_id = atoi(argv[2]);
    cfg->model_path = argv[3];

    if (argi < argc && argv[argi][0] != '-') {
        if (!parse_detect_ai_model_type(argv[argi], &cfg->model_type)) {
            fprintf(stderr, "Unsupported model_type: %s\n", argv[argi]);
            return -1;
        }
        ++argi;
    }
    if (argi < argc && argv[argi][0] != '-') {
        if (parse_class_filter(argv[argi], cfg->class_filter) != 0) {
            return -1;
        }
        ++argi;
    }

    while (argi < argc) {
        const char* opt = argv[argi++];
        if (strcmp(opt, "--class-filter") == 0 && argi < argc) {
            if (parse_class_filter(argv[argi++], cfg->class_filter) != 0) {
                return -1;
            }
            continue;
        }
        if (strcmp(opt, "--primary-conf") == 0 && argi < argc) {
            cfg->primary_conf = std::max(0.0f, std::min(1.0f, (float)atof(argv[argi++])));
            continue;
        }
        if (strcmp(opt, "--secondary-conf") == 0 && argi < argc) {
            cfg->secondary_conf = std::max(0.0f, std::min(1.0f, (float)atof(argv[argi++])));
            continue;
        }
        if (strcmp(opt, "--model-path-2") == 0 && argi < argc) {
            cfg->model_path_2 = argv[argi++];
            cfg->has_model_2 = true;
            continue;
        }
        if (strcmp(opt, "--model-type-2") == 0 && argi < argc) {
            if (!parse_detect_ai_model_type(argv[argi++], &cfg->model_type_2)) {
                return -1;
            }
            continue;
        }
        if (strcmp(opt, "--transform-data") == 0 && argi < argc) {
            cfg->transform_data = argv[argi++];
            continue;
        }
        if (strcmp(opt, "--profile-cpu") == 0) {
            cfg->profile_cpu = true;
            continue;
        }
        if (strcmp(opt, "--disable-frame-bgr-copy") == 0) {
            cfg->disable_frame_bgr_copy = true;
            continue;
        }
        if (strcmp(opt, "--debug-face-dump-dir") == 0 && argi < argc) {
            cfg->debug_face_dump_dir = argv[argi++];
            continue;
        }
        if (strcmp(opt, "--debug-face-dump-limit") == 0 && argi < argc) {
            cfg->debug_face_dump_limit = std::max(0, atoi(argv[argi++]));
            continue;
        }
        fprintf(stderr, "Unknown argument: %s\n", opt);
        return -1;
    }
    if (!is_supported_transform(cfg->transform_data)) {
        fprintf(stderr, "Unsupported transform_data: %s\n", cfg->transform_data.c_str());
        return -1;
    }
    return 0;
}

int main(int argc, char** argv) {
    AppConfig cfg;
    rk_rgb_init_msg_t init_msg;
    rk_rgb_shared_state_t* shared = NULL;
    MappedSlot slots[RK_RGB_IPC_MAX_SLOTS];
    int slot_fds[RK_RGB_IPC_MAX_SLOTS];
    int sock_fd = -1;
    int shm_fd = -1;
    int out_fd = -1;
    size_t out_size = sizeof(AiDetPacket);
    AiDetPacket* out_pkt = NULL;
    rknn_app_context_t model_ctx;
    rknn_app_context_t model_ctx_2;
    std::vector<uint8_t> stage2_rgb;
    std::vector<uint8_t> crop_rgb;
    std::vector<uint8_t> crop_rgb_fullres;
    std::unique_ptr<AiDetPacket> pkt(new AiDetPacket());
    ByteTrackLite tracker;
    uint64_t last_seq = 0;
    uint32_t write_id = 0;
    uint64_t stat_t0;
    uint32_t stat_frames = 0;
    uint32_t request_id = 1000;
    PerfStats perf_stats;

    memset(&init_msg, 0, sizeof(init_msg));
    memset(&model_ctx, 0, sizeof(model_ctx));
    memset(&model_ctx_2, 0, sizeof(model_ctx_2));
    memset(slots, 0, sizeof(slots));
    for (uint32_t i = 0; i < RK_RGB_IPC_MAX_SLOTS; ++i) {
        slots[i].fd = -1;
        slots[i].map = NULL;
        slot_fds[i] = -1;
    }

    if (parse_args(argc, argv, &cfg) < 0) {
        return 1;
    }

    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);

    sock_fd = connect_socket_for_camera(cfg.cam_id);
    if (sock_fd < 0) {
        return 1;
    }
    if (receive_init(sock_fd, &init_msg, slot_fds) < 0) {
        close(sock_fd);
        return 1;
    }
    if (init_msg.infer_width != AI_DET_FRAME_WIDTH || init_msg.infer_height != AI_DET_FRAME_HEIGHT) {
        fprintf(stderr, "This AI app currently expects %dx%d infer frames, got %ux%u\n",
                AI_DET_FRAME_WIDTH, AI_DET_FRAME_HEIGHT, init_msg.infer_width, init_msg.infer_height);
        close(sock_fd);
        return 1;
    }

    shm_fd = shm_open(init_msg.shm_name, O_RDONLY, 0);
    if (shm_fd < 0) {
        perror("shm_open");
        close(sock_fd);
        return 1;
    }
    shared = (rk_rgb_shared_state_t*)mmap(NULL, sizeof(*shared), PROT_READ, MAP_SHARED, shm_fd, 0);
    if (shared == MAP_FAILED) {
        perror("mmap shared");
        close(shm_fd);
        close(sock_fd);
        return 1;
    }

    for (uint32_t i = 0; i < init_msg.infer_slot_count; ++i) {
        slots[i].fd = slot_fds[i];
        slots[i].map = mmap(NULL, init_msg.infer_slot_bytes, PROT_READ, MAP_SHARED, slots[i].fd, 0);
        if (slots[i].map == MAP_FAILED) {
            perror("mmap infer slot");
            return 1;
        }
    }

    {
        char out_name[AI_DET_ID_MAX + 16];
        snprintf(out_name, sizeof(out_name), "/ai_det_%s", cfg.detect_ai_id.c_str());
        out_fd = shm_open(out_name, O_CREAT | O_RDWR, 0666);
        if (out_fd < 0) {
            perror("shm_open output");
            return 1;
        }
        if (ftruncate(out_fd, (off_t)out_size) != 0) {
            perror("ftruncate output");
            return 1;
        }
        out_pkt = (AiDetPacket*)mmap(NULL, out_size, PROT_READ | PROT_WRITE, MAP_SHARED, out_fd, 0);
        if (out_pkt == MAP_FAILED) {
            perror("mmap output");
            return 1;
        }
        memset(out_pkt, 0, out_size);
    }

    init_post_process();
    if (init_detect_ai_model(cfg.model_type, cfg.model_path.c_str(), &model_ctx) != 0) {
        fprintf(stderr, "Failed to init model 1: %s\n", cfg.model_path.c_str());
        return 1;
    }
    if (cfg.has_model_2) {
        if (init_detect_ai_model(cfg.model_type_2, cfg.model_path_2.c_str(), &model_ctx_2) != 0) {
            fprintf(stderr, "Failed to init model 2: %s\n", cfg.model_path_2.c_str());
            return 1;
        }
        stage2_rgb.resize((size_t)model_ctx_2.model_width * model_ctx_2.model_height * 3u);
    }

    fprintf(stdout, "rk_rgb_detect_ai started: cam=%d model1=%s\n",
            cfg.cam_id, detect_ai_model_type_name(cfg.model_type));
    stat_t0 = now_ms();

    while (g_running) {
        const uint32_t latest_slot = __atomic_load_n(&shared->latest_slot, __ATOMIC_ACQUIRE);
        const uint64_t seq = __atomic_load_n(&shared->infer_slots[latest_slot].seq, __ATOMIC_ACQUIRE);
        const uint64_t pts_us = __atomic_load_n(&shared->infer_slots[latest_slot].pts_us, __ATOMIC_ACQUIRE);
        const uint8_t* infer_rgb = NULL;
        image_buffer_t img;
        object_detect_result_list results;
        uint64_t t_infer0;
        uint64_t t_track0;
        uint64_t t_frame_copy0;
        uint64_t t_stage20;
        uint64_t t_publish0;

        if (latest_slot >= init_msg.infer_slot_count || seq == 0 || seq == last_seq) {
            usleep(1000);
            continue;
        }

        infer_rgb = (const uint8_t*)slots[latest_slot].map;
        memset(&img, 0, sizeof(img));
        img.width = (int)init_msg.infer_width;
        img.height = (int)init_msg.infer_height;
        img.width_stride = (int)init_msg.infer_stride;
        img.height_stride = (int)init_msg.infer_height;
        img.format = IMAGE_FORMAT_RGB888;
        img.size = init_msg.infer_slot_bytes;
        img.virt_addr = (unsigned char*)infer_rgb;
        img.fd = -1;

        memset(&results, 0, sizeof(results));
        t_infer0 = cfg.profile_cpu ? now_us() : 0u;
        if (inference_detect_ai_model(cfg.model_type, &model_ctx, &img, &results) != 0) {
            fprintf(stderr, "[cam%d] inference failed seq=%llu\n", cfg.cam_id, (unsigned long long)seq);
            usleep(1000);
            continue;
        }
        if (cfg.profile_cpu) {
            perf_stats.inference_us += now_us() - t_infer0;
        }
        t_track0 = cfg.profile_cpu ? now_us() : 0u;
        tracker.update(&results);
        if (cfg.profile_cpu) {
            perf_stats.tracking_us += now_us() - t_track0;
        }

        memset(pkt.get(), 0, sizeof(*pkt));
        pkt->magic = AI_DET_SHM_MAGIC;
        pkt->version = AI_DET_SHM_VERSION;
        pkt->cam_id = (uint32_t)cfg.cam_id;
        pkt->frame_seq = seq;
        pkt->timestamp_us = (int64_t)pts_us;
        pkt->orig_width = (uint16_t)init_msg.orig_width;
        pkt->orig_height = (uint16_t)init_msg.orig_height;
        pkt->model_width = (uint16_t)init_msg.infer_width;
        pkt->model_height = (uint16_t)init_msg.infer_height;
        pkt->seg_width = (uint16_t)init_msg.infer_width;
        pkt->seg_height = (uint16_t)init_msg.infer_height;
        pkt->scale_x = init_msg.orig_width ? (float)init_msg.infer_content_width / (float)init_msg.orig_width : 1.0f;
        pkt->scale_y = init_msg.orig_height ? (float)init_msg.infer_content_height / (float)init_msg.orig_height : 1.0f;
        pkt->pad_top = (float)init_msg.infer_content_y;
        pkt->pad_left = (float)init_msg.infer_content_x;
        pkt->task_type = (uint32_t)cfg.model_type;
        pkt->seg_valid = results.seg_valid ? 1u : 0u;
        snprintf(pkt->detect_ai_id, sizeof(pkt->detect_ai_id), "%s", cfg.detect_ai_id.c_str());
        if (!cfg.disable_frame_bgr_copy) {
            t_frame_copy0 = cfg.profile_cpu ? now_us() : 0u;
            fill_output_packet_frame_bgr(pkt.get(), infer_rgb, init_msg.infer_width, init_msg.infer_height, init_msg.infer_stride);
            if (cfg.profile_cpu) {
                perf_stats.frame_copy_us += now_us() - t_frame_copy0;
            }
        }
        if (results.seg_valid) {
            memcpy(pkt->seg_mask, results.seg_mask, AI_DET_SEG_MASK_BYTES);
        }

        t_stage20 = cfg.profile_cpu ? now_us() : 0u;
        for (int i = 0; i < results.count && pkt->det_count < AI_DET_MAX; ++i) {
            const object_detect_result* d = &results.results[i];
            float x1;
            float y1;
            float x2;
            float y2;
            AiDetection* od;

            if (!cfg.class_filter.empty() && cfg.class_filter.find(d->cls_id) == cfg.class_filter.end()) {
                continue;
            }
            if (d->prop < cfg.primary_conf) {
                continue;
            }

            map_infer_box_to_orig(&init_msg,
                                  (float)d->box.left,
                                  (float)d->box.top,
                                  (float)d->box.right,
                                  (float)d->box.bottom,
                                  &x1, &y1, &x2, &y2);
            if (x2 <= x1 || y2 <= y1) {
                continue;
            }

            od = &pkt->dets[pkt->det_count++];
            od->x1 = x1;
            od->y1 = y1;
            od->x2 = x2;
            od->y2 = y2;
            od->score = d->prop;
            od->class_id = d->cls_id;
            od->tracker_id = d->tracker_id;
            od->keypoint_count = d->keypoint_count;
            for (int kp = 0; kp < d->keypoint_count && kp < AI_DET_POSE_KEYPOINTS; ++kp) {
                float kx1;
                float ky1;
                float kx2;
                float ky2;
                map_infer_box_to_orig(&init_msg,
                                      d->keypoints[kp].x,
                                      d->keypoints[kp].y,
                                      d->keypoints[kp].x,
                                      d->keypoints[kp].y,
                                      &kx1, &ky1, &kx2, &ky2);
                od->keypoints[kp].x = kx1;
                od->keypoints[kp].y = ky1;
                od->keypoints[kp].score = d->keypoints[kp].score;
            }

            const bool debug_stage2 = g_stage2_debug_frames_remaining > 0;
            if (debug_stage2) {
                fprintf(stdout,
                        "[stage2-debug] seq=%llu det=%d primary cls=%d prop=%.6f infer_box=(%d,%d,%d,%d) orig_box=(%.1f,%.1f,%.1f,%.1f) keypoints=%d transform=%s\n",
                        (unsigned long long)seq,
                        i,
                        d->cls_id,
                        d->prop,
                        d->box.left,
                        d->box.top,
                        d->box.right,
                        d->box.bottom,
                        x1,
                        y1,
                        x2,
                        y2,
                        d->keypoint_count,
                        cfg.transform_data.empty() ? "none" : cfg.transform_data.c_str());
            }

            if (cfg.has_model_2) {
                int crop_w = 0;
                int crop_h = 0;
                int stage2_src_w = 0;
                int stage2_src_h = 0;
                int stage2_src_stride = 0;
                const uint8_t* stage2_src_rgb = nullptr;
                bool crop_from_original = false;
                const bool require_original_crop = is_align_plate_transform(cfg.transform_data);
                const float infer_x1 = std::max(0.0f, (float)d->box.left);
                const float infer_y1 = std::max(0.0f, (float)d->box.top);
                const float infer_x2 = std::min((float)init_msg.infer_width, (float)d->box.right);
                const float infer_y2 = std::min((float)init_msg.infer_height, (float)d->box.bottom);
                PlatePoint2f seg_plate_pts_orig[4];
                bool has_seg_plate_pts_orig = false;
                float crop_orig_x1 = x1;
                float crop_orig_y1 = y1;
                float crop_orig_x2 = x2;
                float crop_orig_y2 = y2;
                if (is_align_plate_transform(cfg.transform_data)) {
                    if (d->keypoint_count < 4 && results.seg_valid) {
                        has_seg_plate_pts_orig = extract_plate_points_from_seg_mask(results.seg_mask,
                                                                                    results.seg_width,
                                                                                    results.seg_height,
                                                                                    d->cls_id,
                                                                                    d,
                                                                                    (float)init_msg.infer_content_x,
                                                                                    (float)init_msg.infer_content_y,
                                                                                    pkt->scale_x > 1e-6f ? pkt->scale_x : 1.0f,
                                                                                    pkt->scale_y > 1e-6f ? pkt->scale_y : 1.0f,
                                                                                    (int)init_msg.orig_width,
                                                                                    (int)init_msg.orig_height,
                                                                                    0.0f,
                                                                                    0.0f,
                                                                                    (float)init_msg.orig_width,
                                                                                    (float)init_msg.orig_height,
                                                                                    true,
                                                                                    (int)init_msg.orig_width,
                                                                                    (int)init_msg.orig_height,
                                                                                    seg_plate_pts_orig);
                    }
                    if (has_seg_plate_pts_orig) {
                        crop_orig_x1 = seg_plate_pts_orig[0].x;
                        crop_orig_y1 = seg_plate_pts_orig[0].y;
                        crop_orig_x2 = seg_plate_pts_orig[0].x;
                        crop_orig_y2 = seg_plate_pts_orig[0].y;
                        for (int kp = 1; kp < 4; ++kp) {
                            crop_orig_x1 = std::min(crop_orig_x1, seg_plate_pts_orig[kp].x);
                            crop_orig_y1 = std::min(crop_orig_y1, seg_plate_pts_orig[kp].y);
                            crop_orig_x2 = std::max(crop_orig_x2, seg_plate_pts_orig[kp].x);
                            crop_orig_y2 = std::max(crop_orig_y2, seg_plate_pts_orig[kp].y);
                        }
                    }
                    const float box_w = std::max(1.0f, crop_orig_x2 - crop_orig_x1);
                    const float box_h = std::max(1.0f, crop_orig_y2 - crop_orig_y1);
                    const float pad = std::max(16.0f, 0.4f * std::max(box_w, box_h));
                    crop_orig_x1 = std::max(0.0f, crop_orig_x1 - pad);
                    crop_orig_y1 = std::max(0.0f, crop_orig_y1 - pad);
                    crop_orig_x2 = std::min((float)init_msg.orig_width, crop_orig_x2 + pad);
                    crop_orig_y2 = std::min((float)init_msg.orig_height, crop_orig_y2 + pad);
                }

                crop_rgb_fullres.clear();
                if (sock_fd >= 0 &&
                    request_crop_rgb(sock_fd,
                                     seq,
                                     init_msg.orig_width,
                                     init_msg.orig_height,
                                     &crop_orig_x1,
                                     &crop_orig_y1,
                                     &crop_orig_x2,
                                     &crop_orig_y2,
                                     crop_rgb_fullres,
                                     &crop_w,
                                     &crop_h,
                                     request_id++)) {
                    crop_from_original = true;
                    stage2_src_rgb = crop_rgb_fullres.data();
                    stage2_src_w = crop_w;
                    stage2_src_h = crop_h;
                    stage2_src_stride = crop_w * 3;
                } else if (!require_original_crop) {
                    crop_w = std::max(1, (int)std::ceil(infer_x2 - infer_x1));
                    crop_h = std::max(1, (int)std::ceil(infer_y2 - infer_y1));
                    crop_rgb.resize((size_t)crop_w * crop_h * 3u);
                    if (!crop_resize_rgb_u8c3(infer_rgb,
                                              (int)init_msg.infer_width,
                                              (int)init_msg.infer_height,
                                              (int)init_msg.infer_stride * 3,
                                              infer_x1,
                                              infer_y1,
                                              infer_x2,
                                              infer_y2,
                                              crop_rgb.data(),
                                              crop_w,
                                              crop_h,
                                              crop_w * 3)) {
                        crop_w = 0;
                        crop_h = 0;
                    } else {
                        stage2_src_rgb = crop_rgb.data();
                        stage2_src_w = crop_w;
                        stage2_src_h = crop_h;
                        stage2_src_stride = crop_w * 3;
                    }
                }

                if (debug_stage2) {
                    fprintf(stdout,
                            "[stage2-debug] seq=%llu det=%d crop infer=(%.1f,%.1f,%.1f,%.1f) orig=(%.1f,%.1f,%.1f,%.1f) crop_size=%dx%d crop_from_original=%d\n",
                            (unsigned long long)seq,
                            i,
                            infer_x1,
                            infer_y1,
                            infer_x2,
                            infer_y2,
                            crop_orig_x1,
                            crop_orig_y1,
                            crop_orig_x2,
                            crop_orig_y2,
                            crop_w,
                            crop_h,
                            crop_from_original ? 1 : 0);
                }

                if (require_original_crop && !crop_from_original) {
                    if (debug_stage2) {
                        fprintf(stdout,
                                "[stage2-debug] seq=%llu det=%d stage2 skipped=1 reason=original_crop_required_but_unavailable\n",
                                (unsigned long long)seq,
                                i);
                    }
                    continue;
                }

                if (stage2_src_rgb != nullptr && stage2_src_w > 0 && stage2_src_h > 0) {
                    image_buffer_t stage2_img;
                    bool prepared = false;
                    const char* stage2_prepare_mode = "none";
                    memset(&stage2_img, 0, sizeof(stage2_img));
                    if (is_align_face_transform(cfg.transform_data) && d->keypoint_count >= 5) {
                        FacePoint2f face_pts[5];
                        for (int kp = 0; kp < 5; ++kp) {
                            if (crop_from_original) {
                                face_pts[kp].x = od->keypoints[kp].x - crop_orig_x1;
                                face_pts[kp].y = od->keypoints[kp].y - crop_orig_y1;
                            } else {
                                face_pts[kp].x = d->keypoints[kp].x - (float)d->box.left;
                                face_pts[kp].y = d->keypoints[kp].y - (float)d->box.top;
                            }
                        }
                        prepared = align_face_u8c3(stage2_src_rgb,
                                                   stage2_src_w,
                                                   stage2_src_h,
                                                   stage2_src_stride,
                                                   face_pts,
                                                   stage2_rgb.data(),
                                                   model_ctx_2.model_width,
                                                   model_ctx_2.model_height,
                                                   model_ctx_2.model_width * 3);
                        stage2_prepare_mode = prepared ? "align_face" : "align_face_failed";
                    } else if (is_align_plate_transform(cfg.transform_data)) {
                        PlatePoint2f plate_pts[4];
                        bool has_plate_points = false;
                        if (d->keypoint_count >= 4) {
                            for (int kp = 0; kp < 4; ++kp) {
                                if (crop_from_original) {
                                    const float sx = (crop_orig_x2 - crop_orig_x1) > 1e-6f
                                                         ? (float)stage2_src_w / (crop_orig_x2 - crop_orig_x1)
                                                         : 1.0f;
                                    const float sy = (crop_orig_y2 - crop_orig_y1) > 1e-6f
                                                         ? (float)stage2_src_h / (crop_orig_y2 - crop_orig_y1)
                                                         : 1.0f;
                                    plate_pts[kp].x = (od->keypoints[kp].x - crop_orig_x1) * sx;
                                    plate_pts[kp].y = (od->keypoints[kp].y - crop_orig_y1) * sy;
                                } else {
                                    plate_pts[kp].x = d->keypoints[kp].x - (float)d->box.left;
                                    plate_pts[kp].y = d->keypoints[kp].y - (float)d->box.top;
                                }
                            }
                            has_plate_points = true;
                        } else if (crop_from_original && has_seg_plate_pts_orig) {
                            const float sx = (crop_orig_x2 - crop_orig_x1) > 1e-6f
                                                 ? (float)stage2_src_w / (crop_orig_x2 - crop_orig_x1)
                                                 : 1.0f;
                            const float sy = (crop_orig_y2 - crop_orig_y1) > 1e-6f
                                                 ? (float)stage2_src_h / (crop_orig_y2 - crop_orig_y1)
                                                 : 1.0f;
                            for (int kp = 0; kp < 4; ++kp) {
                                plate_pts[kp].x = (seg_plate_pts_orig[kp].x - crop_orig_x1) * sx;
                                plate_pts[kp].y = (seg_plate_pts_orig[kp].y - crop_orig_y1) * sy;
                            }
                            has_plate_points = true;
                        } else if (results.seg_valid) {
                            has_plate_points = extract_plate_points_from_seg_mask(results.seg_mask,
                                                                                 results.seg_width,
                                                                                 results.seg_height,
                                                                                 d->cls_id,
                                                                                 d,
                                                                                 (float)init_msg.infer_content_x,
                                                                                 (float)init_msg.infer_content_y,
                                                                                 pkt->scale_x > 1e-6f ? pkt->scale_x : 1.0f,
                                                                                 pkt->scale_y > 1e-6f ? pkt->scale_y : 1.0f,
                                                                                 (int)init_msg.orig_width,
                                                                                 (int)init_msg.orig_height,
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
                            prepared = align_plate_letterbox_u8c3(stage2_src_rgb,
                                                                   stage2_src_w,
                                                                   stage2_src_h,
                                                                   stage2_src_stride,
                                                                   plate_pts,
                                                                   stage2_rgb.data(),
                                                                   model_ctx_2.model_width,
                                                                   model_ctx_2.model_height,
                                                                   model_ctx_2.model_width * 3);
                            stage2_prepare_mode = prepared ? "align_plate_letterbox" : "align_plate_failed";
                        } else {
                            stage2_prepare_mode = "align_plate_no_points";
                        }
                    }

                    if (!prepared) {
                        prepared = letterbox_rgb_u8c3(stage2_src_rgb,
                                                      stage2_src_w,
                                                      stage2_src_h,
                                                      stage2_src_stride,
                                                      stage2_rgb.data(),
                                                      model_ctx_2.model_width,
                                                      model_ctx_2.model_height,
                                                      model_ctx_2.model_width * 3);
                        stage2_prepare_mode = prepared ? "letterbox_crop_fallback" : "letterbox_crop_failed";
                    }

                    if (debug_stage2) {
                        fprintf(stdout,
                                "[stage2-debug] seq=%llu det=%d stage2 prepared=%d mode=%s stage2_size=%dx%d secondary_conf=%.3f\n",
                                (unsigned long long)seq,
                                i,
                                prepared ? 1 : 0,
                                stage2_prepare_mode,
                                model_ctx_2.model_width,
                                model_ctx_2.model_height,
                                cfg.secondary_conf);
                    }

                    if (prepared) {
                        if (cfg.model_type_2 == DETECT_AI_MODEL_FACE_RECOGNITION) {
                            swap_rgb_bgr_inplace(stage2_rgb.data(),
                                                 (size_t)model_ctx_2.model_width * (size_t)model_ctx_2.model_height);
                        }
                        stage2_img.width = model_ctx_2.model_width;
                        stage2_img.height = model_ctx_2.model_height;
                        stage2_img.width_stride = model_ctx_2.model_width;
                        stage2_img.height_stride = model_ctx_2.model_height;
                        stage2_img.format = IMAGE_FORMAT_RGB888;
                        stage2_img.size = model_ctx_2.model_width * model_ctx_2.model_height * 3;
                        stage2_img.virt_addr = stage2_rgb.data();
                        stage2_img.fd = -1;

                        od->secondary_task_type = (uint32_t)cfg.model_type_2;
                        od->secondary_model_width = model_ctx_2.model_width;
                        od->secondary_model_height = model_ctx_2.model_height;

                        if (cfg.model_type_2 == DETECT_AI_MODEL_FACE_RECOGNITION) {
                            face_embedding_result_t embedding_result;
                            memset(&embedding_result, 0, sizeof(embedding_result));
                            if (inference_detect_ai_embedding_model(cfg.model_type_2, &model_ctx_2, &stage2_img, &embedding_result) == 0 &&
                                embedding_result.valid) {
                                od->secondary_count = 1;
                                od->embedding_dim = std::min(embedding_result.dim, AI_DET_EMBEDDING_DIM);
                                for (int ei = 0; ei < od->embedding_dim; ++ei) {
                                    od->embedding[ei] = embedding_result.embedding[ei];
                                }
                                if (cfg.debug_face_dump_limit > 0) {
                                    dump_face_debug_artifacts(cfg,
                                                              seq,
                                                              i,
                                                              crop_from_original,
                                                              stage2_src_rgb,
                                                              stage2_src_w,
                                                              stage2_src_h,
                                                              stage2_src_stride,
                                                              stage2_rgb.data(),
                                                              model_ctx_2.model_width,
                                                              model_ctx_2.model_height,
                                                              model_ctx_2.model_width * 3,
                                                              d,
                                                              od);
                                    --cfg.debug_face_dump_limit;
                                }
                            }
                        } else {
                            object_detect_result_list secondary_results;
                            memset(&secondary_results, 0, sizeof(secondary_results));
                            if (inference_detect_ai_model(cfg.model_type_2, &model_ctx_2, &stage2_img, &secondary_results) == 0) {
                                if (debug_stage2) {
                                    fprintf(stdout,
                                            "[stage2-debug] seq=%llu det=%d secondary raw_count=%d\n",
                                            (unsigned long long)seq,
                                            i,
                                            secondary_results.count);
                                }
                                od->secondary_count = secondary_results.count;
                                od->secondary_det_count = std::min(secondary_results.count, AI_DET_SECONDARY_MAX);
                                od->secondary_det_count = 0;
                                for (int sj = 0; sj < secondary_results.count && od->secondary_det_count < AI_DET_SECONDARY_MAX; ++sj) {
                                    if (debug_stage2) {
                                        fprintf(stdout,
                                                "[stage2-debug] seq=%llu det=%d secondary raw[%d] cls=%d prop=%.6f box=(%d,%d,%d,%d)\n",
                                                (unsigned long long)seq,
                                                i,
                                                sj,
                                                secondary_results.results[sj].cls_id,
                                                secondary_results.results[sj].prop,
                                                secondary_results.results[sj].box.left,
                                                secondary_results.results[sj].box.top,
                                                secondary_results.results[sj].box.right,
                                                secondary_results.results[sj].box.bottom);
                                    }
                                    if (secondary_results.results[sj].prop < cfg.secondary_conf) {
                                        continue;
                                    }
                                    od->secondary_dets[od->secondary_det_count].x1 = (float)secondary_results.results[sj].box.left;
                                    od->secondary_dets[od->secondary_det_count].y1 = (float)secondary_results.results[sj].box.top;
                                    od->secondary_dets[od->secondary_det_count].x2 = (float)secondary_results.results[sj].box.right;
                                    od->secondary_dets[od->secondary_det_count].y2 = (float)secondary_results.results[sj].box.bottom;
                                    od->secondary_dets[od->secondary_det_count].score = secondary_results.results[sj].prop;
                                    od->secondary_dets[od->secondary_det_count].class_id = secondary_results.results[sj].cls_id;
                                    od->secondary_dets[od->secondary_det_count].tracker_id = od->tracker_id;
                                    od->secondary_det_count += 1;
                                }
                                od->secondary_count = od->secondary_det_count;
                                if (debug_stage2) {
                                    fprintf(stdout,
                                            "[stage2-debug] seq=%llu det=%d secondary kept_count=%d\n",
                                            (unsigned long long)seq,
                                            i,
                                            od->secondary_det_count);
                                }
                            }
                        }
                    }
                }
            }
            if (debug_stage2) {
                g_stage2_debug_frames_remaining -= 1;
            }
        }
        if (cfg.profile_cpu) {
            perf_stats.stage2_us += now_us() - t_stage20;
        }

        pkt->write_id = ++write_id;
        t_publish0 = cfg.profile_cpu ? now_us() : 0u;
        memcpy(out_pkt, pkt.get(), sizeof(*pkt));
        __sync_synchronize();
        if (cfg.profile_cpu) {
            perf_stats.publish_us += now_us() - t_publish0;
            perf_stats.frames += 1u;
        }

        last_seq = seq;
        stat_frames += 1;
        if (now_ms() - stat_t0 >= 1000u) {
            if (cfg.profile_cpu && perf_stats.frames > 0u) {
                const double frames = (double)perf_stats.frames;
                printf("[cam%d] type=%s fps=%u frame_seq=%llu det=%u cpu_ms/frame infer=%.3f track=%.3f frame_copy=%.3f stage2=%.3f publish=%.3f\n",
                       cfg.cam_id,
                       detect_ai_model_type_name(cfg.model_type),
                       stat_frames,
                       (unsigned long long)seq,
                       pkt->det_count,
                       (double)perf_stats.inference_us / 1000.0 / frames,
                       (double)perf_stats.tracking_us / 1000.0 / frames,
                       (double)perf_stats.frame_copy_us / 1000.0 / frames,
                       (double)perf_stats.stage2_us / 1000.0 / frames,
                       (double)perf_stats.publish_us / 1000.0 / frames);
                perf_stats = PerfStats{};
            } else {
                printf("[cam%d] type=%s fps=%u frame_seq=%llu det=%u\n",
                       cfg.cam_id,
                       detect_ai_model_type_name(cfg.model_type),
                       stat_frames,
                       (unsigned long long)seq,
                       pkt->det_count);
            }
            stat_t0 = now_ms();
            stat_frames = 0;
        }
    }

    if (cfg.has_model_2) {
        release_detect_ai_model(cfg.model_type_2, &model_ctx_2);
    }
    release_detect_ai_model(cfg.model_type, &model_ctx);
    deinit_post_process();
    if (out_pkt && out_pkt != MAP_FAILED) {
        munmap(out_pkt, out_size);
    }
    if (out_fd >= 0) {
        close(out_fd);
    }
    for (uint32_t i = 0; i < init_msg.infer_slot_count; ++i) {
        if (slots[i].map && slots[i].map != MAP_FAILED) {
            munmap(slots[i].map, init_msg.infer_slot_bytes);
        }
        if (slots[i].fd >= 0) {
            close(slots[i].fd);
        }
    }
    if (shared && shared != MAP_FAILED) {
        munmap(shared, sizeof(*shared));
    }
    if (shm_fd >= 0) {
        close(shm_fd);
    }
    if (sock_fd >= 0) {
        close(sock_fd);
    }
    return 0;
}
