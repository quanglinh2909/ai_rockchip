#define _GNU_SOURCE

#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/error.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_drm.h>
#include <libavutil/pixfmt.h>
#include <linux/dma-heap.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include <time.h>

#include <drm/drm_fourcc.h>
#include <rga/im2d.h>

#include "camera_db.h"
#include "producer_service.h"
#include "rk_rgb_ipc.h"
#include "camera_status.h"

typedef struct {
    const char *uri;
    const char *config_path;
    const char *socket_path;
    const char *shm_name;
    const char *socket_prefix;
    const char *shm_prefix;
    const char *status_path;
    const char *camera_name;
    atomic_bool *stop_requested;
    uint32_t out_width;
    uint32_t out_height;
    uint32_t slot_count;
    int camera_id;
    char socket_path_storage[128];
    char shm_name_storage[RK_RGB_IPC_SHM_NAME_LEN];
} app_config_t;

typedef struct {
    int fd;
} frame_slot_t;

typedef struct {
    int listen_fd;
    int client_fd;
    bool init_sent;
    int shm_fd;
    int dma_heap_fd;
    frame_slot_t infer_slots[RK_RGB_IPC_MAX_SLOTS];
    frame_slot_t orig_slots[RK_RGB_IPC_MAX_SLOTS];
    rk_rgb_shared_state_t *shared;
} ipc_context_t;

typedef struct {
    AVFormatContext *fmt;
    AVCodecContext *codec;
    AVBufferRef *hw_device;
    int video_stream_index;
} decode_context_t;

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t display_width;
    uint32_t display_height;
    uint32_t stride;
    uint32_t height_stride;
    uint32_t pixel_format;
    uint32_t bytes;
} image_spec_t;

static volatile sig_atomic_t g_running = 1;
static pthread_mutex_t g_rga_mutex = PTHREAD_MUTEX_INITIALIZER;
static const uint32_t RK_MIN_CROP_SIZE = 64u;
static const uint32_t RK_SAFE_YUV_CROP_ALIGNMENT = 16u;
static const uint32_t RK_SAFE_YUV_RGB_PATCH_MIN = 128u;
static pthread_mutex_t g_status_mutex = PTHREAD_MUTEX_INITIALIZER;

static void compute_letterbox_layout(uint32_t src_width,
                                     uint32_t src_height,
                                     uint32_t dst_width,
                                     uint32_t dst_height,
                                     im_rect *dst_rect);
static int clear_dma_buf_black(int fd, size_t bytes);

static void on_signal(int signum) {
    (void)signum;
    g_running = 0;
}

static bool worker_should_run(const app_config_t *cfg) {
    if (!g_running) {
        return false;
    }
    if (cfg && cfg->stop_requested && atomic_load_explicit(cfg->stop_requested, memory_order_acquire)) {
        return false;
    }
    return true;
}

static int ffmpeg_interrupt_cb(void *opaque) {
    atomic_bool *stop_requested = (atomic_bool *)opaque;
    if (!g_running) {
        return 1;
    }
    if (stop_requested && atomic_load_explicit(stop_requested, memory_order_acquire)) {
        return 1;
    }
    return 0;
}

static void log_errno(const char *context) {
    fprintf(stderr, "%s: %s\n", context, strerror(errno));
}

static void log_ffmpeg_error(const char *context, int errnum) {
    char buffer[AV_ERROR_MAX_STRING_SIZE];
    av_strerror(errnum, buffer, sizeof(buffer));
    fprintf(stderr, "%s: %s\n", context, buffer);
}

static int64_t now_epoch_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (int64_t)ts.tv_sec * 1000ll + (int64_t)(ts.tv_nsec / 1000000ll);
}

static void update_camera_status(const app_config_t *cfg,
                                 const char *state,
                                 int connected,
                                 uint32_t reconnect_attempts,
                                 uint64_t produced_frames,
                                 const char *last_error) {
    camera_runtime_status_t status;
    char err[256];

    if (!cfg->status_path || cfg->camera_id <= 0) {
        return;
    }

    memset(&status, 0, sizeof(status));
    status.id = cfg->camera_id;
    status.name = cfg->camera_name ? cfg->camera_name : "";
    status.uri = cfg->uri ? cfg->uri : "";
    status.state = state ? state : "unknown";
    status.connected = connected;
    status.reconnect_attempts = reconnect_attempts;
    status.produced_frames = produced_frames;
    status.last_error = last_error ? last_error : "";
    status.updated_at_epoch_ms = now_epoch_ms();

    pthread_mutex_lock(&g_status_mutex);
    if (camera_status_upsert(cfg->status_path, &status, err, sizeof(err)) < 0) {
        fprintf(stderr, "camera %d: failed to write runtime state into cameras db: %s\n", cfg->camera_id, err);
    }
    pthread_mutex_unlock(&g_status_mutex);
}

static void derive_paths_for_camera(app_config_t *cfg) {
    snprintf(cfg->socket_path_storage, sizeof(cfg->socket_path_storage), "%s_%d.sock", cfg->socket_prefix, cfg->camera_id);
    snprintf(cfg->shm_name_storage, sizeof(cfg->shm_name_storage), "%s_%d", cfg->shm_prefix, cfg->camera_id);
    cfg->socket_path = cfg->socket_path_storage;
    cfg->shm_name = cfg->shm_name_storage;
}

static uint32_t align_up_u32(uint32_t value, uint32_t alignment) {
    return (value + alignment - 1u) / alignment * alignment;
}

static uint32_t align_down_u32(uint32_t value, uint32_t alignment) {
    if (alignment == 0u) {
        return value;
    }
    return value / alignment * alignment;
}

static bool choose_aligned_crop_origin(uint32_t min_origin,
                                       uint32_t max_origin,
                                       uint32_t preferred_origin,
                                       uint32_t alignment,
                                       uint32_t *origin) {
    uint32_t candidate;

    if (!origin || min_origin > max_origin) {
        return false;
    }
    if (alignment == 0u) {
        candidate = preferred_origin;
        if (candidate < min_origin) {
            candidate = min_origin;
        } else if (candidate > max_origin) {
            candidate = max_origin;
        }
        *origin = candidate;
        return true;
    }

    candidate = align_down_u32(preferred_origin, alignment);
    if (candidate >= min_origin && candidate <= max_origin) {
        *origin = candidate;
        return true;
    }

    candidate = align_down_u32(max_origin, alignment);
    if (candidate >= min_origin && candidate <= max_origin) {
        *origin = candidate;
        return true;
    }

    candidate = align_up_u32(min_origin, alignment);
    if (candidate >= min_origin && candidate <= max_origin) {
        *origin = candidate;
        return true;
    }

    return false;
}

static bool normalize_yuv_crop_for_rga(uint32_t frame_width,
                                       uint32_t frame_height,
                                       uint32_t *crop_x,
                                       uint32_t *crop_y,
                                       uint32_t *crop_w,
                                       uint32_t *crop_h) {
    uint32_t left;
    uint32_t top;
    uint32_t right;
    uint32_t bottom;
    uint32_t target_w;
    uint32_t target_h;

    if (!crop_x || !crop_y || !crop_w || !crop_h) {
        return false;
    }
    if (*crop_w == 0u || *crop_h == 0u || frame_width == 0u || frame_height == 0u) {
        return false;
    }

    left = *crop_x;
    top = *crop_y;
    right = left + *crop_w;
    bottom = top + *crop_h;

    left = align_down_u32(left, RK_SAFE_YUV_CROP_ALIGNMENT);
    top = align_down_u32(top, RK_SAFE_YUV_CROP_ALIGNMENT);
    right = align_up_u32(right, RK_SAFE_YUV_CROP_ALIGNMENT);
    bottom = align_up_u32(bottom, RK_SAFE_YUV_CROP_ALIGNMENT);

    if (right > frame_width) {
        right = align_down_u32(frame_width, RK_SAFE_YUV_CROP_ALIGNMENT);
    }
    if (bottom > frame_height) {
        bottom = align_down_u32(frame_height, RK_SAFE_YUV_CROP_ALIGNMENT);
    }
    if (right <= left || bottom <= top) {
        return false;
    }

    target_w = align_up_u32(right - left, RK_SAFE_YUV_CROP_ALIGNMENT);
    target_h = align_up_u32(bottom - top, RK_SAFE_YUV_CROP_ALIGNMENT);

    if (target_w > frame_width) {
        target_w = align_down_u32(frame_width, RK_SAFE_YUV_CROP_ALIGNMENT);
    }
    if (target_h > frame_height) {
        target_h = align_down_u32(frame_height, RK_SAFE_YUV_CROP_ALIGNMENT);
    }
    if (target_w < RK_MIN_CROP_SIZE || target_h < RK_MIN_CROP_SIZE) {
        return false;
    }

    if (left + target_w > frame_width) {
        left = frame_width - target_w;
    }
    if (top + target_h > frame_height) {
        top = frame_height - target_h;
    }

    left = align_down_u32(left, RK_SAFE_YUV_CROP_ALIGNMENT);
    top = align_down_u32(top, RK_SAFE_YUV_CROP_ALIGNMENT);

    right = left + target_w;
    bottom = top + target_h;
    if (right > frame_width) {
        right = align_down_u32(frame_width, RK_SAFE_YUV_CROP_ALIGNMENT);
        left = right - target_w;
    }
    if (bottom > frame_height) {
        bottom = align_down_u32(frame_height, RK_SAFE_YUV_CROP_ALIGNMENT);
        top = bottom - target_h;
    }

    if (right <= left || bottom <= top) {
        return false;
    }
    if ((right - left) < RK_MIN_CROP_SIZE || (bottom - top) < RK_MIN_CROP_SIZE) {
        return false;
    }

    *crop_x = left;
    *crop_y = top;
    *crop_w = right - left;
    *crop_h = bottom - top;
    return true;
}

static bool expand_crop_to_min_patch(uint32_t frame_width,
                                     uint32_t frame_height,
                                     uint32_t req_x,
                                     uint32_t req_y,
                                     uint32_t req_w,
                                     uint32_t req_h,
                                     uint32_t min_w,
                                     uint32_t min_h,
                                     uint32_t *crop_x,
                                     uint32_t *crop_y,
                                     uint32_t *crop_w,
                                     uint32_t *crop_h) {
    uint32_t target_w;
    uint32_t target_h;
    uint32_t req_right;
    uint32_t req_bottom;
    uint32_t min_left;
    uint32_t max_left;
    uint32_t min_top;
    uint32_t max_top;
    uint32_t req_center_x;
    uint32_t req_center_y;
    uint32_t left;
    uint32_t top;
    uint32_t try_w;
    uint32_t try_h;

    if (!crop_x || !crop_y || !crop_w || !crop_h || req_w == 0u || req_h == 0u) {
        return false;
    }

    target_w = align_up_u32(req_w > min_w ? req_w : min_w, RK_SAFE_YUV_CROP_ALIGNMENT);
    target_h = align_up_u32(req_h > min_h ? req_h : min_h, RK_SAFE_YUV_CROP_ALIGNMENT);
    if (target_w > frame_width || target_h > frame_height) {
        return false;
    }

    req_right = req_x + req_w;
    req_bottom = req_y + req_h;
    req_center_x = req_x + req_w / 2u;
    req_center_y = req_y + req_h / 2u;

    for (try_w = target_w; try_w <= frame_width; try_w += RK_SAFE_YUV_CROP_ALIGNMENT) {
        min_left = (req_right > try_w) ? (req_right - try_w) : 0u;
        max_left = (req_x <= frame_width - try_w) ? req_x : (frame_width - try_w);
        if (min_left > max_left) {
            continue;
        }

        left = (req_center_x > try_w / 2u) ? (req_center_x - try_w / 2u) : 0u;
        if (left < min_left) {
            left = min_left;
        } else if (left > max_left) {
            left = max_left;
        }
        if (!choose_aligned_crop_origin(min_left,
                                        max_left,
                                        left,
                                        RK_SAFE_YUV_CROP_ALIGNMENT,
                                        &left)) {
            continue;
        }

        for (try_h = target_h; try_h <= frame_height; try_h += RK_SAFE_YUV_CROP_ALIGNMENT) {
            min_top = (req_bottom > try_h) ? (req_bottom - try_h) : 0u;
            max_top = (req_y <= frame_height - try_h) ? req_y : (frame_height - try_h);
            if (min_top > max_top) {
                continue;
            }

            top = (req_center_y > try_h / 2u) ? (req_center_y - try_h / 2u) : 0u;
            if (top < min_top) {
                top = min_top;
            } else if (top > max_top) {
                top = max_top;
            }
            if (!choose_aligned_crop_origin(min_top,
                                            max_top,
                                            top,
                                            RK_SAFE_YUV_CROP_ALIGNMENT,
                                            &top)) {
                continue;
            }

            *crop_x = left;
            *crop_y = top;
            *crop_w = try_w;
            *crop_h = try_h;
            return true;
        }
    }

    return false;
}

static int copy_rgb_roi(int src_fd,
                        uint32_t src_stride,
                        uint32_t src_height_stride,
                        uint32_t roi_x,
                        uint32_t roi_y,
                        uint32_t roi_w,
                        uint32_t roi_h,
                        int dst_fd,
                        uint32_t dst_stride,
                        uint32_t dst_height_stride) {
    uint8_t *src_map;
    uint8_t *dst_map;
    uint32_t row;
    size_t src_bytes = (size_t)src_stride * (size_t)src_height_stride * 3u;
    size_t dst_bytes = (size_t)dst_stride * (size_t)dst_height_stride * 3u;

    src_map = mmap(NULL, src_bytes, PROT_READ, MAP_SHARED, src_fd, 0);
    if (src_map == MAP_FAILED) {
        return -1;
    }
    dst_map = mmap(NULL, dst_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, dst_fd, 0);
    if (dst_map == MAP_FAILED) {
        munmap(src_map, src_bytes);
        return -1;
    }

    for (row = 0; row < roi_h; ++row) {
        const uint8_t *src_row = src_map + (((size_t)(roi_y + row) * src_stride + roi_x) * 3u);
        uint8_t *dst_row = dst_map + ((size_t)row * dst_stride * 3u);
        memcpy(dst_row, src_row, (size_t)roi_w * 3u);
    }

    munmap(dst_map, dst_bytes);
    munmap(src_map, src_bytes);
    return 0;
}

static int choose_dma_heap_device(void) {
    static const char *candidates[] = {
        "/dev/dma_heap/system-uncached",
        "/dev/dma_heap/system",
        "/dev/dma_heap/linux,cma",
        "/dev/dma_heap/default_cma_region",
    };
    size_t i;
    for (i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
        int fd = open(candidates[i], O_RDWR | O_CLOEXEC);
        if (fd >= 0) {
            fprintf(stdout, "Using dma-heap device %s\n", candidates[i]);
            return fd;
        }
    }
    return -1;
}

static int dma_heap_alloc_fd(int heap_fd, size_t bytes) {
    struct dma_heap_allocation_data data;
    memset(&data, 0, sizeof(data));
    data.len = bytes;
    data.fd_flags = O_RDWR | O_CLOEXEC;
    if (ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &data) < 0) {
        return -1;
    }
    return (int)data.fd;
}

static int create_shared_state(const app_config_t *cfg,
                               const image_spec_t *infer_spec,
                               const image_spec_t *orig_spec,
                               ipc_context_t *ipc) {
    size_t state_size = sizeof(*ipc->shared);
    ipc->shm_fd = shm_open(cfg->shm_name, O_CREAT | O_RDWR | O_TRUNC, 0666);
    if (ipc->shm_fd < 0) {
        log_errno("shm_open");
        return -1;
    }
    if (ftruncate(ipc->shm_fd, (off_t)state_size) < 0) {
        log_errno("ftruncate");
        return -1;
    }
    ipc->shared = mmap(NULL, state_size, PROT_READ | PROT_WRITE, MAP_SHARED, ipc->shm_fd, 0);
    if (ipc->shared == MAP_FAILED) {
        ipc->shared = NULL;
        log_errno("mmap shared state");
        return -1;
    }

    memset(ipc->shared, 0, state_size);
    snprintf(ipc->shared->magic, sizeof(ipc->shared->magic), "%s", RK_RGB_IPC_MAGIC);
    ipc->shared->version = RK_RGB_IPC_VERSION;
    ipc->shared->infer_width = infer_spec->width;
    ipc->shared->infer_height = infer_spec->height;
    ipc->shared->infer_stride = infer_spec->stride;
    ipc->shared->infer_pixel_format = infer_spec->pixel_format;
    ipc->shared->infer_slot_count = cfg->slot_count;
    ipc->shared->infer_slot_bytes = infer_spec->bytes;
    {
        im_rect infer_content;
        compute_letterbox_layout(orig_spec->display_width, orig_spec->display_height,
                                 infer_spec->width, infer_spec->height, &infer_content);
        ipc->shared->infer_content_x = (uint32_t)infer_content.x;
        ipc->shared->infer_content_y = (uint32_t)infer_content.y;
        ipc->shared->infer_content_width = (uint32_t)infer_content.width;
        ipc->shared->infer_content_height = (uint32_t)infer_content.height;
    }
    ipc->shared->orig_width = orig_spec->width;
    ipc->shared->orig_height = orig_spec->height;
    ipc->shared->orig_stride = orig_spec->stride;
    ipc->shared->orig_height_stride = orig_spec->height_stride;
    ipc->shared->orig_pixel_format = orig_spec->pixel_format;
    ipc->shared->orig_slot_count = cfg->slot_count;
    ipc->shared->orig_slot_bytes = orig_spec->bytes;
    atomic_store(&ipc->shared->latest_slot, 0u);
    atomic_store(&ipc->shared->produced_frames, 0u);
    return 0;
}

static int create_slot_pool(const app_config_t *cfg,
                            const image_spec_t *infer_spec,
                            const image_spec_t *orig_spec,
                            ipc_context_t *ipc) {
    uint32_t i;
    ipc->dma_heap_fd = choose_dma_heap_device();
    if (ipc->dma_heap_fd < 0) {
        log_errno("open dma_heap");
        return -1;
    }
    for (i = 0; i < cfg->slot_count; ++i) {
        int fd = dma_heap_alloc_fd(ipc->dma_heap_fd, infer_spec->bytes);
        if (fd < 0) {
            log_errno("DMA_HEAP_IOCTL_ALLOC");
            return -1;
        }
        if (clear_dma_buf_black(fd, infer_spec->bytes) < 0) {
            close(fd);
            return -1;
        }
        ipc->infer_slots[i].fd = fd;
    }
    for (i = 0; i < cfg->slot_count; ++i) {
        int fd = dma_heap_alloc_fd(ipc->dma_heap_fd, orig_spec->bytes);
        if (fd < 0) {
            log_errno("DMA_HEAP_IOCTL_ALLOC");
            return -1;
        }
        ipc->orig_slots[i].fd = fd;
    }
    return 0;
}

static int create_server_socket(const char *socket_path) {
    struct sockaddr_un addr;
    int fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (fd < 0) {
        log_errno("socket");
        return -1;
    }
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", socket_path);
    unlink(socket_path);
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        log_errno("bind");
        close(fd);
        return -1;
    }
    if (listen(fd, 4) < 0) {
        log_errno("listen");
        close(fd);
        return -1;
    }
    return fd;
}

static int accept_client_if_needed(ipc_context_t *ipc) {
    if (ipc->client_fd >= 0) {
        return 0;
    }
    ipc->client_fd = accept4(ipc->listen_fd, NULL, NULL, SOCK_CLOEXEC | SOCK_NONBLOCK);
    if (ipc->client_fd < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            return 0;
        }
        log_errno("accept4");
        return -1;
    }
    ipc->init_sent = false;
    fprintf(stdout, "Consumer connected\n");
    return 0;
}

static void close_client(ipc_context_t *ipc) {
    if (ipc->client_fd >= 0) {
        close(ipc->client_fd);
        ipc->client_fd = -1;
    }
    ipc->init_sent = false;
}

static int send_init_message(const app_config_t *cfg, ipc_context_t *ipc) {
    struct msghdr msg;
    struct iovec iov;
    rk_rgb_init_msg_t init_msg;
    char cmsg_buffer[CMSG_SPACE(sizeof(int) * RK_RGB_IPC_MAX_SLOTS)];
    struct cmsghdr *cmsg;
    if (ipc->client_fd < 0) {
        return 0;
    }
    if (ipc->init_sent) {
        return 0;
    }

    memset(&init_msg, 0, sizeof(init_msg));
    snprintf(init_msg.magic, sizeof(init_msg.magic), "%s", RK_RGB_IPC_MAGIC);
    init_msg.version = RK_RGB_IPC_VERSION;
    init_msg.infer_width = ipc->shared->infer_width;
    init_msg.infer_height = ipc->shared->infer_height;
    init_msg.infer_stride = ipc->shared->infer_stride;
    init_msg.infer_pixel_format = ipc->shared->infer_pixel_format;
    init_msg.infer_slot_count = cfg->slot_count;
    init_msg.infer_slot_bytes = ipc->shared->infer_slot_bytes;
    init_msg.infer_content_x = ipc->shared->infer_content_x;
    init_msg.infer_content_y = ipc->shared->infer_content_y;
    init_msg.infer_content_width = ipc->shared->infer_content_width;
    init_msg.infer_content_height = ipc->shared->infer_content_height;
    init_msg.orig_width = ipc->shared->orig_width;
    init_msg.orig_height = ipc->shared->orig_height;
    init_msg.orig_stride = ipc->shared->orig_stride;
    init_msg.orig_height_stride = ipc->shared->orig_height_stride;
    init_msg.orig_pixel_format = ipc->shared->orig_pixel_format;
    init_msg.orig_slot_count = cfg->slot_count;
    init_msg.orig_slot_bytes = ipc->shared->orig_slot_bytes;
    snprintf(init_msg.shm_name, sizeof(init_msg.shm_name), "%s", cfg->shm_name);

    memset(&msg, 0, sizeof(msg));
    memset(cmsg_buffer, 0, sizeof(cmsg_buffer));
    iov.iov_base = &init_msg;
    iov.iov_len = sizeof(init_msg);
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buffer;
    msg.msg_controllen = CMSG_SPACE((unsigned int)(cfg->slot_count * sizeof(int)));

    cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN((unsigned int)(cfg->slot_count * sizeof(int)));

    {
        int *fds = (int *)CMSG_DATA(cmsg);
        uint32_t i;
        for (i = 0; i < cfg->slot_count; ++i) {
            fds[i] = ipc->infer_slots[i].fd;
        }
    }

    if (sendmsg(ipc->client_fd, &msg, 0) < 0) {
        log_errno("sendmsg");
        close_client(ipc);
        return -1;
    }

    fprintf(stdout, "Published %u RGB dma-buf slots\n", cfg->slot_count);
    ipc->init_sent = true;
    return 0;
}

static enum AVPixelFormat pick_hw_format(AVCodecContext *ctx, const enum AVPixelFormat *pix_fmts) {
    const enum AVPixelFormat *fmt;
    (void)ctx;
    for (fmt = pix_fmts; *fmt != AV_PIX_FMT_NONE; ++fmt) {
        if (*fmt == AV_PIX_FMT_DRM_PRIME) {
            return *fmt;
        }
    }
    return pix_fmts[0];
}

static const char *decoder_name_from_codec(enum AVCodecID codec_id) {
    switch (codec_id) {
        case AV_CODEC_ID_H264:
            return "h264_rkmpp";
        case AV_CODEC_ID_HEVC:
            return "hevc_rkmpp";
        case AV_CODEC_ID_MJPEG:
            return "mjpeg_rkmpp";
        case AV_CODEC_ID_MPEG4:
            return "mpeg4_rkmpp";
        case AV_CODEC_ID_VP8:
            return "vp8_rkmpp";
        case AV_CODEC_ID_VP9:
            return "vp9_rkmpp";
        case AV_CODEC_ID_AV1:
            return "av1_rkmpp";
        default:
            return NULL;
    }
}

static int open_decoder(const app_config_t *cfg, decode_context_t *decode) {
    int err;
    AVStream *stream;
    const char *decoder_name;
    const AVCodec *codec;
    AVDictionary *options = NULL;

    memset(decode, 0, sizeof(*decode));
    decode->video_stream_index = -1;

    decode->fmt = avformat_alloc_context();
    if (!decode->fmt) {
        fprintf(stderr, "avformat_alloc_context failed\n");
        return -1;
    }
    decode->fmt->interrupt_callback.callback = ffmpeg_interrupt_cb;
    decode->fmt->interrupt_callback.opaque = cfg->stop_requested;

    av_dict_set(&options, "rtsp_transport", "tcp", 0);
    av_dict_set(&options, "rw_timeout", "3000000", 0);
    av_dict_set(&options, "stimeout", "3000000", 0);

    err = avformat_open_input(&decode->fmt, cfg->uri, NULL, &options);
    av_dict_free(&options);
    if (err < 0) {
        log_ffmpeg_error("avformat_open_input", err);
        return -1;
    }
    err = avformat_find_stream_info(decode->fmt, NULL);
    if (err < 0) {
        log_ffmpeg_error("avformat_find_stream_info", err);
        return -1;
    }
    err = av_find_best_stream(decode->fmt, AVMEDIA_TYPE_VIDEO, -1, -1, NULL, 0);
    if (err < 0) {
        log_ffmpeg_error("av_find_best_stream", err);
        return -1;
    }
    decode->video_stream_index = err;
    stream = decode->fmt->streams[decode->video_stream_index];
    decoder_name = decoder_name_from_codec(stream->codecpar->codec_id);
    if (!decoder_name) {
        fprintf(stderr, "Unsupported codec id %d\n", stream->codecpar->codec_id);
        return -1;
    }
    codec = avcodec_find_decoder_by_name(decoder_name);
    if (!codec) {
        fprintf(stderr, "Unable to find decoder %s\n", decoder_name);
        return -1;
    }

    decode->codec = avcodec_alloc_context3(codec);
    if (!decode->codec) {
        fprintf(stderr, "avcodec_alloc_context3 failed\n");
        return -1;
    }
    err = avcodec_parameters_to_context(decode->codec, stream->codecpar);
    if (err < 0) {
        log_ffmpeg_error("avcodec_parameters_to_context", err);
        return -1;
    }

    decode->codec->get_format = pick_hw_format;
    decode->codec->thread_count = 1;
    decode->codec->pkt_timebase = stream->time_base;

    err = avcodec_open2(decode->codec, codec, NULL);
    if (err < 0) {
        log_ffmpeg_error("avcodec_open2", err);
        return -1;
    }
    fprintf(stdout, "Opened %s for %s\n", decoder_name, cfg->uri);
    return 0;
}

static int drm_to_rga_format(uint32_t drm_format) {
    switch (drm_format) {
        case DRM_FORMAT_NV12:
            return RK_FORMAT_YCbCr_420_SP;
        case DRM_FORMAT_NV21:
            return RK_FORMAT_YCrCb_420_SP;
        case DRM_FORMAT_RGB888:
            return RK_FORMAT_RGB_888;
        case DRM_FORMAT_BGR888:
            return RK_FORMAT_BGR_888;
        default:
            return 0;
    }
}

static int64_t frame_pts_us(const AVFrame *frame, AVRational time_base) {
    if (frame->best_effort_timestamp == AV_NOPTS_VALUE) {
        return -1;
    }
    return av_rescale_q(frame->best_effort_timestamp, time_base, (AVRational){1, 1000000});
}

static void compute_display_dimensions(uint32_t coded_width,
                                       uint32_t coded_height,
                                       AVRational sample_aspect_ratio,
                                       uint32_t *display_width,
                                       uint32_t *display_height) {
    uint64_t scaled_width;

    *display_width = coded_width;
    *display_height = coded_height;
    if (coded_width == 0u || coded_height == 0u) {
        return;
    }
    if (sample_aspect_ratio.num <= 0 || sample_aspect_ratio.den <= 0) {
        return;
    }
    if (sample_aspect_ratio.num == sample_aspect_ratio.den) {
        return;
    }

    scaled_width = ((uint64_t)coded_width * (uint64_t)sample_aspect_ratio.num +
                    (uint64_t)sample_aspect_ratio.den / 2u) /
                   (uint64_t)sample_aspect_ratio.den;
    if (scaled_width == 0u) {
        scaled_width = 1u;
    }
    if (scaled_width > UINT32_MAX) {
        scaled_width = UINT32_MAX;
    }
    *display_width = (uint32_t)scaled_width;
}

static image_spec_t make_infer_spec(const app_config_t *cfg) {
    image_spec_t spec;
    memset(&spec, 0, sizeof(spec));
    spec.width = cfg->out_width;
    spec.height = cfg->out_height;
    spec.display_width = cfg->out_width;
    spec.display_height = cfg->out_height;
    spec.stride = align_up_u32(cfg->out_width, 16u);
    spec.height_stride = cfg->out_height;
    spec.pixel_format = RK_FORMAT_RGB_888;
    spec.bytes = spec.stride * spec.height * 3u;
    return spec;
}

static image_spec_t make_orig_spec(const decode_context_t *decode) {
    image_spec_t spec;
    AVRational sar = (AVRational){1, 1};
    memset(&spec, 0, sizeof(spec));
    spec.width = (uint32_t)decode->codec->width;
    spec.height = (uint32_t)decode->codec->height;
    if (decode->codec->sample_aspect_ratio.num > 0 && decode->codec->sample_aspect_ratio.den > 0) {
        sar = decode->codec->sample_aspect_ratio;
    } else if (decode->fmt &&
               decode->video_stream_index >= 0 &&
               decode->fmt->streams[decode->video_stream_index]->sample_aspect_ratio.num > 0 &&
               decode->fmt->streams[decode->video_stream_index]->sample_aspect_ratio.den > 0) {
        sar = decode->fmt->streams[decode->video_stream_index]->sample_aspect_ratio;
    }
    compute_display_dimensions(spec.width, spec.height, sar, &spec.display_width, &spec.display_height);
    spec.stride = align_up_u32(spec.width, 16u);
    spec.height_stride = align_up_u32(spec.height, 16u);
    spec.pixel_format = RK_FORMAT_YCbCr_420_SP;
    spec.bytes = spec.stride * spec.height_stride * 3u / 2u;
    return spec;
}

static void compute_letterbox_layout(uint32_t src_width,
                                     uint32_t src_height,
                                     uint32_t dst_width,
                                     uint32_t dst_height,
                                     im_rect *dst_rect) {
    uint32_t scaled_width;
    uint32_t scaled_height;

    memset(dst_rect, 0, sizeof(*dst_rect));
    if (src_width == 0u || src_height == 0u || dst_width == 0u || dst_height == 0u) {
        return;
    }

    if ((uint64_t)src_width * dst_height >= (uint64_t)src_height * dst_width) {
        scaled_width = dst_width;
        scaled_height = (uint32_t)(((uint64_t)src_height * dst_width) / src_width);
    } else {
        scaled_height = dst_height;
        scaled_width = (uint32_t)(((uint64_t)src_width * dst_height) / src_height);
    }

    if (scaled_width == 0u) {
        scaled_width = 1u;
    }
    if (scaled_height == 0u) {
        scaled_height = 1u;
    }

    dst_rect->x = (int)((dst_width - scaled_width) / 2u);
    dst_rect->y = (int)((dst_height - scaled_height) / 2u);
    dst_rect->width = (int)scaled_width;
    dst_rect->height = (int)scaled_height;
}

static int send_response_with_fd(ipc_context_t *ipc,
                                 const rk_rgb_resp_msg_t *resp,
                                 int response_fd) {
    struct msghdr msg;
    struct iovec iov;
    char cmsg_buffer[CMSG_SPACE(sizeof(int))];

    if (ipc->client_fd < 0) {
        if (response_fd >= 0) {
            close(response_fd);
        }
        return -1;
    }

    memset(&msg, 0, sizeof(msg));
    iov.iov_base = (void *)resp;
    iov.iov_len = sizeof(*resp);
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;

    if (response_fd >= 0) {
        struct cmsghdr *cmsg;
        memset(cmsg_buffer, 0, sizeof(cmsg_buffer));
        msg.msg_control = cmsg_buffer;
        msg.msg_controllen = sizeof(cmsg_buffer);
        cmsg = CMSG_FIRSTHDR(&msg);
        cmsg->cmsg_level = SOL_SOCKET;
        cmsg->cmsg_type = SCM_RIGHTS;
        cmsg->cmsg_len = CMSG_LEN(sizeof(int));
        memcpy(CMSG_DATA(cmsg), &response_fd, sizeof(int));
    }

    if (sendmsg(ipc->client_fd, &msg, 0) < 0) {
        log_errno("sendmsg response");
        close_client(ipc);
        if (response_fd >= 0) {
            close(response_fd);
        }
        return -1;
    }

    if (response_fd >= 0) {
        close(response_fd);
    }
    return 0;
}

static void fill_failed_response(const rk_rgb_cmd_msg_t *cmd,
                                 uint64_t seq,
                                 rk_rgb_resp_msg_t *resp,
                                 int status) {
    memset(resp, 0, sizeof(*resp));
    snprintf(resp->magic, sizeof(resp->magic), "%s", RK_RGB_IPC_MAGIC);
    resp->version = RK_RGB_IPC_VERSION;
    resp->type = RK_RGB_RESP_RGB_IMAGE;
    resp->request_id = cmd->request_id;
    resp->status = status;
    resp->seq = seq;
}

static int clear_dma_buf_black(int fd, size_t bytes) {
    void *map;

    map = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        log_errno("mmap infer slot");
        return -1;
    }
    memset(map, 0, bytes);
    if (munmap(map, bytes) < 0) {
        log_errno("munmap infer slot");
        return -1;
    }
    return 0;
}

static int process_one_frame(const app_config_t *cfg,
                             ipc_context_t *ipc,
                             decode_context_t *decode,
                             const image_spec_t *infer_spec,
                             const image_spec_t *orig_spec,
                             AVFrame *frame) {
    const AVDRMFrameDescriptor *desc;
    const AVDRMLayerDescriptor *layer;
    int src_fd;
    int src_format;
    int src_stride_pixels;
    int src_height_stride;
    int infer_fd;
    int orig_fd;
    rga_buffer_t src_buffer;
    rga_buffer_t infer_buffer;
    rga_buffer_t orig_buffer;
    im_rect src_rect;
    im_rect infer_rect;
    im_rect orig_rect;
    im_rect empty_rect;
    IM_STATUS status;
    uint64_t next_seq;
    uint32_t slot;
    int64_t pts_us;

    if (frame->format != AV_PIX_FMT_DRM_PRIME) {
        fprintf(stderr, "camera %d: Expected DRM_PRIME frame, got %d\n", cfg->camera_id, frame->format);
        return -1;
    }

    desc = (const AVDRMFrameDescriptor *)frame->data[0];
    if (!desc || desc->nb_layers < 1 || desc->nb_objects < 1) {
        fprintf(stderr, "camera %d: Invalid DRM frame descriptor\n", cfg->camera_id);
        return -1;
    }

    layer = &desc->layers[0];
    src_format = drm_to_rga_format(layer->format);
    if (!src_format) {
        fprintf(stderr, "camera %d: Unsupported DRM fourcc 0x%x\n", cfg->camera_id, layer->format);
        return -1;
    }

    src_fd = desc->objects[layer->planes[0].object_index].fd;
    src_stride_pixels = (int)layer->planes[0].pitch;
    src_height_stride = frame->height;
    if (src_format == RK_FORMAT_RGB_888 || src_format == RK_FORMAT_BGR_888) {
        src_stride_pixels /= 3;
    } else if (layer->nb_planes > 1 && layer->planes[0].pitch > 0 &&
               layer->planes[1].offset > 0) {
        src_height_stride = (int)(layer->planes[1].offset / layer->planes[0].pitch);
        if (src_height_stride < frame->height) {
            src_height_stride = frame->height;
        }
    }

    next_seq = atomic_load_explicit(&ipc->shared->produced_frames, memory_order_relaxed) + 1u;
    slot = (uint32_t)((next_seq - 1u) % cfg->slot_count);
    infer_fd = ipc->infer_slots[slot].fd;
    orig_fd = ipc->orig_slots[slot].fd;

    src_buffer = wrapbuffer_fd(src_fd, frame->width, frame->height, src_format,
                               src_stride_pixels, src_height_stride);
    infer_buffer = wrapbuffer_fd(infer_fd, (int)infer_spec->width, (int)infer_spec->height,
                                 RK_FORMAT_RGB_888, (int)infer_spec->stride, (int)infer_spec->height);
    orig_buffer = wrapbuffer_fd(orig_fd, (int)orig_spec->width, (int)orig_spec->height,
                                (int)orig_spec->pixel_format, (int)orig_spec->stride, (int)orig_spec->height_stride);

    src_rect.x = 0;
    src_rect.y = 0;
    src_rect.width = frame->width;
    src_rect.height = frame->height;
    orig_rect.x = 0;
    orig_rect.y = 0;
    orig_rect.width = (int)orig_spec->width;
    orig_rect.height = (int)orig_spec->height;
    infer_rect.x = 0;
    infer_rect.y = 0;
    infer_rect.width = (int)infer_spec->width;
    infer_rect.height = (int)infer_spec->height;
    memset(&empty_rect, 0, sizeof(empty_rect));
    compute_letterbox_layout(orig_spec->display_width, orig_spec->display_height,
                             infer_spec->width, infer_spec->height, &infer_rect);

    pthread_mutex_lock(&g_rga_mutex);
    status = improcess(src_buffer, orig_buffer, (rga_buffer_t){0}, src_rect, orig_rect, empty_rect, IM_SYNC);
    if (status == IM_STATUS_SUCCESS || status == IM_STATUS_NOERROR) {
        status = improcess(src_buffer, infer_buffer, (rga_buffer_t){0}, src_rect, infer_rect, empty_rect, IM_SYNC);
    }
    pthread_mutex_unlock(&g_rga_mutex);
    if (status != IM_STATUS_SUCCESS && status != IM_STATUS_NOERROR) {
        fprintf(stderr, "camera %d: RGA improcess failed: %s\n", cfg->camera_id, imStrError(status));
        return -1;
    }

    pts_us = frame_pts_us(frame, decode->fmt->streams[decode->video_stream_index]->time_base);
    atomic_store_explicit(&ipc->shared->orig_slots[slot].pts_us, (uint64_t)(pts_us < 0 ? 0 : pts_us), memory_order_relaxed);
    atomic_store_explicit(&ipc->shared->orig_slots[slot].bytes_used, ipc->shared->orig_slot_bytes, memory_order_relaxed);
    atomic_store_explicit(&ipc->shared->orig_slots[slot].seq, next_seq, memory_order_release);
    atomic_store_explicit(&ipc->shared->infer_slots[slot].pts_us, (uint64_t)(pts_us < 0 ? 0 : pts_us), memory_order_relaxed);
    atomic_store_explicit(&ipc->shared->infer_slots[slot].bytes_used, ipc->shared->infer_slot_bytes, memory_order_relaxed);
    atomic_store_explicit(&ipc->shared->infer_slots[slot].seq, next_seq, memory_order_release);
    atomic_store_explicit(&ipc->shared->latest_slot, slot, memory_order_release);
    atomic_store_explicit(&ipc->shared->produced_frames, next_seq, memory_order_release);
    return 0;
}

static int find_slot_for_seq(const ipc_context_t *ipc, uint64_t seq) {
    uint32_t i;
    if (seq == 0) {
        return -1;
    }
    for (i = 0; i < ipc->shared->orig_slot_count; ++i) {
        if (atomic_load_explicit(&ipc->shared->orig_slots[i].seq, memory_order_acquire) == seq) {
            return (int)i;
        }
    }
    return -1;
}

static int convert_orig_to_rgb(ipc_context_t *ipc,
                               const image_spec_t *orig_spec,
                               int slot_index,
                               const rk_rgb_cmd_msg_t *cmd,
                               rk_rgb_resp_msg_t *resp) {
    int out_fd = -1;
    int tmp_fd = -1;
    uint32_t crop_x = 0;
    uint32_t crop_y = 0;
    uint32_t crop_w = orig_spec->width;
    uint32_t crop_h = orig_spec->height;
    uint32_t req_x = 0;
    uint32_t req_y = 0;
    uint32_t req_w = 0;
    uint32_t req_h = 0;
    uint32_t roi_x_in_patch = 0;
    uint32_t roi_y_in_patch = 0;
    uint32_t out_width = orig_spec->width;
    uint32_t out_height = orig_spec->height;
    uint32_t out_stride;
    uint32_t out_height_stride;
    uint32_t out_bytes;
    uint32_t tmp_stride = 0;
    uint32_t tmp_height_stride = 0;
    uint32_t tmp_bytes = 0;
    rga_buffer_t src_buffer;
    rga_buffer_t tmp_buffer;
    rga_buffer_t dst_buffer;
    im_rect src_rect;
    im_rect tmp_rect;
    im_rect dst_rect;
    im_rect empty_rect;
    IM_STATUS status;
    bool is_yuv420;
    bool use_small_crop_patch = false;

    is_yuv420 = (orig_spec->pixel_format == RK_FORMAT_YCbCr_420_SP ||
                 orig_spec->pixel_format == RK_FORMAT_YCrCb_420_SP);

    if (cmd->type == RK_RGB_CMD_CROP_RGB) {
        crop_x = cmd->x;
        crop_y = cmd->y;
        crop_w = cmd->width;
        crop_h = cmd->height;
        if (is_yuv420) {
            crop_x &= ~1u;
            crop_y &= ~1u;
            crop_w &= ~1u;
            crop_h &= ~1u;
        }
        if (crop_w == 0 || crop_h == 0 ||
            crop_x >= orig_spec->width || crop_y >= orig_spec->height ||
            crop_x + crop_w > orig_spec->width || crop_y + crop_h > orig_spec->height) {
            fill_failed_response(cmd, cmd->seq, resp, -EINVAL);
            return send_response_with_fd(ipc, resp, -1);
        }
        if (is_yuv420) {
            if (crop_w < 2u) {
                crop_w = 2u;
            }
            if (crop_h < 2u) {
                crop_h = 2u;
            }
            if (crop_x + crop_w > orig_spec->width) {
                crop_w = (orig_spec->width - crop_x) & ~1u;
            }
            if (crop_y + crop_h > orig_spec->height) {
                crop_h = (orig_spec->height - crop_y) & ~1u;
            }
            if (crop_w < 2u || crop_h < 2u) {
                fill_failed_response(cmd, cmd->seq, resp, -EINVAL);
                return send_response_with_fd(ipc, resp, -1);
            }
        }
        req_x = crop_x;
        req_y = crop_y;
        req_w = crop_w;
        req_h = crop_h;
        if (crop_w < RK_MIN_CROP_SIZE || crop_h < RK_MIN_CROP_SIZE) {
            fill_failed_response(cmd, cmd->seq, resp, -ERANGE);
            return send_response_with_fd(ipc, resp, -1);
        }
        if (is_yuv420) {
            use_small_crop_patch = (req_w < RK_SAFE_YUV_RGB_PATCH_MIN || req_h < RK_SAFE_YUV_RGB_PATCH_MIN);
            if (use_small_crop_patch) {
                if (!expand_crop_to_min_patch(orig_spec->width,
                                              orig_spec->height,
                                              req_x, req_y, req_w, req_h,
                                              RK_SAFE_YUV_RGB_PATCH_MIN,
                                              RK_SAFE_YUV_RGB_PATCH_MIN,
                                              &crop_x, &crop_y, &crop_w, &crop_h)) {
                    fprintf(stderr,
                            "camera crop request rejected as unsafe small YUV patch (seq=%llu req=%u,%u,%u,%u)\n",
                            (unsigned long long)cmd->seq,
                            cmd->x, cmd->y, cmd->width, cmd->height);
                    fill_failed_response(cmd, cmd->seq, resp, -ERANGE);
                    return send_response_with_fd(ipc, resp, -1);
                }
            }
            if (!normalize_yuv_crop_for_rga(orig_spec->width, orig_spec->height, &crop_x, &crop_y, &crop_w, &crop_h)) {
                fprintf(stderr,
                        "camera crop request rejected as unsafe for YUV/RGA (seq=%llu req=%u,%u,%u,%u)\n",
                        (unsigned long long)cmd->seq,
                        cmd->x, cmd->y, cmd->width, cmd->height);
                fill_failed_response(cmd, cmd->seq, resp, -ERANGE);
                return send_response_with_fd(ipc, resp, -1);
            }
            if (use_small_crop_patch) {
                if (req_x < crop_x || req_y < crop_y ||
                    req_x + req_w > crop_x + crop_w ||
                    req_y + req_h > crop_y + crop_h) {
                    fprintf(stderr,
                            "camera crop request rejected after YUV patch normalize (seq=%llu req=%u,%u,%u,%u crop=%u,%u,%u,%u)\n",
                            (unsigned long long)cmd->seq,
                            cmd->x, cmd->y, cmd->width, cmd->height,
                            crop_x, crop_y, crop_w, crop_h);
                    fill_failed_response(cmd, cmd->seq, resp, -ERANGE);
                    return send_response_with_fd(ipc, resp, -1);
                }
                roi_x_in_patch = req_x - crop_x;
                roi_y_in_patch = req_y - crop_y;
            }
            out_width = use_small_crop_patch ? req_w : crop_w;
            out_height = use_small_crop_patch ? req_h : crop_h;
        } else {
            out_width = cmd->out_width ? cmd->out_width : crop_w;
            out_height = cmd->out_height ? cmd->out_height : crop_h;
        }
    }

    out_stride = align_up_u32(out_width, 16u);
    out_height_stride = align_up_u32(out_height, 16u);
    out_bytes = out_stride * out_height_stride * 3u;
    out_fd = dma_heap_alloc_fd(ipc->dma_heap_fd, out_bytes);
    if (out_fd < 0) {
        fill_failed_response(cmd, cmd->seq, resp, -errno);
        return send_response_with_fd(ipc, resp, -1);
    }

    src_buffer = wrapbuffer_fd(
        ipc->orig_slots[slot_index].fd,
        (int)orig_spec->width,
        (int)orig_spec->height,
        (int)orig_spec->pixel_format,
        (int)orig_spec->stride,
        (int)orig_spec->height_stride
    );
    dst_buffer = wrapbuffer_fd(
        out_fd,
        (int)out_width,
        (int)out_height,
        RK_FORMAT_RGB_888,
        (int)out_stride,
        (int)out_height_stride
    );

    src_rect.x = (int)crop_x;
    src_rect.y = (int)crop_y;
    src_rect.width = (int)crop_w;
    src_rect.height = (int)crop_h;
    dst_rect.x = 0;
    dst_rect.y = 0;
    dst_rect.width = (int)out_width;
    dst_rect.height = (int)out_height;
    memset(&empty_rect, 0, sizeof(empty_rect));

    if (use_small_crop_patch) {
        tmp_stride = align_up_u32(crop_w, 16u);
        tmp_height_stride = align_up_u32(crop_h, 16u);
        tmp_bytes = tmp_stride * tmp_height_stride * 3u;
        tmp_fd = dma_heap_alloc_fd(ipc->dma_heap_fd, tmp_bytes);
        if (tmp_fd < 0) {
            fill_failed_response(cmd, cmd->seq, resp, -errno);
            close(out_fd);
            return send_response_with_fd(ipc, resp, -1);
        }
        tmp_buffer = wrapbuffer_fd(
            tmp_fd,
            (int)crop_w,
            (int)crop_h,
            RK_FORMAT_RGB_888,
            (int)tmp_stride,
            (int)tmp_height_stride
        );
        tmp_rect.x = 0;
        tmp_rect.y = 0;
        tmp_rect.width = (int)crop_w;
        tmp_rect.height = (int)crop_h;

        pthread_mutex_lock(&g_rga_mutex);
        status = improcess(src_buffer, tmp_buffer, (rga_buffer_t){0}, src_rect, tmp_rect, empty_rect, IM_SYNC);
        pthread_mutex_unlock(&g_rga_mutex);
        if (status == IM_STATUS_SUCCESS || status == IM_STATUS_NOERROR) {
            if (copy_rgb_roi(tmp_fd,
                             tmp_stride,
                             tmp_height_stride,
                             roi_x_in_patch,
                             roi_y_in_patch,
                             req_w,
                             req_h,
                             out_fd,
                             out_stride,
                             out_height_stride) < 0) {
                status = IM_STATUS_FAILED;
            }
        }
    } else {
        pthread_mutex_lock(&g_rga_mutex);
        status = improcess(src_buffer, dst_buffer, (rga_buffer_t){0}, src_rect, dst_rect, empty_rect, IM_SYNC);
        pthread_mutex_unlock(&g_rga_mutex);
    }

    if (!use_small_crop_patch && status != IM_STATUS_SUCCESS && status != IM_STATUS_NOERROR) {
        if (cmd->type == RK_RGB_CMD_CROP_RGB && is_yuv420) {
            tmp_stride = align_up_u32(crop_w, 16u);
            tmp_height_stride = align_up_u32(crop_h, 16u);
            tmp_bytes = tmp_stride * tmp_height_stride * 3u / 2u;
            tmp_fd = dma_heap_alloc_fd(ipc->dma_heap_fd, tmp_bytes);
            if (tmp_fd >= 0) {
                tmp_buffer = wrapbuffer_fd(
                    tmp_fd,
                    (int)crop_w,
                    (int)crop_h,
                    (int)orig_spec->pixel_format,
                    (int)tmp_stride,
                    (int)tmp_height_stride
                );
                tmp_rect.x = 0;
                tmp_rect.y = 0;
                tmp_rect.width = (int)crop_w;
                tmp_rect.height = (int)crop_h;

                pthread_mutex_lock(&g_rga_mutex);
                status = improcess(src_buffer, tmp_buffer, (rga_buffer_t){0}, src_rect, tmp_rect, empty_rect, IM_SYNC);
                if (status == IM_STATUS_SUCCESS || status == IM_STATUS_NOERROR) {
                    status = improcess(tmp_buffer, dst_buffer, (rga_buffer_t){0}, tmp_rect, dst_rect, empty_rect, IM_SYNC);
                }
                pthread_mutex_unlock(&g_rga_mutex);
            }
        }
    }

    if (status != IM_STATUS_SUCCESS && status != IM_STATUS_NOERROR) {
        fprintf(stderr,
                "camera response RGA improcess failed: %s (seq=%llu crop=%u,%u,%u,%u out=%u,%u)\n",
                imStrError(status),
                (unsigned long long)cmd->seq,
                crop_x, crop_y, crop_w, crop_h,
                out_width, out_height);
        fill_failed_response(cmd, cmd->seq, resp, -EINVAL);
        if (tmp_fd >= 0) {
            close(tmp_fd);
        }
        return send_response_with_fd(ipc, resp, out_fd);
    }

    memset(resp, 0, sizeof(*resp));
    snprintf(resp->magic, sizeof(resp->magic), "%s", RK_RGB_IPC_MAGIC);
    resp->version = RK_RGB_IPC_VERSION;
    resp->type = RK_RGB_RESP_RGB_IMAGE;
    resp->request_id = cmd->request_id;
    resp->status = 0;
    resp->width = out_width;
    resp->height = out_height;
    resp->stride = out_stride;
    resp->pixel_format = RK_FORMAT_RGB_888;
    resp->bytes_used = out_bytes;
    resp->seq = cmd->seq;
    if (tmp_fd >= 0) {
        close(tmp_fd);
    }
    return send_response_with_fd(ipc, resp, out_fd);
}

static int handle_client_commands(ipc_context_t *ipc, const image_spec_t *orig_spec) {
    rk_rgb_cmd_msg_t cmd;
    rk_rgb_resp_msg_t resp;
    ssize_t bytes;
    int slot_index;

    if (ipc->client_fd < 0) {
        return 0;
    }

    for (;;) {
        bytes = recv(ipc->client_fd, &cmd, sizeof(cmd), MSG_DONTWAIT);
        if (bytes < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                return 0;
            }
            log_errno("recv command");
            close_client(ipc);
            return -1;
        }
        if (bytes == 0) {
            close_client(ipc);
            return 0;
        }
        if ((size_t)bytes != sizeof(cmd) ||
            strncmp(cmd.magic, RK_RGB_IPC_MAGIC, strlen(RK_RGB_IPC_MAGIC)) != 0 ||
            cmd.version != RK_RGB_IPC_VERSION) {
            fill_failed_response(&cmd, cmd.seq, &resp, -EINVAL);
            send_response_with_fd(ipc, &resp, -1);
            continue;
        }

        slot_index = find_slot_for_seq(ipc, cmd.seq);
        if (slot_index < 0) {
            fill_failed_response(&cmd, cmd.seq, &resp, -ENOENT);
            send_response_with_fd(ipc, &resp, -1);
            continue;
        }

        if (cmd.type != RK_RGB_CMD_GET_FULL_RGB && cmd.type != RK_RGB_CMD_CROP_RGB) {
            fill_failed_response(&cmd, cmd.seq, &resp, -EINVAL);
            send_response_with_fd(ipc, &resp, -1);
            continue;
        }

        if (convert_orig_to_rgb(ipc, orig_spec, slot_index, &cmd, &resp) < 0) {
            return -1;
        }
    }
}

static int decode_loop(const app_config_t *cfg,
                       ipc_context_t *ipc,
                       decode_context_t *decode,
                       const image_spec_t *infer_spec,
                       const image_spec_t *orig_spec,
                       uint32_t reconnect_attempts) {
    int err;
    AVPacket *packet = av_packet_alloc();
    AVFrame *frame = av_frame_alloc();
    if (!packet || !frame) {
        fprintf(stderr, "Failed to allocate packet/frame\n");
        return -1;
    }

    while (worker_should_run(cfg)) {
        if (accept_client_if_needed(ipc) < 0) {
            break;
        }
        if (ipc->client_fd >= 0 && send_init_message(cfg, ipc) < 0) {
            break;
        }
        if (handle_client_commands(ipc, orig_spec) < 0) {
            break;
        }

        err = av_read_frame(decode->fmt, packet);
        if (err == AVERROR_EOF) {
            fprintf(stdout, "camera %d: end of stream\n", cfg->camera_id);
            break;
        }
        if (err < 0) {
            if (!worker_should_run(cfg) || err == AVERROR_EXIT) {
                break;
            }
            fprintf(stderr, "camera %d: ", cfg->camera_id);
            log_ffmpeg_error("av_read_frame", err);
            break;
        }
        if (packet->stream_index != decode->video_stream_index) {
            av_packet_unref(packet);
            continue;
        }

        err = avcodec_send_packet(decode->codec, packet);
        av_packet_unref(packet);
        if (err < 0) {
            fprintf(stderr, "camera %d: ", cfg->camera_id);
            log_ffmpeg_error("avcodec_send_packet", err);
            break;
        }

        for (;;) {
            err = avcodec_receive_frame(decode->codec, frame);
            if (err == AVERROR(EAGAIN) || err == AVERROR_EOF) {
                break;
            }
            if (err < 0) {
                fprintf(stderr, "camera %d: ", cfg->camera_id);
                log_ffmpeg_error("avcodec_receive_frame", err);
                av_frame_unref(frame);
                goto done;
            }
            if (process_one_frame(cfg, ipc, decode, infer_spec, orig_spec, frame) < 0) {
                av_frame_unref(frame);
                goto done;
            }
            if ((atomic_load_explicit(&ipc->shared->produced_frames, memory_order_relaxed) % 60u) == 0u) {
                uint64_t produced = atomic_load_explicit(&ipc->shared->produced_frames, memory_order_relaxed);
                update_camera_status(cfg, "connected", 1, reconnect_attempts, produced, "");
            }
            av_frame_unref(frame);
        }
    }

done:
    av_frame_free(&frame);
    av_packet_free(&packet);
    return 0;
}

static void cleanup_decode(decode_context_t *decode) {
    avcodec_free_context(&decode->codec);
    av_buffer_unref(&decode->hw_device);
    avformat_close_input(&decode->fmt);
}

static void cleanup_ipc(const app_config_t *cfg, ipc_context_t *ipc) {
    uint32_t i;
    if (ipc->listen_fd >= 0) {
        close(ipc->listen_fd);
        unlink(cfg->socket_path);
    }
    close_client(ipc);
    for (i = 0; i < cfg->slot_count; ++i) {
        if (ipc->infer_slots[i].fd >= 0) {
            close(ipc->infer_slots[i].fd);
        }
        if (ipc->orig_slots[i].fd >= 0) {
            close(ipc->orig_slots[i].fd);
        }
    }
    if (ipc->dma_heap_fd >= 0) {
        close(ipc->dma_heap_fd);
    }
    if (ipc->shared) {
        munmap(ipc->shared, sizeof(*ipc->shared));
    }
    if (ipc->shm_fd >= 0) {
        close(ipc->shm_fd);
        shm_unlink(cfg->shm_name);
    }
}

static int run_single_camera(const app_config_t *cfg) {
    uint32_t reconnect_attempts = 0u;
    char error_text[256];
    const char *camera_name = cfg->camera_name ? cfg->camera_name : "camera";

    fprintf(stdout, "Camera %d (%s) worker started\n", cfg->camera_id, camera_name);

    while (worker_should_run(cfg)) {
        ipc_context_t ipc;
        decode_context_t decode;
        image_spec_t infer_spec;
        image_spec_t orig_spec;
        uint32_t i;
        int session_ok = 1;

        memset(&ipc, 0, sizeof(ipc));
        memset(&decode, 0, sizeof(decode));
        ipc.listen_fd = -1;
        ipc.client_fd = -1;
        ipc.init_sent = false;
        ipc.shm_fd = -1;
        ipc.dma_heap_fd = -1;
        for (i = 0; i < RK_RGB_IPC_MAX_SLOTS; ++i) {
            ipc.infer_slots[i].fd = -1;
            ipc.orig_slots[i].fd = -1;
        }

        update_camera_status(cfg, reconnect_attempts == 0u ? "connecting" : "reconnecting", 0,
                             reconnect_attempts, 0u, reconnect_attempts == 0u ? "" : "retrying connection");

        if (open_decoder(cfg, &decode) < 0) {
            snprintf(error_text, sizeof(error_text), "failed to open stream");
            update_camera_status(cfg, "disconnected", 0, reconnect_attempts, 0u, error_text);
            cleanup_decode(&decode);
            cleanup_ipc(cfg, &ipc);
            reconnect_attempts += 1u;
            sleep(2);
            continue;
        }
        infer_spec = make_infer_spec(cfg);
        orig_spec = make_orig_spec(&decode);
        if (create_shared_state(cfg, &infer_spec, &orig_spec, &ipc) < 0 ||
            create_slot_pool(cfg, &infer_spec, &orig_spec, &ipc) < 0) {
            snprintf(error_text, sizeof(error_text), "failed to create IPC buffers");
            update_camera_status(cfg, "error", 0, reconnect_attempts, 0u, error_text);
            cleanup_decode(&decode);
            cleanup_ipc(cfg, &ipc);
            return 1;
        }
        ipc.listen_fd = create_server_socket(cfg->socket_path);
        if (ipc.listen_fd < 0) {
            snprintf(error_text, sizeof(error_text), "failed to create IPC socket");
            update_camera_status(cfg, "error", 0, reconnect_attempts, 0u, error_text);
            cleanup_decode(&decode);
            cleanup_ipc(cfg, &ipc);
            return 1;
        }

        fprintf(stdout,
                "Producer ready for camera %d:\n"
                "  socket: %s\n"
                "  shm:    %s\n"
                "  infer:  %ux%u stride=%u slots=%u bytes/slot=%u\n"
                "  orig:   %ux%u stride=%u hstride=%u bytes/slot=%u\n",
                cfg->camera_id, cfg->socket_path, cfg->shm_name,
                infer_spec.width, infer_spec.height, infer_spec.stride,
                cfg->slot_count, infer_spec.bytes,
                orig_spec.width, orig_spec.height, orig_spec.stride, orig_spec.height_stride,
                orig_spec.bytes);

        update_camera_status(cfg, "connected", 1, reconnect_attempts, 0u, "");
        decode_loop(cfg, &ipc, &decode, &infer_spec, &orig_spec, reconnect_attempts);
        if (g_running) {
            session_ok = 0;
        }

        update_camera_status(cfg,
                             g_running ? "disconnected" : "stopped",
                             0,
                             reconnect_attempts,
                             ipc.shared ? atomic_load_explicit(&ipc.shared->produced_frames, memory_order_relaxed) : 0u,
                             g_running ? "stream ended or disconnected" : "");
        cleanup_decode(&decode);
        cleanup_ipc(cfg, &ipc);

        if (!worker_should_run(cfg)) {
            break;
        }

        reconnect_attempts += 1u;
        if (session_ok == 0) {
            fprintf(stdout, "camera %d: reconnecting in 2 seconds\n", cfg->camera_id);
        }
        sleep(2);
    }

    update_camera_status(cfg,
                         cfg->stop_requested && atomic_load_explicit(cfg->stop_requested, memory_order_acquire) ? "stopped" : "disconnected",
                         0,
                         reconnect_attempts,
                         0u,
                         "");
    return 0;
}

typedef struct {
    app_config_t cfg;
    int result;
} camera_thread_ctx_t;

static void *camera_thread_main(void *opaque) {
    camera_thread_ctx_t *ctx = (camera_thread_ctx_t *)opaque;
    ctx->result = run_single_camera(&ctx->cfg);
    return NULL;
}

static int run_multi_camera_from_config(const app_config_t *base_cfg) {
    camera_list_t cameras;
    camera_thread_ctx_t contexts[64];
    pthread_t threads[64];
    size_t thread_count = 0;
    int status_code = 0;
    char err[256];

    if (camera_db_load(base_cfg->config_path, &cameras, err, sizeof(err)) < 0) {
        fprintf(stderr, "Failed to load cameras from %s: %s\n", base_cfg->config_path, err);
        return 1;
    }

    memset(contexts, 0, sizeof(contexts));
    memset(threads, 0, sizeof(threads));

    for (size_t i = 0; i < cameras.count && thread_count < 64; ++i) {
        camera_thread_ctx_t *ctx;

        if (!cameras.items[i].enabled) {
            fprintf(stdout, "Skipping disabled camera %d\n", cameras.items[i].id);
            continue;
        }

        ctx = &contexts[thread_count];
        ctx->cfg = *base_cfg;
        ctx->cfg.uri = strdup(cameras.items[i].uri);
        ctx->cfg.camera_name = cameras.items[i].name;
        ctx->cfg.camera_id = cameras.items[i].id;
        ctx->cfg.config_path = NULL;
        derive_paths_for_camera(&ctx->cfg);

        if (!ctx->cfg.uri) {
            fprintf(stderr, "strdup failed for camera %d\n", ctx->cfg.camera_id);
            status_code = 1;
            continue;
        }

        if (pthread_create(&threads[thread_count], NULL, camera_thread_main, ctx) != 0) {
            fprintf(stderr, "pthread_create failed for camera %d: %s\n", ctx->cfg.camera_id, strerror(errno));
            free((void *)ctx->cfg.uri);
            ctx->cfg.uri = NULL;
            status_code = 1;
            continue;
        }

        fprintf(stdout, "Started camera %d in worker thread\n", ctx->cfg.camera_id);
        thread_count++;
    }

    for (size_t i = 0; i < thread_count; ++i) {
        pthread_join(threads[i], NULL);
        if (contexts[i].result != 0) {
            status_code = 1;
        }
        free((void *)contexts[i].cfg.uri);
    }
    camera_db_free(&cameras);
    return status_code;
}

#ifndef RK_PRODUCER_DISABLE_MAIN
static void usage(const char *argv0) {
    fprintf(stderr,
            "Usage: %s [--config cameras.json]\n"
            "   or: %s --uri <rtsp://...> [--camera-id N]\n"
            "          [--width 640] [--height 640] [--slots 4]\n"
            "          [--socket-prefix /tmp/rk_rgb_cam] [--shm-prefix /rk_rgb_cam]\n"
            "          [--status-file cameras.json]\n",
            argv0, argv0);
}

static int parse_args(int argc, char **argv, app_config_t *cfg) {
    static const struct option options[] = {
        {"uri", required_argument, NULL, 'u'},
        {"config", required_argument, NULL, 'c'},
        {"width", required_argument, NULL, 'w'},
        {"height", required_argument, NULL, 'h'},
        {"slots", required_argument, NULL, 'n'},
        {"socket", required_argument, NULL, 's'},
        {"shm", required_argument, NULL, 'm'},
        {"socket-prefix", required_argument, NULL, 'S'},
        {"shm-prefix", required_argument, NULL, 'M'},
        {"status-file", required_argument, NULL, 't'},
        {"camera-id", required_argument, NULL, 'i'},
        {"help", no_argument, NULL, '?'},
        {0, 0, 0, 0},
    };
    int opt;

    cfg->uri = NULL;
    cfg->config_path = "cameras.json";
    cfg->socket_path = NULL;
    cfg->shm_name = NULL;
    cfg->socket_prefix = "/tmp/rk_rgb_cam";
    cfg->shm_prefix = "/rk_rgb_cam";
    cfg->status_path = NULL;
    cfg->camera_name = NULL;
    cfg->stop_requested = NULL;
    cfg->out_width = 640;
    cfg->out_height = 640;
    cfg->slot_count = RK_RGB_IPC_MAX_SLOTS;
    cfg->camera_id = 0;

    while ((opt = getopt_long(argc, argv, "u:c:w:h:n:s:m:S:M:t:i:?", options, NULL)) != -1) {
        switch (opt) {
            case 'u':
                cfg->uri = optarg;
                cfg->config_path = NULL;
                break;
            case 'c':
                cfg->config_path = optarg;
                cfg->uri = NULL;
                break;
            case 'w':
                cfg->out_width = (uint32_t)strtoul(optarg, NULL, 10);
                break;
            case 'h':
                cfg->out_height = (uint32_t)strtoul(optarg, NULL, 10);
                break;
            case 'n':
                cfg->slot_count = (uint32_t)strtoul(optarg, NULL, 10);
                break;
            case 's':
                cfg->socket_path = optarg;
                break;
            case 'm':
                cfg->shm_name = optarg;
                break;
            case 'S':
                cfg->socket_prefix = optarg;
                break;
            case 'M':
                cfg->shm_prefix = optarg;
                break;
            case 't':
                cfg->status_path = optarg;
                break;
            case 'i':
                cfg->camera_id = (int)strtol(optarg, NULL, 10);
                break;
            case '?':
            default:
                usage(argv[0]);
                return -1;
        }
    }

    if (cfg->slot_count == 0u || cfg->slot_count > RK_RGB_IPC_MAX_SLOTS) {
        usage(argv[0]);
        return -1;
    }
    if (cfg->config_path && cfg->uri) {
        fprintf(stderr, "Use either --uri or --config, not both\n");
        return -1;
    }
    if (cfg->uri && cfg->camera_id > 0) {
        if (!cfg->socket_path) {
            derive_paths_for_camera(cfg);
        }
    } else if (cfg->uri) {
        if (!cfg->socket_path) {
            cfg->socket_path = "/tmp/rk_rgb.sock";
        }
        if (!cfg->shm_name) {
            cfg->shm_name = "/rk_rgb";
        }
    }
    if (cfg->shm_name && cfg->shm_name[0] != '/') {
        fprintf(stderr, "--shm must start with '/'\n");
        return -1;
    }
    if (!cfg->status_path) {
        cfg->status_path = cfg->config_path ? cfg->config_path : "cameras.json";
    }
    return 0;
}
#endif

static int rkmpp_rgb_producer_run_internal(app_config_t *cfg, int install_signal_handlers) {
    if (install_signal_handlers) {
        signal(SIGINT, on_signal);
        signal(SIGTERM, on_signal);
    }
    av_log_set_level(AV_LOG_ERROR);
    avformat_network_init();

    if (cfg->config_path) {
        return run_multi_camera_from_config(cfg);
    }
    return run_single_camera(cfg);
}

int rkmpp_rgb_producer_run_embedded(const char *config_path, const char *status_path) {
    app_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    g_running = 1;

    cfg.uri = NULL;
    cfg.config_path = config_path ? config_path : "cameras.json";
    cfg.socket_path = NULL;
    cfg.shm_name = NULL;
    cfg.socket_prefix = "/tmp/rk_rgb_cam";
    cfg.shm_prefix = "/rk_rgb_cam";
    cfg.status_path = status_path ? status_path : cfg.config_path;
    cfg.camera_name = NULL;
    cfg.stop_requested = NULL;
    cfg.out_width = 640;
    cfg.out_height = 640;
    cfg.slot_count = RK_RGB_IPC_MAX_SLOTS;
    cfg.camera_id = 0;

    return rkmpp_rgb_producer_run_internal(&cfg, 0);
}

int rkmpp_rgb_producer_run_single_camera_service(const char *uri,
                                                 int camera_id,
                                                 const char *camera_name,
                                                 const char *status_path,
                                                 atomic_bool *stop_requested) {
    app_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    g_running = 1;

    cfg.uri = uri;
    cfg.config_path = NULL;
    cfg.socket_path = NULL;
    cfg.shm_name = NULL;
    cfg.socket_prefix = "/tmp/rk_rgb_cam";
    cfg.shm_prefix = "/rk_rgb_cam";
    cfg.status_path = status_path ? status_path : "cameras.json";
    cfg.camera_name = camera_name;
    cfg.stop_requested = stop_requested;
    cfg.out_width = 640;
    cfg.out_height = 640;
    cfg.slot_count = RK_RGB_IPC_MAX_SLOTS;
    cfg.camera_id = camera_id;
    derive_paths_for_camera(&cfg);

    av_log_set_level(AV_LOG_ERROR);
    avformat_network_init();
    return run_single_camera(&cfg);
}

void rkmpp_rgb_producer_request_stop(void) {
    g_running = 0;
}

#ifndef RK_PRODUCER_DISABLE_MAIN
int main(int argc, char **argv) {
    app_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    g_running = 1;

    setvbuf(stdout, NULL, _IOLBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);

    if (parse_args(argc, argv, &cfg) < 0) {
        return 1;
    }
    return rkmpp_rgb_producer_run_internal(&cfg, 1);
}
#endif
