#ifndef RK_RGB_IPC_H
#define RK_RGB_IPC_H

#include <stdatomic.h>
#include <stdint.h>

#define RK_RGB_IPC_MAGIC "RKRGB1"
#define RK_RGB_IPC_VERSION 3u
#define RK_RGB_IPC_MAX_SLOTS 8u
#define RK_RGB_IPC_SHM_NAME_LEN 64u

enum {
    RK_RGB_CMD_GET_FULL_RGB = 1u,
    RK_RGB_CMD_CROP_RGB = 2u,
};

enum {
    RK_RGB_RESP_RGB_IMAGE = 1u,
};

typedef struct {
    atomic_uint_least64_t seq;
    atomic_uint_least64_t pts_us;
    atomic_uint_least32_t bytes_used;
} rk_rgb_slot_meta_t;

typedef struct {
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
    atomic_uint_least32_t latest_slot;
    atomic_uint_least64_t produced_frames;
    rk_rgb_slot_meta_t infer_slots[RK_RGB_IPC_MAX_SLOTS];
    rk_rgb_slot_meta_t orig_slots[RK_RGB_IPC_MAX_SLOTS];
} rk_rgb_shared_state_t;

typedef struct {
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
} rk_rgb_init_msg_t;

typedef struct {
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
} rk_rgb_cmd_msg_t;

typedef struct {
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
} rk_rgb_resp_msg_t;

#endif
