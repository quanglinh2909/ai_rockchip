#ifndef DETECT_AI_SHM_INPUT_LAYOUT_H_
#define DETECT_AI_SHM_INPUT_LAYOUT_H_

#include <stdint.h>

#define SHM_OUT_WIDTH       640
#define SHM_OUT_HEIGHT      640
#define SHM_OUT_CHANNELS    3
#define SHM_FRAME_BYTES     (SHM_OUT_WIDTH * SHM_OUT_HEIGHT * SHM_OUT_CHANNELS)
#define SHM_RING_SLOTS      4

#define SHM_NAME_FMT        "/rtsp_cam_%d"
#define SHM_META_MAGIC      0xA5B6C7D8u
#define SHM_FRAME_MAGIC     0x1E2F3A4Bu

#define SHM_META_SIZE       256
#define SHM_FRAME_HDR_SIZE  64
#define SHM_FRAME_SIZE      (SHM_FRAME_HDR_SIZE + SHM_FRAME_BYTES)

#pragma pack(push, 1)
typedef struct {
    uint32_t magic;
    uint32_t cam_id;
    uint64_t frame_seq;
    int64_t  timestamp_us;
    uint16_t orig_width;
    uint16_t orig_height;
    float    scale;
    float    pad_top;
    float    pad_left;
    uint16_t out_width;
    uint16_t out_height;
    uint8_t  _reserved[18];
} FrameHeaderIn;
#pragma pack(pop)

#endif
