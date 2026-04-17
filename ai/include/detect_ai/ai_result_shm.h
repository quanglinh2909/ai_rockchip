#ifndef DETECT_AI_RESULT_SHM_H_
#define DETECT_AI_RESULT_SHM_H_

#include <stdint.h>

#define AI_DET_SHM_MAGIC    0x41494454u
#define AI_DET_SHM_VERSION  7u
#define AI_DET_ID_MAX       64
#define AI_DET_MAX          128
#define AI_DET_FRAME_WIDTH  640
#define AI_DET_FRAME_HEIGHT 640
#define AI_DET_FRAME_CH     3
#define AI_DET_FRAME_BYTES  (AI_DET_FRAME_WIDTH * AI_DET_FRAME_HEIGHT * AI_DET_FRAME_CH)
#define AI_DET_SEG_MASK_BYTES (AI_DET_FRAME_WIDTH * AI_DET_FRAME_HEIGHT)
#define AI_DET_POSE_KEYPOINTS 17
#define AI_DET_EMBEDDING_DIM 512
#define AI_DET_SECONDARY_MAX 16

typedef enum {
    AI_TASK_YOLOV8_DETECT = 0,
    AI_TASK_YOLOV8_SEG = 1,
    AI_TASK_YOLOV8_POSE = 2,
    AI_TASK_FACE_RECOGNITION = 3,
} AiTaskType;

typedef struct {
    float x;
    float y;
    float score;
} AiKeypoint;

typedef struct {
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
    int32_t class_id;
    int32_t tracker_id;
} AiSecondaryDetection;

typedef struct {
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
    int32_t class_id;
    int32_t tracker_id;
    int32_t keypoint_count;
    AiKeypoint keypoints[AI_DET_POSE_KEYPOINTS];
    int32_t secondary_class_id;
    float secondary_score;
    int32_t secondary_count;
    uint32_t secondary_task_type;
    int32_t secondary_model_width;
    int32_t secondary_model_height;
    int32_t secondary_det_count;
    AiSecondaryDetection secondary_dets[AI_DET_SECONDARY_MAX];
    int32_t embedding_dim;
    float embedding[AI_DET_EMBEDDING_DIM];
} AiDetection;

#pragma pack(push, 1)
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t cam_id;
    uint32_t det_count;
    uint64_t frame_seq;
    int64_t timestamp_us;
    uint16_t orig_width;
    uint16_t orig_height;
    uint16_t model_width;
    uint16_t model_height;
    uint16_t seg_width;
    uint16_t seg_height;
    float scale_x;
    float scale_y;
    float pad_top;
    float pad_left;
    uint32_t task_type;
    uint32_t seg_valid;
    uint32_t write_id;
    char     detect_ai_id[AI_DET_ID_MAX];
    uint8_t  reserved[16];
    AiDetection dets[AI_DET_MAX];
    uint8_t seg_mask[AI_DET_SEG_MASK_BYTES];
    uint8_t frame_bgr[AI_DET_FRAME_BYTES];
} AiDetPacket;
#pragma pack(pop)

#endif
