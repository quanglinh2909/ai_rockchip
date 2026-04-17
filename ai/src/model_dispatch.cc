#include "model_dispatch.h"

#include <string.h>

#include "yolov8_pose.h"
#include "yolov8_seg.h"
#include "face_recognition.h"

const char* detect_ai_model_type_name(detect_ai_model_type_t type) {
    switch (type) {
        case DETECT_AI_MODEL_YOLOV8_DETECT:
            return "yolov8_detect";
        case DETECT_AI_MODEL_YOLOV8_SEG:
            return "yolov8_seg";
        case DETECT_AI_MODEL_YOLOV8_POSE:
            return "yolov8_pose";
        case DETECT_AI_MODEL_FACE_RECOGNITION:
            return "face_recognition";
        default:
            return "unknown";
    }
}

bool parse_detect_ai_model_type(const char* value, detect_ai_model_type_t* out) {
    if (value == nullptr || out == nullptr) {
        return false;
    }
    if (strcmp(value, "yolov8_detect") == 0) {
        *out = DETECT_AI_MODEL_YOLOV8_DETECT;
        return true;
    }
    if (strcmp(value, "yolov8_seg") == 0) {
        *out = DETECT_AI_MODEL_YOLOV8_SEG;
        return true;
    }
    if (strcmp(value, "yolov8_pose") == 0) {
        *out = DETECT_AI_MODEL_YOLOV8_POSE;
        return true;
    }
    if (strcmp(value, "face_recognition") == 0) {
        *out = DETECT_AI_MODEL_FACE_RECOGNITION;
        return true;
    }
    return false;
}

int init_detect_ai_model(detect_ai_model_type_t model_type, const char* model_path, rknn_app_context_t* app_ctx) {
    switch (model_type) {
        case DETECT_AI_MODEL_YOLOV8_DETECT:
            return init_yolov8_model(model_path, app_ctx);
        case DETECT_AI_MODEL_YOLOV8_SEG:
            return init_yolov8_seg_model(model_path, app_ctx);
        case DETECT_AI_MODEL_YOLOV8_POSE:
            return init_yolov8_pose_model(model_path, app_ctx);
        case DETECT_AI_MODEL_FACE_RECOGNITION:
            return init_face_recognition_model(model_path, app_ctx);
        default:
            return -1;
    }
}

int release_detect_ai_model(detect_ai_model_type_t model_type, rknn_app_context_t* app_ctx) {
    switch (model_type) {
        case DETECT_AI_MODEL_YOLOV8_DETECT:
            return release_yolov8_model(app_ctx);
        case DETECT_AI_MODEL_YOLOV8_SEG:
            return release_yolov8_seg_model(app_ctx);
        case DETECT_AI_MODEL_YOLOV8_POSE:
            return release_yolov8_pose_model(app_ctx);
        case DETECT_AI_MODEL_FACE_RECOGNITION:
            return release_face_recognition_model(app_ctx);
        default:
            return -1;
    }
}

int inference_detect_ai_model(detect_ai_model_type_t model_type,
                              rknn_app_context_t* app_ctx,
                              image_buffer_t* img,
                              object_detect_result_list* od_results) {
    switch (model_type) {
        case DETECT_AI_MODEL_YOLOV8_DETECT:
            return inference_yolov8_model(app_ctx, img, od_results);
        case DETECT_AI_MODEL_YOLOV8_SEG:
            return inference_yolov8_seg_model(app_ctx, img, od_results);
        case DETECT_AI_MODEL_YOLOV8_POSE:
            return inference_yolov8_pose_model(app_ctx, img, od_results);
        case DETECT_AI_MODEL_FACE_RECOGNITION:
            return -1;
        default:
            return -1;
    }
}

int inference_detect_ai_embedding_model(detect_ai_model_type_t model_type,
                                        rknn_app_context_t* app_ctx,
                                        image_buffer_t* img,
                                        face_embedding_result_t* embedding_result) {
    switch (model_type) {
        case DETECT_AI_MODEL_FACE_RECOGNITION:
            return inference_face_recognition_model(app_ctx, img, embedding_result);
        default:
            return -1;
    }
}
