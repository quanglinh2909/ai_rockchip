#ifndef DETECT_AI_MODEL_TYPE_H_
#define DETECT_AI_MODEL_TYPE_H_

enum detect_ai_model_type_t {
    DETECT_AI_MODEL_YOLOV8_DETECT = 0,
    DETECT_AI_MODEL_YOLOV8_SEG = 1,
    DETECT_AI_MODEL_YOLOV8_POSE = 2,
    DETECT_AI_MODEL_FACE_RECOGNITION = 3,
};

const char* detect_ai_model_type_name(detect_ai_model_type_t type);
bool parse_detect_ai_model_type(const char* value, detect_ai_model_type_t* out);

#endif
