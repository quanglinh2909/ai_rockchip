#ifndef DETECT_AI_MODEL_DISPATCH_H_
#define DETECT_AI_MODEL_DISPATCH_H_

#include "model_type.h"
#include "yolov8.h"
#include "face_recognition.h"

int init_detect_ai_model(detect_ai_model_type_t model_type, const char* model_path, rknn_app_context_t* app_ctx);
int release_detect_ai_model(detect_ai_model_type_t model_type, rknn_app_context_t* app_ctx);
int inference_detect_ai_model(detect_ai_model_type_t model_type,
                              rknn_app_context_t* app_ctx,
                              image_buffer_t* img,
                              object_detect_result_list* od_results);
int inference_detect_ai_embedding_model(detect_ai_model_type_t model_type,
                                        rknn_app_context_t* app_ctx,
                                        image_buffer_t* img,
                                        face_embedding_result_t* embedding_result);

#endif
