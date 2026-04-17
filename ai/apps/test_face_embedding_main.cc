#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "face_align.h"
#include "model_dispatch.h"
#include "postprocess.h"

namespace {

struct LetterboxInfo {
    int left = 0;
    int top = 0;
    int width = 0;
    int height = 0;
};

cv::Mat letterbox_bgr(const cv::Mat& src, int dst_w, int dst_h, const cv::Scalar& pad_color, LetterboxInfo* info) {
    const int src_w = src.cols;
    const int src_h = src.rows;
    const float r = std::min(static_cast<float>(dst_w) / static_cast<float>(src_w),
                             static_cast<float>(dst_h) / static_cast<float>(src_h));
    const int new_w = static_cast<int>(std::round(src_w * r));
    const int new_h = static_cast<int>(std::round(src_h * r));
    const int dw = dst_w - new_w;
    const int dh = dst_h - new_h;
    const int left = static_cast<int>(std::round(dw / 2.0f - 0.1f));
    const int right = static_cast<int>(std::round(dw / 2.0f + 0.1f));
    const int top = static_cast<int>(std::round(dh / 2.0f - 0.1f));
    const int bottom = static_cast<int>(std::round(dh / 2.0f + 0.1f));

    cv::Mat resized;
    cv::Mat bordered;
    if (src_w != new_w || src_h != new_h) {
        cv::resize(src, resized, cv::Size(new_w, new_h), 0.0, 0.0, cv::INTER_LINEAR);
    } else {
        resized = src;
    }
    cv::copyMakeBorder(resized, bordered, top, bottom, left, right, cv::BORDER_CONSTANT, pad_color);

    if (info) {
        info->left = left;
        info->top = top;
        info->width = new_w;
        info->height = new_h;
    }
    return bordered;
}

void map_infer_point_to_orig(const LetterboxInfo& info,
                             int orig_width,
                             int orig_height,
                             float infer_x,
                             float infer_y,
                             float* orig_x,
                             float* orig_y) {
    const float content_x = static_cast<float>(info.left);
    const float content_y = static_cast<float>(info.top);
    const float content_w = info.width > 0 ? static_cast<float>(info.width) : 1.0f;
    const float content_h = info.height > 0 ? static_cast<float>(info.height) : 1.0f;
    const float scale_x = static_cast<float>(orig_width) / content_w;
    const float scale_y = static_cast<float>(orig_height) / content_h;

    infer_x = std::max(content_x, std::min(infer_x, content_x + content_w));
    infer_y = std::max(content_y, std::min(infer_y, content_y + content_h));
    *orig_x = std::max(0.0f, std::min((infer_x - content_x) * scale_x, static_cast<float>(orig_width)));
    *orig_y = std::max(0.0f, std::min((infer_y - content_y) * scale_y, static_cast<float>(orig_height)));
}

void map_infer_box_to_orig(const LetterboxInfo& info,
                           int orig_width,
                           int orig_height,
                           float infer_x1,
                           float infer_y1,
                           float infer_x2,
                           float infer_y2,
                           float* orig_x1,
                           float* orig_y1,
                           float* orig_x2,
                           float* orig_y2) {
    map_infer_point_to_orig(info, orig_width, orig_height, infer_x1, infer_y1, orig_x1, orig_y1);
    map_infer_point_to_orig(info, orig_width, orig_height, infer_x2, infer_y2, orig_x2, orig_y2);
}

void expand_crop_box_to_min_size(float frame_width,
                                 float frame_height,
                                 float min_size,
                                 float* io_x1,
                                 float* io_y1,
                                 float* io_x2,
                                 float* io_y2) {
    float x1 = std::max(0.0f, std::min(*io_x1, frame_width));
    float y1 = std::max(0.0f, std::min(*io_y1, frame_height));
    float x2 = std::max(x1 + 1.0f, std::min(*io_x2, frame_width));
    float y2 = std::max(y1 + 1.0f, std::min(*io_y2, frame_height));
    const float width = x2 - x1;
    const float height = y2 - y1;

    const float target_w = std::min(frame_width, std::max(width, min_size));
    const float target_h = std::min(frame_height, std::max(height, min_size));
    const float center_x = 0.5f * (x1 + x2);
    const float center_y = 0.5f * (y1 + y2);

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
    *io_x2 = std::min(frame_width, x2);
    *io_y2 = std::min(frame_height, y2);
}

void swap_rgb_bgr_inplace(uint8_t* data, size_t pixel_count) {
    for (size_t i = 0; i < pixel_count; ++i) {
        uint8_t* px = data + i * 3u;
        const uint8_t tmp = px[0];
        px[0] = px[2];
        px[2] = tmp;
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <image_path> <pose_model.rknn> <face_model.rknn>\n", argv[0]);
        return 1;
    }

    const char* image_path = argv[1];
    const char* pose_model_path = argv[2];
    const char* face_model_path = argv[3];

    cv::Mat bgr = cv::imread(image_path, cv::IMREAD_COLOR);
    if (bgr.empty()) {
        fprintf(stderr, "Failed to read image: %s\n", image_path);
        return 1;
    }

    rknn_app_context_t pose_ctx;
    rknn_app_context_t face_ctx;
    object_detect_result_list results;
    memset(&pose_ctx, 0, sizeof(pose_ctx));
    memset(&face_ctx, 0, sizeof(face_ctx));
    memset(&results, 0, sizeof(results));

    init_post_process();
    if (init_detect_ai_model(DETECT_AI_MODEL_YOLOV8_POSE, pose_model_path, &pose_ctx) != 0) {
        fprintf(stderr, "Failed to init pose model: %s\n", pose_model_path);
        deinit_post_process();
        return 1;
    }
    if (init_detect_ai_model(DETECT_AI_MODEL_FACE_RECOGNITION, face_model_path, &face_ctx) != 0) {
        fprintf(stderr, "Failed to init face model: %s\n", face_model_path);
        release_detect_ai_model(DETECT_AI_MODEL_YOLOV8_POSE, &pose_ctx);
        deinit_post_process();
        return 1;
    }

    LetterboxInfo infer_info;
    cv::Mat infer_bgr = letterbox_bgr(bgr, pose_ctx.model_width, pose_ctx.model_height, cv::Scalar(0, 0, 0), &infer_info);
    cv::Mat infer_rgb;
    cv::cvtColor(infer_bgr, infer_rgb, cv::COLOR_BGR2RGB);

    image_buffer_t infer_img;
    memset(&infer_img, 0, sizeof(infer_img));
    infer_img.width = infer_rgb.cols;
    infer_img.height = infer_rgb.rows;
    infer_img.width_stride = infer_rgb.cols;
    infer_img.height_stride = infer_rgb.rows;
    infer_img.format = IMAGE_FORMAT_RGB888;
    infer_img.virt_addr = infer_rgb.data;
    infer_img.size = static_cast<int>(infer_rgb.total() * infer_rgb.elemSize());
    infer_img.fd = -1;

    if (inference_detect_ai_model(DETECT_AI_MODEL_YOLOV8_POSE, &pose_ctx, &infer_img, &results) != 0) {
        fprintf(stderr, "Pose inference failed for %s\n", image_path);
        release_detect_ai_model(DETECT_AI_MODEL_FACE_RECOGNITION, &face_ctx);
        release_detect_ai_model(DETECT_AI_MODEL_YOLOV8_POSE, &pose_ctx);
        deinit_post_process();
        return 1;
    }

    int best_idx = -1;
    float best_area = -1.0f;
    for (int i = 0; i < results.count; ++i) {
        const object_detect_result* det = &results.results[i];
        if (det->keypoint_count < 5) {
            continue;
        }
        const float area = static_cast<float>(std::max(0, det->box.right - det->box.left) *
                                              std::max(0, det->box.bottom - det->box.top));
        if (area > best_area) {
            best_area = area;
            best_idx = i;
        }
    }
    if (best_idx < 0) {
        fprintf(stderr, "No face with keypoints found in %s\n", image_path);
        release_detect_ai_model(DETECT_AI_MODEL_FACE_RECOGNITION, &face_ctx);
        release_detect_ai_model(DETECT_AI_MODEL_YOLOV8_POSE, &pose_ctx);
        deinit_post_process();
        return 1;
    }

    const object_detect_result* det = &results.results[best_idx];
    float crop_x1;
    float crop_y1;
    float crop_x2;
    float crop_y2;
    map_infer_box_to_orig(infer_info,
                          bgr.cols,
                          bgr.rows,
                          static_cast<float>(det->box.left),
                          static_cast<float>(det->box.top),
                          static_cast<float>(det->box.right),
                          static_cast<float>(det->box.bottom),
                          &crop_x1,
                          &crop_y1,
                          &crop_x2,
                          &crop_y2);
    expand_crop_box_to_min_size(static_cast<float>(bgr.cols),
                                static_cast<float>(bgr.rows),
                                128.0f,
                                &crop_x1,
                                &crop_y1,
                                &crop_x2,
                                &crop_y2);

    const int ix1 = std::max(0, static_cast<int>(std::floor(crop_x1)));
    const int iy1 = std::max(0, static_cast<int>(std::floor(crop_y1)));
    const int ix2 = std::min(bgr.cols, static_cast<int>(std::ceil(crop_x2)));
    const int iy2 = std::min(bgr.rows, static_cast<int>(std::ceil(crop_y2)));
    if (ix2 <= ix1 || iy2 <= iy1) {
        fprintf(stderr, "Invalid crop for %s\n", image_path);
        release_detect_ai_model(DETECT_AI_MODEL_FACE_RECOGNITION, &face_ctx);
        release_detect_ai_model(DETECT_AI_MODEL_YOLOV8_POSE, &pose_ctx);
        deinit_post_process();
        return 1;
    }

    cv::Mat crop_bgr = bgr(cv::Rect(ix1, iy1, ix2 - ix1, iy2 - iy1)).clone();
    cv::Mat crop_rgb;
    cv::cvtColor(crop_bgr, crop_rgb, cv::COLOR_BGR2RGB);

    FacePoint2f face_pts[5];
    for (int kp = 0; kp < 5; ++kp) {
        float orig_kx;
        float orig_ky;
        map_infer_point_to_orig(infer_info,
                                bgr.cols,
                                bgr.rows,
                                det->keypoints[kp].x,
                                det->keypoints[kp].y,
                                &orig_kx,
                                &orig_ky);
        face_pts[kp].x = orig_kx - static_cast<float>(ix1);
        face_pts[kp].y = orig_ky - static_cast<float>(iy1);
    }

    std::vector<uint8_t> aligned_rgb(static_cast<size_t>(face_ctx.model_width) * face_ctx.model_height * 3u, 0u);
    if (!align_face_u8c3(crop_rgb.data,
                         crop_rgb.cols,
                         crop_rgb.rows,
                         crop_rgb.cols * 3,
                         face_pts,
                         aligned_rgb.data(),
                         face_ctx.model_width,
                         face_ctx.model_height,
                         face_ctx.model_width * 3)) {
        fprintf(stderr, "align_face_u8c3 failed for %s\n", image_path);
        release_detect_ai_model(DETECT_AI_MODEL_FACE_RECOGNITION, &face_ctx);
        release_detect_ai_model(DETECT_AI_MODEL_YOLOV8_POSE, &pose_ctx);
        deinit_post_process();
        return 1;
    }

    swap_rgb_bgr_inplace(aligned_rgb.data(),
                         static_cast<size_t>(face_ctx.model_width) * static_cast<size_t>(face_ctx.model_height));

    image_buffer_t face_img;
    memset(&face_img, 0, sizeof(face_img));
    face_img.width = face_ctx.model_width;
    face_img.height = face_ctx.model_height;
    face_img.width_stride = face_ctx.model_width;
    face_img.height_stride = face_ctx.model_height;
    face_img.format = IMAGE_FORMAT_RGB888;
    face_img.virt_addr = aligned_rgb.data();
    face_img.size = face_ctx.model_width * face_ctx.model_height * 3;
    face_img.fd = -1;

    face_embedding_result_t embedding_result;
    memset(&embedding_result, 0, sizeof(embedding_result));
    if (inference_detect_ai_embedding_model(DETECT_AI_MODEL_FACE_RECOGNITION,
                                            &face_ctx,
                                            &face_img,
                                            &embedding_result) != 0 ||
        !embedding_result.valid) {
        fprintf(stderr, "Face embedding inference failed for %s\n", image_path);
        release_detect_ai_model(DETECT_AI_MODEL_FACE_RECOGNITION, &face_ctx);
        release_detect_ai_model(DETECT_AI_MODEL_YOLOV8_POSE, &pose_ctx);
        deinit_post_process();
        return 1;
    }

    printf("IMAGE %s\n", image_path);
    printf("DET %d %.6f %d %d %d %d\n",
           best_idx,
           det->prop,
           det->box.left,
           det->box.top,
           det->box.right,
           det->box.bottom);
    printf("CROP %d %d %d %d\n", ix1, iy1, ix2, iy2);
    printf("EMBED_DIM %d\n", embedding_result.dim);
    printf("EMBED");
    for (int i = 0; i < embedding_result.dim; ++i) {
        printf(" %.9f", embedding_result.embedding[i]);
    }
    printf("\n");

    release_detect_ai_model(DETECT_AI_MODEL_FACE_RECOGNITION, &face_ctx);
    release_detect_ai_model(DETECT_AI_MODEL_YOLOV8_POSE, &pose_ctx);
    deinit_post_process();
    return 0;
}
