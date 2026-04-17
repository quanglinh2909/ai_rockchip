#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "model_dispatch.h"
#include "postprocess.h"

namespace {

cv::Mat letterbox_bgr(const cv::Mat& src, int dst_w, int dst_h, const cv::Scalar& pad_color) {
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
    return bordered;
}

const char* model_type_name(int argc, char** argv) {
    if (argc >= 4) {
        return argv[3];
    }
    return "yolov8_detect";
}

}  // namespace

int main(int argc, char** argv) {
    const char* image_path;
    const char* model_path;
    detect_ai_model_type_t model_type;
    rknn_app_context_t model_ctx;
    object_detect_result_list results;
    cv::Mat bgr;
    cv::Mat letterboxed_bgr;
    cv::Mat rgb;
    image_buffer_t img;

    if (argc < 3) {
        fprintf(stderr, "Usage: %s <image_path> <model_path> [model_type]\n", argv[0]);
        return 1;
    }

    image_path = argv[1];
    model_path = argv[2];
    if (!parse_detect_ai_model_type(model_type_name(argc, argv), &model_type)) {
        fprintf(stderr, "Unsupported model_type: %s\n", model_type_name(argc, argv));
        return 1;
    }

    bgr = cv::imread(image_path, cv::IMREAD_COLOR);
    if (bgr.empty()) {
        fprintf(stderr, "Failed to read image: %s\n", image_path);
        return 1;
    }

    memset(&model_ctx, 0, sizeof(model_ctx));
    memset(&results, 0, sizeof(results));
    memset(&img, 0, sizeof(img));

    init_post_process();
    if (init_detect_ai_model(model_type, model_path, &model_ctx) != 0) {
        fprintf(stderr, "Failed to init model: %s\n", model_path);
        deinit_post_process();
        return 1;
    }

    letterboxed_bgr = letterbox_bgr(bgr, model_ctx.model_width, model_ctx.model_height, cv::Scalar(0, 0, 0));
    cv::cvtColor(letterboxed_bgr, rgb, cv::COLOR_BGR2RGB);

    img.width = rgb.cols;
    img.height = rgb.rows;
    img.width_stride = rgb.cols;
    img.height_stride = rgb.rows;
    img.format = IMAGE_FORMAT_RGB888;
    img.virt_addr = rgb.data;
    img.size = static_cast<int>(rgb.total() * rgb.elemSize());
    img.fd = -1;

    if (inference_detect_ai_model(model_type, &model_ctx, &img, &results) != 0) {
        fprintf(stderr, "Inference failed\n");
        release_detect_ai_model(model_type, &model_ctx);
        deinit_post_process();
        return 1;
    }

    printf("boxes, classes, scores = post_process(outputs)\n");
    printf("[");
    for (int i = 0; i < results.count; ++i) {
        const object_detect_result* det = &results.results[i];
        printf("[%d %d %d %d]", det->box.left, det->box.top, det->box.right, det->box.bottom);
        if (i + 1 < results.count) {
            printf("\n ");
        }
    }
    printf("]\n");

    printf("[");
    for (int i = 0; i < results.count; ++i) {
        printf("%d", results.results[i].cls_id);
        if (i + 1 < results.count) {
            printf(" ");
        }
    }
    printf("]\n");

    printf("[");
    for (int i = 0; i < results.count; ++i) {
        printf("%.8f", results.results[i].prop);
        if (i + 1 < results.count) {
            printf(" ");
        }
    }
    printf("]\n");

    release_detect_ai_model(model_type, &model_ctx);
    deinit_post_process();
    return 0;
}
