#include "plate_align.h"

#include <algorithm>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace {

static cv::Point2f to_cv(const PlatePoint2f& pt) {
    return cv::Point2f(pt.x, pt.y);
}

static void order_points_clockwise(const PlatePoint2f in_pts[4], cv::Point2f out_pts[4]) {
    cv::Point2f pts[4];
    for (int i = 0; i < 4; ++i) {
        pts[i] = to_cv(in_pts[i]);
    }

    float sum_vals[4];
    float diff_vals[4];
    for (int i = 0; i < 4; ++i) {
        sum_vals[i] = pts[i].x + pts[i].y;
        diff_vals[i] = pts[i].y - pts[i].x;
    }

    int tl = 0, tr = 0, br = 0, bl = 0;
    for (int i = 1; i < 4; ++i) {
        if (sum_vals[i] < sum_vals[tl]) tl = i;
        if (sum_vals[i] > sum_vals[br]) br = i;
        if (diff_vals[i] < diff_vals[tr]) tr = i;
        if (diff_vals[i] > diff_vals[bl]) bl = i;
    }

    out_pts[0] = pts[tl];
    out_pts[1] = pts[tr];
    out_pts[2] = pts[br];
    out_pts[3] = pts[bl];
}

static void calculate_optimal_size(const cv::Point2f corners[4], int* out_width, int* out_height) {
    const float width_top = cv::norm(corners[1] - corners[0]);
    const float width_bottom = cv::norm(corners[2] - corners[3]);
    const float height_left = cv::norm(corners[3] - corners[0]);
    const float height_right = cv::norm(corners[2] - corners[1]);

    const int padding = 10;
    const int width = std::max(1, static_cast<int>(std::round(std::max(width_top, width_bottom)))) + padding * 2;
    const int height = std::max(1, static_cast<int>(std::round(std::max(height_left, height_right)))) + padding * 2;

    *out_width = width;
    *out_height = height;
}

static bool letterbox_rgb_mat_to_buffer(const cv::Mat& src_mat,
                                        uint8_t* dst_data,
                                        int dst_width,
                                        int dst_height,
                                        int dst_stride) {
    if (src_mat.empty() || !dst_data || dst_width <= 0 || dst_height <= 0) {
        return false;
    }
    if (dst_stride <= 0) {
        dst_stride = dst_width * 3;
    }

    cv::Mat dst_mat(dst_height, dst_width, CV_8UC3, dst_data, static_cast<size_t>(dst_stride));
    dst_mat.setTo(cv::Scalar(0, 0, 0));

    const float r = std::min(static_cast<float>(dst_width) / static_cast<float>(src_mat.cols),
                             static_cast<float>(dst_height) / static_cast<float>(src_mat.rows));
    const int new_w = std::max(1, static_cast<int>(std::round(src_mat.cols * r)));
    const int new_h = std::max(1, static_cast<int>(std::round(src_mat.rows * r)));
    const int dw = dst_width - new_w;
    const int dh = dst_height - new_h;
    const int left = static_cast<int>(std::round(dw / 2.0f - 0.1f));
    const int top = static_cast<int>(std::round(dh / 2.0f - 0.1f));

    cv::Mat resized;
    if (src_mat.cols != new_w || src_mat.rows != new_h) {
        cv::resize(src_mat, resized, cv::Size(new_w, new_h), 0.0, 0.0, cv::INTER_LINEAR);
    } else {
        resized = src_mat;
    }

    resized.copyTo(dst_mat(cv::Rect(left, top, resized.cols, resized.rows)));
    return true;
}

}  // namespace

bool align_plate_u8c3(const uint8_t* src_data,
                      int src_width,
                      int src_height,
                      int src_stride,
                      const PlatePoint2f keypoints[4],
                      uint8_t* dst_data,
                      int dst_width,
                      int dst_height,
                      int dst_stride) {
    if (!src_data || !keypoints || !dst_data || src_width <= 0 || src_height <= 0 || dst_width <= 0 || dst_height <= 0) {
        return false;
    }
    if (src_stride <= 0) {
        src_stride = src_width * 3;
    }
    if (dst_stride <= 0) {
        dst_stride = dst_width * 3;
    }

    cv::Point2f ordered[4];
    order_points_clockwise(keypoints, ordered);

    const float padding = 10.0f;
    cv::Point2f dst_pts[4] = {
        cv::Point2f(padding, padding),
        cv::Point2f(static_cast<float>(dst_width) - padding, padding),
        cv::Point2f(static_cast<float>(dst_width) - padding, static_cast<float>(dst_height) - padding),
        cv::Point2f(padding, static_cast<float>(dst_height) - padding),
    };

    cv::Mat src_mat(src_height, src_width, CV_8UC3, const_cast<uint8_t*>(src_data), static_cast<size_t>(src_stride));
    cv::Mat dst_mat(dst_height, dst_width, CV_8UC3, dst_data, static_cast<size_t>(dst_stride));
    cv::Mat warp = cv::getPerspectiveTransform(ordered, dst_pts);
    cv::warpPerspective(src_mat,
                        dst_mat,
                        warp,
                        cv::Size(dst_width, dst_height),
                        cv::INTER_LINEAR,
                        cv::BORDER_CONSTANT,
                        cv::Scalar(0, 0, 0));
    return true;
}

bool align_plate_letterbox_u8c3(const uint8_t* src_data,
                                int src_width,
                                int src_height,
                                int src_stride,
                                const PlatePoint2f keypoints[4],
                                uint8_t* dst_data,
                                int dst_width,
                                int dst_height,
                                int dst_stride) {
    if (!src_data || !keypoints || !dst_data || src_width <= 0 || src_height <= 0 || dst_width <= 0 || dst_height <= 0) {
        return false;
    }
    if (src_stride <= 0) {
        src_stride = src_width * 3;
    }

    cv::Point2f ordered[4];
    order_points_clockwise(keypoints, ordered);

    int warp_width = 0;
    int warp_height = 0;
    calculate_optimal_size(ordered, &warp_width, &warp_height);

    const float padding = 10.0f;
    cv::Point2f dst_pts[4] = {
        cv::Point2f(padding, padding),
        cv::Point2f(static_cast<float>(warp_width) - padding, padding),
        cv::Point2f(static_cast<float>(warp_width) - padding, static_cast<float>(warp_height) - padding),
        cv::Point2f(padding, static_cast<float>(warp_height) - padding),
    };

    cv::Mat src_mat(src_height, src_width, CV_8UC3, const_cast<uint8_t*>(src_data), static_cast<size_t>(src_stride));
    cv::Mat aligned_mat(warp_height, warp_width, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat warp = cv::getPerspectiveTransform(ordered, dst_pts);
    cv::warpPerspective(src_mat,
                        aligned_mat,
                        warp,
                        cv::Size(warp_width, warp_height),
                        cv::INTER_LINEAR,
                        cv::BORDER_CONSTANT,
                        cv::Scalar(0, 0, 0));

    return letterbox_rgb_mat_to_buffer(aligned_mat, dst_data, dst_width, dst_height, dst_stride);
}

bool align_plate_image(const image_buffer_t& src_image,
                       const PlatePoint2f keypoints[4],
                       image_buffer_t* dst_image,
                       int target_width,
                       int target_height) {
    if (!dst_image || !dst_image->virt_addr) {
        return false;
    }
    const int dst_stride = dst_image->width_stride > 0 ? dst_image->width_stride * 3 : target_width * 3;
    return align_plate_u8c3(src_image.virt_addr,
                            src_image.width,
                            src_image.height,
                            src_image.width_stride > 0 ? src_image.width_stride * 3 : src_image.width * 3,
                            keypoints,
                            dst_image->virt_addr,
                            target_width,
                            target_height,
                            dst_stride);
}
