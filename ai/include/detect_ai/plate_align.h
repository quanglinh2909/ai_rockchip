#ifndef DETECT_AI_PLATE_ALIGN_H_
#define DETECT_AI_PLATE_ALIGN_H_

#include <stdint.h>

#include "common.h"

struct PlatePoint2f {
    float x;
    float y;
};

bool align_plate_u8c3(const uint8_t* src_data,
                      int src_width,
                      int src_height,
                      int src_stride,
                      const PlatePoint2f keypoints[4],
                      uint8_t* dst_data,
                      int dst_width,
                      int dst_height,
                      int dst_stride = 0);

bool align_plate_letterbox_u8c3(const uint8_t* src_data,
                                int src_width,
                                int src_height,
                                int src_stride,
                                const PlatePoint2f keypoints[4],
                                uint8_t* dst_data,
                                int dst_width,
                                int dst_height,
                                int dst_stride = 0);

bool align_plate_image(const image_buffer_t& src_image,
                       const PlatePoint2f keypoints[4],
                       image_buffer_t* dst_image,
                       int target_width,
                       int target_height);

#endif
