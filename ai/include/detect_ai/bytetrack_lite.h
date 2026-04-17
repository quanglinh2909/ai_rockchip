#ifndef DETECT_AI_BYTETRACK_LITE_H
#define DETECT_AI_BYTETRACK_LITE_H

#include <memory>

#include "postprocess.h"

class ByteTrackLite {
public:
    ByteTrackLite();
    ~ByteTrackLite();

    ByteTrackLite(const ByteTrackLite&) = delete;
    ByteTrackLite& operator=(const ByteTrackLite&) = delete;

    void update(object_detect_result_list* results);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif
