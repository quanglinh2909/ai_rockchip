#ifndef CAMERA_STATUS_H
#define CAMERA_STATUS_H

#include <stdint.h>
#include <stddef.h>

typedef struct {
    int id;
    const char *name;
    const char *uri;
    const char *state;
    int connected;
    uint32_t reconnect_attempts;
    uint64_t produced_frames;
    const char *last_error;
    int64_t updated_at_epoch_ms;
} camera_runtime_status_t;

int camera_status_upsert(const char *path, const camera_runtime_status_t *status, char *err, size_t err_size);

#endif
