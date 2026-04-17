#include "camera_status.h"
#include "camera_db.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void set_error(char *err, size_t err_size, const char *message) {
    if (err && err_size > 0u) {
        snprintf(err, err_size, "%s", message);
    }
}

int camera_status_upsert(const char *path, const camera_runtime_status_t *status, char *err, size_t err_size) {
    camera_list_t list;
    camera_runtime_t runtime;
    int rc;

    if (!status || !path) {
        set_error(err, err_size, "invalid status update");
        return -1;
    }

    camera_db_global_lock();
    rc = camera_db_load(path, &list, err, err_size);
    if (rc < 0) {
        camera_db_global_unlock();
        return -1;
    }

    memset(&runtime, 0, sizeof(runtime));
    runtime.state = (char *)(status->state ? status->state : "unknown");
    runtime.connected = status->connected;
    runtime.reconnect_attempts = status->reconnect_attempts;
    runtime.produced_frames = status->produced_frames;
    runtime.last_error = (char *)(status->last_error ? status->last_error : "");
    runtime.updated_at_epoch_ms = status->updated_at_epoch_ms;

    rc = camera_db_set_runtime(&list, status->id, &runtime, err, err_size);
    if (rc < 0) {
        camera_db_free(&list);
        camera_db_global_unlock();
        return -1;
    }

    rc = camera_db_save(path, &list, err, err_size);
    camera_db_free(&list);
    camera_db_global_unlock();
    if (rc < 0) {
        return -1;
    }
    return 0;
}
