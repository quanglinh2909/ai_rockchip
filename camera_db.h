#ifndef CAMERA_DB_H
#define CAMERA_DB_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    char *state;
    int connected;
    uint32_t reconnect_attempts;
    uint64_t produced_frames;
    char *last_error;
    int64_t updated_at_epoch_ms;
} camera_runtime_t;

typedef struct {
    int id;
    char *name;
    char *uri;
    char *codec;
    int enabled;
    camera_runtime_t runtime;
} camera_entry_t;

typedef struct {
    camera_entry_t *items;
    size_t count;
} camera_list_t;

void camera_db_init(camera_list_t *list);
void camera_db_free(camera_list_t *list);
void camera_db_global_lock(void);
void camera_db_global_unlock(void);

int camera_db_load(const char *path, camera_list_t *list, char *err, size_t err_size);
int camera_db_save(const char *path, const camera_list_t *list, char *err, size_t err_size);

int camera_db_find_index(const camera_list_t *list, int id);
int camera_db_next_id(const camera_list_t *list);
int camera_db_add(camera_list_t *list, const camera_entry_t *entry, int auto_assign_id, char *err, size_t err_size);
int camera_db_update(camera_list_t *list, int id, const camera_entry_t *entry, char *err, size_t err_size);
int camera_db_delete(camera_list_t *list, int id, char *err, size_t err_size);
int camera_db_set_runtime(camera_list_t *list, int id, const camera_runtime_t *runtime, char *err, size_t err_size);
int camera_db_set_enabled(camera_list_t *list, int id, int enabled, char *err, size_t err_size);

char *camera_db_to_json(const camera_list_t *list, int pretty, char *err, size_t err_size);

#endif
