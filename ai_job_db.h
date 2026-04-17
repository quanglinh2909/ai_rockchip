#ifndef AI_JOB_DB_H
#define AI_JOB_DB_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    char *state;
    int running;
    int pid;
    char *last_error;
    int64_t updated_at_epoch_ms;
} ai_job_runtime_t;

typedef struct {
    char *job_id;
    char *name;
    int camera_id;
    int enabled;
    double primary_conf;
    double secondary_conf;
    char *model_path;
    char *model_type;
    char *class_filter;
    char *model_path_2;
    char *model_type_2;
    char *transform_data;
    ai_job_runtime_t runtime;
} ai_job_entry_t;

typedef struct {
    ai_job_entry_t *items;
    size_t count;
} ai_job_list_t;

void ai_job_db_init(ai_job_list_t *list);
void ai_job_db_free(ai_job_list_t *list);

int ai_job_db_load(const char *path, ai_job_list_t *list, char *err, size_t err_size);
int ai_job_db_save(const char *path, const ai_job_list_t *list, char *err, size_t err_size);
int ai_job_db_find_index(const ai_job_list_t *list, const char *job_id);
int ai_job_db_add(ai_job_list_t *list, const ai_job_entry_t *entry, char *err, size_t err_size);
int ai_job_db_update(ai_job_list_t *list, const char *job_id, const ai_job_entry_t *entry, char *err, size_t err_size);
int ai_job_db_delete(ai_job_list_t *list, const char *job_id, char *err, size_t err_size);
int ai_job_db_set_enabled(ai_job_list_t *list, const char *job_id, int enabled, char *err, size_t err_size);
int ai_job_db_set_runtime(ai_job_list_t *list, const char *job_id, const ai_job_runtime_t *runtime, char *err, size_t err_size);

#endif
