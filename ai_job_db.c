#include "ai_job_db.h"

#include <errno.h>
#include <json-c/json.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void set_error(char *err, size_t err_size, const char *message) {
    if (err && err_size > 0u) {
        snprintf(err, err_size, "%s", message);
    }
}

static void set_errno_error(char *err, size_t err_size, const char *context) {
    if (err && err_size > 0u) {
        snprintf(err, err_size, "%s: %s", context, strerror(errno));
    }
}

static int dup_string(const char *value, char **out, char *err, size_t err_size) {
    size_t length;
    *out = NULL;
    if (!value) {
        return 0;
    }
    length = strlen(value);
    *out = malloc(length + 1u);
    if (!*out) {
        set_errno_error(err, err_size, "malloc");
        return -1;
    }
    memcpy(*out, value, length + 1u);
    return 0;
}

static void free_job(ai_job_entry_t *entry) {
    free(entry->job_id);
    free(entry->name);
    free(entry->model_path);
    free(entry->model_type);
    free(entry->class_filter);
    free(entry->model_path_2);
    free(entry->model_type_2);
    free(entry->transform_data);
    free(entry->runtime.state);
    free(entry->runtime.last_error);
    memset(entry, 0, sizeof(*entry));
}

static int copy_job(const ai_job_entry_t *src, ai_job_entry_t *dst, char *err, size_t err_size) {
    memset(dst, 0, sizeof(*dst));
    dst->camera_id = src->camera_id;
    dst->enabled = src->enabled;
    dst->primary_conf = src->primary_conf;
    dst->secondary_conf = src->secondary_conf;
    dst->runtime.running = src->runtime.running;
    dst->runtime.pid = src->runtime.pid;
    dst->runtime.updated_at_epoch_ms = src->runtime.updated_at_epoch_ms;
    if (dup_string(src->job_id, &dst->job_id, err, err_size) < 0 ||
        dup_string(src->name, &dst->name, err, err_size) < 0 ||
        dup_string(src->model_path, &dst->model_path, err, err_size) < 0 ||
        dup_string(src->model_type, &dst->model_type, err, err_size) < 0 ||
        dup_string(src->class_filter, &dst->class_filter, err, err_size) < 0 ||
        dup_string(src->model_path_2, &dst->model_path_2, err, err_size) < 0 ||
        dup_string(src->model_type_2, &dst->model_type_2, err, err_size) < 0 ||
        dup_string(src->transform_data, &dst->transform_data, err, err_size) < 0 ||
        dup_string(src->runtime.state, &dst->runtime.state, err, err_size) < 0 ||
        dup_string(src->runtime.last_error, &dst->runtime.last_error, err, err_size) < 0) {
        free_job(dst);
        return -1;
    }
    return 0;
}

static int validate_job(const ai_job_entry_t *entry, char *err, size_t err_size) {
    if (!entry->job_id || entry->job_id[0] == '\0') {
        set_error(err, err_size, "job_id is required");
        return -1;
    }
    if (!entry->name || entry->name[0] == '\0') {
        set_error(err, err_size, "name is required");
        return -1;
    }
    if (entry->camera_id <= 0) {
        set_error(err, err_size, "camera_id must be > 0");
        return -1;
    }
    if (entry->primary_conf < 0.0 || entry->primary_conf > 1.0) {
        set_error(err, err_size, "primary_conf must be between 0 and 1");
        return -1;
    }
    if (entry->secondary_conf < 0.0 || entry->secondary_conf > 1.0) {
        set_error(err, err_size, "secondary_conf must be between 0 and 1");
        return -1;
    }
    if (!entry->model_path || entry->model_path[0] == '\0') {
        set_error(err, err_size, "model_path is required");
        return -1;
    }
    if (!entry->model_type || entry->model_type[0] == '\0') {
        set_error(err, err_size, "model_type is required");
        return -1;
    }
    if ((entry->model_path_2 && !entry->model_type_2) ||
        (!entry->model_path_2 && entry->model_type_2)) {
        set_error(err, err_size, "model_path_2 and model_type_2 must be provided together");
        return -1;
    }
    return 0;
}

void ai_job_db_init(ai_job_list_t *list) {
    memset(list, 0, sizeof(*list));
}

void ai_job_db_free(ai_job_list_t *list) {
    size_t i;
    if (!list) {
        return;
    }
    for (i = 0; i < list->count; ++i) {
        free_job(&list->items[i]);
    }
    free(list->items);
    list->items = NULL;
    list->count = 0u;
}

int ai_job_db_find_index(const ai_job_list_t *list, const char *job_id) {
    size_t i;
    for (i = 0; i < list->count; ++i) {
        if (list->items[i].job_id && strcmp(list->items[i].job_id, job_id) == 0) {
            return (int)i;
        }
    }
    return -1;
}

int ai_job_db_load(const char *path, ai_job_list_t *list, char *err, size_t err_size) {
    struct json_object *root = NULL;
    size_t i;

    ai_job_db_init(list);
    root = json_object_from_file(path);
    if (!root) {
        if (errno == ENOENT) {
            return 0;
        }
        set_errno_error(err, err_size, "json_object_from_file");
        return -1;
    }
    if (!json_object_is_type(root, json_type_array)) {
        json_object_put(root);
        set_error(err, err_size, "ai job database must be a JSON array");
        return -1;
    }

    for (i = 0; i < json_object_array_length(root); ++i) {
        struct json_object *item = json_object_array_get_idx(root, (int)i);
        struct json_object *tmp = NULL;
        ai_job_entry_t job;
        ai_job_entry_t *items;

        memset(&job, 0, sizeof(job));
        job.enabled = 1;
        job.primary_conf = 0.25;
        job.secondary_conf = 0.25;

        if (json_object_object_get_ex(item, "job_id", &tmp) && json_object_get_string(tmp)) {
            job.job_id = (char *)json_object_get_string(tmp);
        }
        if (json_object_object_get_ex(item, "name", &tmp) && json_object_get_string(tmp)) {
            job.name = (char *)json_object_get_string(tmp);
        }
        if (json_object_object_get_ex(item, "camera_id", &tmp)) {
            job.camera_id = json_object_get_int(tmp);
        }
        if (json_object_object_get_ex(item, "enabled", &tmp)) {
            job.enabled = json_object_get_boolean(tmp) ? 1 : 0;
        }
        if (json_object_object_get_ex(item, "primary_conf", &tmp)) {
            job.primary_conf = json_object_get_double(tmp);
        }
        if (json_object_object_get_ex(item, "secondary_conf", &tmp)) {
            job.secondary_conf = json_object_get_double(tmp);
        }
        if (json_object_object_get_ex(item, "model_path", &tmp) && json_object_get_string(tmp)) {
            job.model_path = (char *)json_object_get_string(tmp);
        }
        if (json_object_object_get_ex(item, "model_type", &tmp) && json_object_get_string(tmp)) {
            job.model_type = (char *)json_object_get_string(tmp);
        }
        if (json_object_object_get_ex(item, "class_filter", &tmp) && json_object_get_string(tmp)) {
            job.class_filter = (char *)json_object_get_string(tmp);
        }
        if (json_object_object_get_ex(item, "model_path_2", &tmp) && json_object_get_string(tmp) &&
            json_object_get_string(tmp)[0] != '\0') {
            job.model_path_2 = (char *)json_object_get_string(tmp);
        }
        if (json_object_object_get_ex(item, "model_type_2", &tmp) && json_object_get_string(tmp) &&
            json_object_get_string(tmp)[0] != '\0') {
            job.model_type_2 = (char *)json_object_get_string(tmp);
        }
        if (json_object_object_get_ex(item, "transform_data", &tmp) && json_object_get_string(tmp) &&
            json_object_get_string(tmp)[0] != '\0') {
            job.transform_data = (char *)json_object_get_string(tmp);
        }
        if (json_object_object_get_ex(item, "runtime", &tmp) && json_object_is_type(tmp, json_type_object)) {
            struct json_object *rt = NULL;
            if (json_object_object_get_ex(tmp, "state", &rt) && json_object_get_string(rt)) {
                job.runtime.state = (char *)json_object_get_string(rt);
            }
            if (json_object_object_get_ex(tmp, "running", &rt)) {
                job.runtime.running = json_object_get_boolean(rt);
            }
            if (json_object_object_get_ex(tmp, "pid", &rt)) {
                job.runtime.pid = json_object_get_int(rt);
            }
            if (json_object_object_get_ex(tmp, "last_error", &rt) && json_object_get_string(rt)) {
                job.runtime.last_error = (char *)json_object_get_string(rt);
            }
            if (json_object_object_get_ex(tmp, "updated_at_epoch_ms", &rt)) {
                job.runtime.updated_at_epoch_ms = (int64_t)json_object_get_int64(rt);
            }
        }

        items = realloc(list->items, sizeof(*items) * (list->count + 1u));
        if (!items) {
            json_object_put(root);
            ai_job_db_free(list);
            set_errno_error(err, err_size, "realloc");
            return -1;
        }
        list->items = items;
        if (copy_job(&job, &list->items[list->count], err, err_size) < 0) {
            json_object_put(root);
            ai_job_db_free(list);
            return -1;
        }
        list->count += 1u;
    }

    json_object_put(root);
    return 0;
}

int ai_job_db_save(const char *path, const ai_job_list_t *list, char *err, size_t err_size) {
    char tmp_path[512];
    FILE *fp;
    struct json_object *root = json_object_new_array();
    const char *json_str;

    if (!root) {
        set_errno_error(err, err_size, "json_object_new_array");
        return -1;
    }
    for (size_t i = 0; i < list->count; ++i) {
        struct json_object *item = json_object_new_object();
        struct json_object *runtime = json_object_new_object();
        json_object_object_add(item, "job_id", json_object_new_string(list->items[i].job_id ? list->items[i].job_id : ""));
        json_object_object_add(item, "name", json_object_new_string(list->items[i].name ? list->items[i].name : ""));
        json_object_object_add(item, "camera_id", json_object_new_int(list->items[i].camera_id));
        json_object_object_add(item, "enabled", json_object_new_boolean(list->items[i].enabled));
        json_object_object_add(item, "primary_conf", json_object_new_double(list->items[i].primary_conf));
        json_object_object_add(item, "secondary_conf", json_object_new_double(list->items[i].secondary_conf));
        json_object_object_add(item, "model_path", json_object_new_string(list->items[i].model_path ? list->items[i].model_path : ""));
        json_object_object_add(item, "model_type", json_object_new_string(list->items[i].model_type ? list->items[i].model_type : ""));
        json_object_object_add(item, "class_filter", json_object_new_string(list->items[i].class_filter ? list->items[i].class_filter : "all"));
        if (list->items[i].model_path_2) {
            json_object_object_add(item, "model_path_2", json_object_new_string(list->items[i].model_path_2));
        }
        if (list->items[i].model_type_2) {
            json_object_object_add(item, "model_type_2", json_object_new_string(list->items[i].model_type_2));
        }
        if (list->items[i].transform_data) {
            json_object_object_add(item, "transform_data", json_object_new_string(list->items[i].transform_data));
        }
        json_object_object_add(runtime, "state", json_object_new_string(list->items[i].runtime.state ? list->items[i].runtime.state : "idle"));
        json_object_object_add(runtime, "running", json_object_new_boolean(list->items[i].runtime.running));
        json_object_object_add(runtime, "pid", json_object_new_int(list->items[i].runtime.pid));
        json_object_object_add(runtime, "last_error", json_object_new_string(list->items[i].runtime.last_error ? list->items[i].runtime.last_error : ""));
        json_object_object_add(runtime, "updated_at_epoch_ms", json_object_new_int64(list->items[i].runtime.updated_at_epoch_ms));
        json_object_object_add(item, "runtime", runtime);
        json_object_array_add(root, item);
    }

    if (snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path) >= (int)sizeof(tmp_path)) {
        json_object_put(root);
        set_error(err, err_size, "path too long");
        return -1;
    }
    fp = fopen(tmp_path, "wb");
    if (!fp) {
        json_object_put(root);
        set_errno_error(err, err_size, "fopen");
        return -1;
    }
    json_str = json_object_to_json_string_ext(root, JSON_C_TO_STRING_PRETTY);
    if (fwrite(json_str, 1, strlen(json_str), fp) != strlen(json_str) ||
        fwrite("\n", 1, 1, fp) != 1u) {
        fclose(fp);
        unlink(tmp_path);
        json_object_put(root);
        set_errno_error(err, err_size, "fwrite");
        return -1;
    }
    fclose(fp);
    json_object_put(root);
    if (rename(tmp_path, path) != 0) {
        unlink(tmp_path);
        set_errno_error(err, err_size, "rename");
        return -1;
    }
    return 0;
}

int ai_job_db_add(ai_job_list_t *list, const ai_job_entry_t *entry, char *err, size_t err_size) {
    ai_job_entry_t *items;

    if (validate_job(entry, err, err_size) < 0) {
        return -1;
    }
    if (ai_job_db_find_index(list, entry->job_id) >= 0) {
        set_error(err, err_size, "job_id already exists");
        return -1;
    }
    items = realloc(list->items, sizeof(*items) * (list->count + 1u));
    if (!items) {
        set_errno_error(err, err_size, "realloc");
        return -1;
    }
    list->items = items;
    if (copy_job(entry, &list->items[list->count], err, err_size) < 0) {
        return -1;
    }
    list->count += 1u;
    return 0;
}

int ai_job_db_update(ai_job_list_t *list, const char *job_id, const ai_job_entry_t *entry, char *err, size_t err_size) {
    int index = ai_job_db_find_index(list, job_id);
    ai_job_entry_t replacement;
    ai_job_entry_t source;

    if (index < 0) {
        set_error(err, err_size, "ai job not found");
        return -1;
    }
    if (validate_job(entry, err, err_size) < 0) {
        return -1;
    }
    memset(&source, 0, sizeof(source));
    memset(&replacement, 0, sizeof(replacement));
    source.job_id = list->items[index].job_id;
    source.name = entry->name;
    source.camera_id = entry->camera_id;
    source.enabled = list->items[index].enabled;
    source.model_path = entry->model_path;
    source.model_type = entry->model_type;
    source.class_filter = entry->class_filter;
    source.model_path_2 = entry->model_path_2;
    source.model_type_2 = entry->model_type_2;
    source.transform_data = entry->transform_data;
    source.runtime = list->items[index].runtime;
    if (copy_job(&source, &replacement, err, err_size) < 0) {
        return -1;
    }
    free_job(&list->items[index]);
    list->items[index] = replacement;
    return 0;
}

int ai_job_db_delete(ai_job_list_t *list, const char *job_id, char *err, size_t err_size) {
    int index = ai_job_db_find_index(list, job_id);
    size_t move_count;
    if (index < 0) {
        set_error(err, err_size, "ai job not found");
        return -1;
    }
    free_job(&list->items[index]);
    move_count = list->count - (size_t)index - 1u;
    if (move_count > 0u) {
        memmove(&list->items[index], &list->items[index + 1], move_count * sizeof(*list->items));
    }
    list->count -= 1u;
    if (list->count == 0u) {
        free(list->items);
        list->items = NULL;
    }
    return 0;
}

int ai_job_db_set_enabled(ai_job_list_t *list, const char *job_id, int enabled, char *err, size_t err_size) {
    int index = ai_job_db_find_index(list, job_id);
    if (index < 0) {
        set_error(err, err_size, "ai job not found");
        return -1;
    }
    list->items[index].enabled = enabled ? 1 : 0;
    return 0;
}

int ai_job_db_set_runtime(ai_job_list_t *list, const char *job_id, const ai_job_runtime_t *runtime, char *err, size_t err_size) {
    int index = ai_job_db_find_index(list, job_id);
    char *state_copy = NULL;
    char *error_copy = NULL;
    if (index < 0) {
        set_error(err, err_size, "ai job not found");
        return -1;
    }
    if (dup_string(runtime->state, &state_copy, err, err_size) < 0 ||
        dup_string(runtime->last_error, &error_copy, err, err_size) < 0) {
        free(state_copy);
        free(error_copy);
        return -1;
    }
    free(list->items[index].runtime.state);
    free(list->items[index].runtime.last_error);
    list->items[index].runtime.state = state_copy;
    list->items[index].runtime.running = runtime->running;
    list->items[index].runtime.pid = runtime->pid;
    list->items[index].runtime.last_error = error_copy;
    list->items[index].runtime.updated_at_epoch_ms = runtime->updated_at_epoch_ms;
    return 0;
}
