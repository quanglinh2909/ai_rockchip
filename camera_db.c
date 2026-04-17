#include "camera_db.h"

#include <errno.h>
#include <json-c/json.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void set_error(char *err, size_t err_size, const char *message) {
    if (err && err_size > 0) {
        snprintf(err, err_size, "%s", message);
    }
}

static pthread_mutex_t g_camera_db_file_mutex = PTHREAD_MUTEX_INITIALIZER;

void camera_db_global_lock(void) {
    pthread_mutex_lock(&g_camera_db_file_mutex);
}

void camera_db_global_unlock(void) {
    pthread_mutex_unlock(&g_camera_db_file_mutex);
}

static void set_errno_error(char *err, size_t err_size, const char *context) {
    if (err && err_size > 0) {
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

static void free_entry(camera_entry_t *entry) {
    free(entry->name);
    free(entry->uri);
    free(entry->codec);
    free(entry->runtime.state);
    free(entry->runtime.last_error);
    memset(entry, 0, sizeof(*entry));
}

static int copy_entry(const camera_entry_t *src, camera_entry_t *dst, char *err, size_t err_size) {
    memset(dst, 0, sizeof(*dst));
    dst->id = src->id;
    dst->enabled = src->enabled;
    if (dup_string(src->name, &dst->name, err, err_size) < 0) {
        free_entry(dst);
        return -1;
    }
    if (dup_string(src->uri, &dst->uri, err, err_size) < 0) {
        free_entry(dst);
        return -1;
    }
    if (dup_string(src->codec, &dst->codec, err, err_size) < 0) {
        free_entry(dst);
        return -1;
    }
    if (dup_string(src->runtime.state, &dst->runtime.state, err, err_size) < 0) {
        free_entry(dst);
        return -1;
    }
    dst->runtime.connected = src->runtime.connected;
    dst->runtime.reconnect_attempts = src->runtime.reconnect_attempts;
    dst->runtime.produced_frames = src->runtime.produced_frames;
    if (dup_string(src->runtime.last_error, &dst->runtime.last_error, err, err_size) < 0) {
        free_entry(dst);
        return -1;
    }
    dst->runtime.updated_at_epoch_ms = src->runtime.updated_at_epoch_ms;
    return 0;
}

static int ensure_capacity_append(camera_list_t *list, const camera_entry_t *entry, char *err, size_t err_size) {
    camera_entry_t *items = realloc(list->items, sizeof(*items) * (list->count + 1u));
    if (!items) {
        set_errno_error(err, err_size, "realloc");
        return -1;
    }
    list->items = items;
    if (copy_entry(entry, &list->items[list->count], err, err_size) < 0) {
        return -1;
    }
    list->count += 1u;
    return 0;
}

static int validate_entry(const camera_entry_t *entry, char *err, size_t err_size) {
    if (!entry->name || entry->name[0] == '\0') {
        set_error(err, err_size, "name is required");
        return -1;
    }
    if (!entry->uri || entry->uri[0] == '\0') {
        set_error(err, err_size, "uri is required");
        return -1;
    }
    return 0;
}

void camera_db_init(camera_list_t *list) {
    memset(list, 0, sizeof(*list));
}

void camera_db_free(camera_list_t *list) {
    size_t i;
    if (!list) {
        return;
    }
    for (i = 0; i < list->count; ++i) {
        free_entry(&list->items[i]);
    }
    free(list->items);
    list->items = NULL;
    list->count = 0;
}

int camera_db_find_index(const camera_list_t *list, int id) {
    size_t i;
    for (i = 0; i < list->count; ++i) {
        if (list->items[i].id == id) {
            return (int)i;
        }
    }
    return -1;
}

int camera_db_next_id(const camera_list_t *list) {
    int next_id = 1;
    size_t i;
    for (i = 0; i < list->count; ++i) {
        if (list->items[i].id >= next_id) {
            next_id = list->items[i].id + 1;
        }
    }
    return next_id;
}

int camera_db_load(const char *path, camera_list_t *list, char *err, size_t err_size) {
    struct json_object *root = NULL;
    size_t i;

    camera_db_init(list);
    root = json_object_from_file(path);
    if (!root) {
        if (errno == ENOENT) {
            return 0;
        }
        set_errno_error(err, err_size, "json_object_from_file");
        return -1;
    }
    if (!json_object_is_type(root, json_type_array)) {
        set_error(err, err_size, "camera database must be a JSON array");
        json_object_put(root);
        return -1;
    }

    for (i = 0; i < json_object_array_length(root); ++i) {
        struct json_object *item = json_object_array_get_idx(root, (int)i);
        struct json_object *id_obj = NULL;
        struct json_object *name_obj = NULL;
        struct json_object *uri_obj = NULL;
        struct json_object *codec_obj = NULL;
        struct json_object *runtime_obj = NULL;
        camera_entry_t entry;

        memset(&entry, 0, sizeof(entry));
        if (!json_object_object_get_ex(item, "id", &id_obj) ||
            !json_object_object_get_ex(item, "name", &name_obj) ||
            !json_object_object_get_ex(item, "uri", &uri_obj)) {
            set_error(err, err_size, "camera entry requires id, name, uri");
            json_object_put(root);
            camera_db_free(list);
            return -1;
        }

        entry.id = json_object_get_int(id_obj);
        entry.enabled = 1;
        entry.name = (char *)json_object_get_string(name_obj);
        entry.uri = (char *)json_object_get_string(uri_obj);
        if (json_object_object_get_ex(item, "codec", &codec_obj) &&
            json_object_get_string(codec_obj) != NULL &&
            json_object_get_string(codec_obj)[0] != '\0') {
            entry.codec = (char *)json_object_get_string(codec_obj);
        }
        {
            struct json_object *enabled_obj = NULL;
            if (json_object_object_get_ex(item, "enabled", &enabled_obj)) {
                entry.enabled = json_object_get_boolean(enabled_obj) ? 1 : 0;
            }
        }
        if (json_object_object_get_ex(item, "runtime", &runtime_obj) &&
            json_object_is_type(runtime_obj, json_type_object)) {
            struct json_object *tmp = NULL;
            if (json_object_object_get_ex(runtime_obj, "state", &tmp) &&
                json_object_get_string(tmp) != NULL) {
                entry.runtime.state = (char *)json_object_get_string(tmp);
            }
            if (json_object_object_get_ex(runtime_obj, "connected", &tmp)) {
                entry.runtime.connected = json_object_get_boolean(tmp);
            }
            if (json_object_object_get_ex(runtime_obj, "reconnect_attempts", &tmp)) {
                entry.runtime.reconnect_attempts = (uint32_t)json_object_get_int(tmp);
            }
            if (json_object_object_get_ex(runtime_obj, "produced_frames", &tmp)) {
                entry.runtime.produced_frames = (uint64_t)json_object_get_int64(tmp);
            }
            if (json_object_object_get_ex(runtime_obj, "last_error", &tmp) &&
                json_object_get_string(tmp) != NULL) {
                entry.runtime.last_error = (char *)json_object_get_string(tmp);
            }
            if (json_object_object_get_ex(runtime_obj, "updated_at_epoch_ms", &tmp)) {
                entry.runtime.updated_at_epoch_ms = (int64_t)json_object_get_int64(tmp);
            }
        }

        if (ensure_capacity_append(list, &entry, err, err_size) < 0) {
            json_object_put(root);
            camera_db_free(list);
            return -1;
        }
    }

    json_object_put(root);
    return 0;
}

char *camera_db_to_json(const camera_list_t *list, int pretty, char *err, size_t err_size) {
    struct json_object *root = json_object_new_array();
    size_t i;
    const char *json_str;
    char *copy;

    if (!root) {
        set_errno_error(err, err_size, "json_object_new_array");
        return NULL;
    }

    for (i = 0; i < list->count; ++i) {
        struct json_object *item = json_object_new_object();
        if (!item) {
            json_object_put(root);
            set_errno_error(err, err_size, "json_object_new_object");
            return NULL;
        }
        json_object_object_add(item, "id", json_object_new_int(list->items[i].id));
        json_object_object_add(item, "name", json_object_new_string(list->items[i].name ? list->items[i].name : ""));
        json_object_object_add(item, "uri", json_object_new_string(list->items[i].uri ? list->items[i].uri : ""));
        json_object_object_add(item, "enabled", json_object_new_boolean(list->items[i].enabled));
        if (list->items[i].codec && list->items[i].codec[0] != '\0') {
            json_object_object_add(item, "codec", json_object_new_string(list->items[i].codec));
        }
        if (list->items[i].runtime.state ||
            list->items[i].runtime.connected ||
            list->items[i].runtime.reconnect_attempts ||
            list->items[i].runtime.produced_frames ||
            (list->items[i].runtime.last_error && list->items[i].runtime.last_error[0] != '\0') ||
            list->items[i].runtime.updated_at_epoch_ms) {
            struct json_object *runtime = json_object_new_object();
            json_object_object_add(runtime, "state", json_object_new_string(list->items[i].runtime.state ? list->items[i].runtime.state : "idle"));
            json_object_object_add(runtime, "connected", json_object_new_boolean(list->items[i].runtime.connected));
            json_object_object_add(runtime, "reconnect_attempts", json_object_new_int((int)list->items[i].runtime.reconnect_attempts));
            json_object_object_add(runtime, "produced_frames", json_object_new_int64((int64_t)list->items[i].runtime.produced_frames));
            json_object_object_add(runtime, "last_error", json_object_new_string(list->items[i].runtime.last_error ? list->items[i].runtime.last_error : ""));
            json_object_object_add(runtime, "updated_at_epoch_ms", json_object_new_int64(list->items[i].runtime.updated_at_epoch_ms));
            json_object_object_add(item, "runtime", runtime);
        }
        json_object_array_add(root, item);
    }

    json_str = json_object_to_json_string_ext(root, pretty ? JSON_C_TO_STRING_PRETTY : JSON_C_TO_STRING_PLAIN);
    if (dup_string(json_str ? json_str : "[]", &copy, err, err_size) < 0) {
        json_object_put(root);
        return NULL;
    }
    json_object_put(root);
    return copy;
}

int camera_db_save(const char *path, const camera_list_t *list, char *err, size_t err_size) {
    char tmp_path[512];
    char *json = NULL;
    FILE *fp = NULL;
    size_t json_len;

    if (snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path) >= (int)sizeof(tmp_path)) {
        set_error(err, err_size, "path too long");
        return -1;
    }

    json = camera_db_to_json(list, 1, err, err_size);
    if (!json) {
        return -1;
    }

    fp = fopen(tmp_path, "wb");
    if (!fp) {
        free(json);
        set_errno_error(err, err_size, "fopen");
        return -1;
    }

    json_len = strlen(json);
    if (fwrite(json, 1, json_len, fp) != json_len || fwrite("\n", 1, 1, fp) != 1u) {
        fclose(fp);
        unlink(tmp_path);
        free(json);
        set_errno_error(err, err_size, "fwrite");
        return -1;
    }
    if (fclose(fp) != 0) {
        unlink(tmp_path);
        free(json);
        set_errno_error(err, err_size, "fclose");
        return -1;
    }
    if (rename(tmp_path, path) != 0) {
        unlink(tmp_path);
        free(json);
        set_errno_error(err, err_size, "rename");
        return -1;
    }

    free(json);
    return 0;
}

int camera_db_add(camera_list_t *list, const camera_entry_t *entry, int auto_assign_id, char *err, size_t err_size) {
    camera_entry_t tmp;

    if (validate_entry(entry, err, err_size) < 0) {
        return -1;
    }

    tmp = *entry;
    tmp.enabled = 1;
    if (auto_assign_id || tmp.id <= 0) {
        tmp.id = camera_db_next_id(list);
    } else if (camera_db_find_index(list, tmp.id) >= 0) {
        set_error(err, err_size, "camera id already exists");
        return -1;
    }

    return ensure_capacity_append(list, &tmp, err, err_size);
}

int camera_db_update(camera_list_t *list, int id, const camera_entry_t *entry, char *err, size_t err_size) {
    int index = camera_db_find_index(list, id);
    camera_entry_t source;
    camera_entry_t replacement;

    if (index < 0) {
        set_error(err, err_size, "camera not found");
        return -1;
    }
    if (validate_entry(entry, err, err_size) < 0) {
        return -1;
    }

    memset(&source, 0, sizeof(source));
    memset(&replacement, 0, sizeof(replacement));
    source.id = id;
    source.enabled = list->items[index].enabled;
    source.name = entry->name;
    source.uri = entry->uri;
    source.codec = entry->codec;
    source.runtime = list->items[index].runtime;

    if (copy_entry(&source, &replacement, err, err_size) < 0) {
        return -1;
    }
    free_entry(&list->items[index]);
    list->items[index] = replacement;
    return 0;
}

int camera_db_delete(camera_list_t *list, int id, char *err, size_t err_size) {
    int index = camera_db_find_index(list, id);
    size_t move_count;

    if (index < 0) {
        set_error(err, err_size, "camera not found");
        return -1;
    }

    free_entry(&list->items[index]);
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

int camera_db_set_runtime(camera_list_t *list, int id, const camera_runtime_t *runtime, char *err, size_t err_size) {
    int index = camera_db_find_index(list, id);
    char *state_copy = NULL;
    char *error_copy = NULL;

    if (index < 0) {
        set_error(err, err_size, "camera not found");
        return -1;
    }
    if (dup_string(runtime->state, &state_copy, err, err_size) < 0) {
        return -1;
    }
    if (dup_string(runtime->last_error, &error_copy, err, err_size) < 0) {
        free(state_copy);
        return -1;
    }

    free(list->items[index].runtime.state);
    free(list->items[index].runtime.last_error);
    list->items[index].runtime.state = state_copy;
    list->items[index].runtime.connected = runtime->connected;
    list->items[index].runtime.reconnect_attempts = runtime->reconnect_attempts;
    list->items[index].runtime.produced_frames = runtime->produced_frames;
    list->items[index].runtime.last_error = error_copy;
    list->items[index].runtime.updated_at_epoch_ms = runtime->updated_at_epoch_ms;
    return 0;
}

int camera_db_set_enabled(camera_list_t *list, int id, int enabled, char *err, size_t err_size) {
    int index = camera_db_find_index(list, id);

    if (index < 0) {
        set_error(err, err_size, "camera not found");
        return -1;
    }
    list->items[index].enabled = enabled ? 1 : 0;
    return 0;
}
