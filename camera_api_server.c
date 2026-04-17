#define _GNU_SOURCE

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <poll.h>
#include <sys/wait.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <dirent.h>
#include <unistd.h>

#include <json-c/json.h>

#include "camera_db.h"
#include "ai_job_db.h"
#include "producer_service.h"

#define MAX_REQUEST_SIZE (256 * 1024)

typedef struct {
    const char *host;
    uint16_t port;
    const char *db_path;
    const char *status_path;
    const char *ai_jobs_path;
    const char *ai_binary_path;
    const char *weights_dir;
    const char *ui_path;
    int auto_start_producer;
} app_config_t;

typedef struct {
    char method[8];
    char path[256];
    char *body;
    size_t body_len;
} http_request_t;

static volatile sig_atomic_t g_running = 1;
static pthread_mutex_t g_producer_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_ai_mutex = PTHREAD_MUTEX_INITIALIZER;

typedef struct {
    int id;
    char *name;
    char *uri;
    pthread_t thread;
    atomic_bool stop_requested;
    bool thread_started;
} camera_worker_t;

typedef struct {
    camera_worker_t **items;
    size_t count;
    char *status_path;
} producer_manager_t;

static producer_manager_t g_producer_manager;

typedef struct {
    char *job_id;
    int camera_id;
    pid_t pid;
    char log_path[256];
} ai_worker_t;

typedef struct {
    ai_worker_t **items;
    size_t count;
} ai_manager_t;

static ai_manager_t g_ai_manager;

static void build_ai_log_path(const char *job_id, char *buffer, size_t buffer_size) {
    snprintf(buffer, buffer_size, "/tmp/ai_job_%s.log", job_id ? job_id : "unknown");
}

static void read_last_log_line(const char *path, char *buffer, size_t buffer_size) {
    FILE *fp;
    char line[512];

    if (!buffer || buffer_size == 0u) {
        return;
    }
    buffer[0] = '\0';
    if (!path) {
        return;
    }

    fp = fopen(path, "r");
    if (!fp) {
        return;
    }
    while (fgets(line, sizeof(line), fp)) {
        size_t len = strlen(line);
        while (len > 0u && (line[len - 1u] == '\n' || line[len - 1u] == '\r')) {
            line[--len] = '\0';
        }
        if (len > 0u) {
            snprintf(buffer, buffer_size, "%s", line);
        }
    }
    fclose(fp);
}

static void on_signal(int signum) {
    (void)signum;
    g_running = 0;
}

static void usage(const char *argv0) {
    fprintf(stderr,
            "Usage: %s [--host 0.0.0.0] [--port 8080] [--config cameras.json] [--status-file cameras.json] [--ai-jobs ai_jobs.json] [--ai-binary ./ai/rk_rgb_detect_ai] [--weights-dir ./weights] [--ui camera_admin.html] [--no-producer]\n",
            argv0);
}

static int parse_args(int argc, char **argv, app_config_t *cfg) {
    static const struct option options[] = {
        {"host", required_argument, NULL, 'h'},
        {"port", required_argument, NULL, 'p'},
        {"config", required_argument, NULL, 'c'},
        {"status-file", required_argument, NULL, 's'},
        {"ai-jobs", required_argument, NULL, 'j'},
        {"ai-binary", required_argument, NULL, 'a'},
        {"weights-dir", required_argument, NULL, 'w'},
        {"ui", required_argument, NULL, 'u'},
        {"no-producer", no_argument, NULL, 'n'},
        {"help", no_argument, NULL, '?'},
        {0, 0, 0, 0},
    };
    int opt;

    cfg->host = "0.0.0.0";
    cfg->port = 8080;
    cfg->db_path = "cameras.json";
    cfg->status_path = NULL;
    cfg->ai_jobs_path = "ai_jobs.json";
    cfg->ai_binary_path = "./ai/rk_rgb_detect_ai";
    cfg->weights_dir = "./weights";
    cfg->ui_path = "camera_admin.html";
    cfg->auto_start_producer = 1;

    while ((opt = getopt_long(argc, argv, "h:p:c:s:j:a:w:u:n?", options, NULL)) != -1) {
        switch (opt) {
            case 'h':
                cfg->host = optarg;
                break;
            case 'p':
                cfg->port = (uint16_t)strtoul(optarg, NULL, 10);
                break;
            case 'c':
                cfg->db_path = optarg;
                break;
            case 's':
                cfg->status_path = optarg;
                break;
            case 'j':
                cfg->ai_jobs_path = optarg;
                break;
            case 'a':
                cfg->ai_binary_path = optarg;
                break;
            case 'w':
                cfg->weights_dir = optarg;
                break;
            case 'u':
                cfg->ui_path = optarg;
                break;
            case 'n':
                cfg->auto_start_producer = 0;
                break;
            case '?':
            default:
                usage(argv[0]);
                return -1;
        }
    }
    if (!cfg->status_path) {
        cfg->status_path = cfg->db_path;
    }
    return 0;
}

static const char *status_text(int status) {
    switch (status) {
        case 200: return "OK";
        case 201: return "Created";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 409: return "Conflict";
        case 500: return "Internal Server Error";
        default: return "OK";
    }
}

static int send_all(int fd, const void *data, size_t length) {
    const uint8_t *ptr = (const uint8_t *)data;
    while (length > 0u) {
        ssize_t sent = send(fd, ptr, length, 0);
        if (sent < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        ptr += (size_t)sent;
        length -= (size_t)sent;
    }
    return 0;
}

static char *dup_cstr(const char *value) {
    size_t length;
    char *copy;
    if (!value) {
        return NULL;
    }
    length = strlen(value);
    copy = malloc(length + 1u);
    if (!copy) {
        return NULL;
    }
    memcpy(copy, value, length + 1u);
    return copy;
}

static int64_t now_epoch_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (int64_t)ts.tv_sec * 1000LL + (int64_t)ts.tv_nsec / 1000000LL;
}

static int find_worker_index_locked(int camera_id) {
    size_t i;
    for (i = 0; i < g_producer_manager.count; ++i) {
        if (g_producer_manager.items[i] && g_producer_manager.items[i]->id == camera_id) {
            return (int)i;
        }
    }
    return -1;
}

static void *camera_worker_thread_main(void *opaque) {
    camera_worker_t *worker = (camera_worker_t *)opaque;
    int rc;

    fprintf(stdout, "Starting camera worker id=%d name=%s\n", worker->id, worker->name ? worker->name : "");
    rc = rkmpp_rgb_producer_run_single_camera_service(
        worker->uri,
        worker->id,
        worker->name,
        g_producer_manager.status_path,
        &worker->stop_requested
    );
    fprintf(stdout, "Camera worker id=%d exited with code %d\n", worker->id, rc);
    return NULL;
}

static int start_camera_worker_locked(const camera_entry_t *entry) {
    camera_worker_t **items;
    camera_worker_t *worker;

    if (find_worker_index_locked(entry->id) >= 0) {
        return 0;
    }

    items = realloc(g_producer_manager.items, sizeof(*items) * (g_producer_manager.count + 1u));
    if (!items) {
        return -1;
    }
    g_producer_manager.items = items;
    worker = calloc(1u, sizeof(*worker));
    if (!worker) {
        return -1;
    }
    worker->id = entry->id;
    worker->name = dup_cstr(entry->name);
    worker->uri = dup_cstr(entry->uri);
    atomic_init(&worker->stop_requested, false);
    if (!worker->name || !worker->uri) {
        free(worker->name);
        free(worker->uri);
        free(worker);
        return -1;
    }
    if (pthread_create(&worker->thread, NULL, camera_worker_thread_main, worker) != 0) {
        free(worker->name);
        free(worker->uri);
        free(worker);
        return -1;
    }
    worker->thread_started = true;
    g_producer_manager.items[g_producer_manager.count] = worker;
    g_producer_manager.count += 1u;
    return 0;
}

static int stop_camera_worker_locked(int camera_id) {
    int index = find_worker_index_locked(camera_id);
    size_t move_count;
    camera_worker_t *worker;

    if (index < 0) {
        return 0;
    }

    worker = g_producer_manager.items[index];
    if (worker->thread_started) {
        atomic_store_explicit(&worker->stop_requested, true, memory_order_release);
        pthread_join(worker->thread, NULL);
    }
    free(worker->name);
    free(worker->uri);
    free(worker);

    move_count = g_producer_manager.count - (size_t)index - 1u;
    if (move_count > 0u) {
        memmove(&g_producer_manager.items[index], &g_producer_manager.items[index + 1], move_count * sizeof(*g_producer_manager.items));
    }
    g_producer_manager.count -= 1u;
    if (g_producer_manager.count == 0u) {
        free(g_producer_manager.items);
        g_producer_manager.items = NULL;
    }
    return 0;
}

static int restart_camera_worker_locked(const camera_entry_t *entry) {
    if (stop_camera_worker_locked(entry->id) < 0) {
        return -1;
    }
    return start_camera_worker_locked(entry);
}

static int start_all_camera_workers(const app_config_t *cfg) {
    camera_list_t list;
    char err[256];
    size_t i;

    if (!cfg->auto_start_producer) {
        return 0;
    }

    camera_db_global_lock();
    if (camera_db_load(cfg->db_path, &list, err, sizeof(err)) < 0) {
        camera_db_global_unlock();
        fprintf(stderr, "failed to load cameras for startup: %s\n", err);
        return -1;
    }
    camera_db_global_unlock();

    pthread_mutex_lock(&g_producer_mutex);
    free(g_producer_manager.status_path);
    g_producer_manager.status_path = dup_cstr(cfg->status_path);
    for (i = 0; i < list.count; ++i) {
        if (!list.items[i].enabled) {
            continue;
        }
        if (start_camera_worker_locked(&list.items[i]) < 0) {
            pthread_mutex_unlock(&g_producer_mutex);
            camera_db_free(&list);
            return -1;
        }
    }
    pthread_mutex_unlock(&g_producer_mutex);
    camera_db_free(&list);
    return 0;
}

static void stop_all_camera_workers(void) {
    pthread_mutex_lock(&g_producer_mutex);
    while (g_producer_manager.count > 0u) {
        stop_camera_worker_locked(g_producer_manager.items[0]->id);
    }
    free(g_producer_manager.status_path);
    g_producer_manager.status_path = NULL;
    pthread_mutex_unlock(&g_producer_mutex);
}

static int ai_job_db_update_runtime_persist_locked(const char *path,
                                                   const char *job_id,
                                                   const char *state,
                                                   int running,
                                                   pid_t pid,
                                                   const char *last_error) {
    ai_job_list_t list;
    ai_job_runtime_t runtime;
    char err[256];
    int rc;

    memset(&runtime, 0, sizeof(runtime));
    runtime.state = (char *)(state ? state : "idle");
    runtime.running = running ? 1 : 0;
    runtime.pid = (int)pid;
    runtime.last_error = (char *)(last_error ? last_error : "");
    runtime.updated_at_epoch_ms = now_epoch_ms();

    rc = ai_job_db_load(path, &list, err, sizeof(err));
    if (rc < 0) {
        fprintf(stderr, "failed to load ai_jobs for runtime update: %s\n", err);
        return -1;
    }
    rc = ai_job_db_set_runtime(&list, job_id, &runtime, err, sizeof(err));
    if (rc == 0) {
        rc = ai_job_db_save(path, &list, err, sizeof(err));
    }
    if (rc < 0) {
        fprintf(stderr, "failed to persist ai job runtime for %s: %s\n", job_id, err);
    }
    ai_job_db_free(&list);
    return rc;
}

static int find_ai_worker_index_locked(const char *job_id) {
    size_t i;
    for (i = 0; i < g_ai_manager.count; ++i) {
        if (g_ai_manager.items[i] && g_ai_manager.items[i]->job_id &&
            strcmp(g_ai_manager.items[i]->job_id, job_id) == 0) {
            return (int)i;
        }
    }
    return -1;
}

static int remove_ai_worker_index_locked(size_t index) {
    size_t move_count;
    ai_worker_t *worker;

    if (index >= g_ai_manager.count) {
        return -1;
    }
    worker = g_ai_manager.items[index];
    free(worker->job_id);
    free(worker);
    move_count = g_ai_manager.count - index - 1u;
    if (move_count > 0u) {
        memmove(&g_ai_manager.items[index],
                &g_ai_manager.items[index + 1u],
                move_count * sizeof(*g_ai_manager.items));
    }
    g_ai_manager.count -= 1u;
    if (g_ai_manager.count == 0u) {
        free(g_ai_manager.items);
        g_ai_manager.items = NULL;
    }
    return 0;
}

static int start_ai_worker_locked_impl(const app_config_t *cfg, const ai_job_entry_t *job, int do_reap);

static void reap_ai_workers_locked(const app_config_t *cfg) {
    size_t i = 0u;
    while (i < g_ai_manager.count) {
        int status = 0;
        pid_t pid = waitpid(g_ai_manager.items[i]->pid, &status, WNOHANG);
        if (pid == 0) {
            i += 1u;
            continue;
        }
        if (pid < 0) {
            if (errno == EINTR) {
                continue;
            }
            ai_job_db_update_runtime_persist_locked(cfg->ai_jobs_path,
                                                    g_ai_manager.items[i]->job_id,
                                                    "error",
                                                    0,
                                                    0,
                                                    strerror(errno));
            remove_ai_worker_index_locked(i);
            continue;
        }
        if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
            ai_job_db_update_runtime_persist_locked(cfg->ai_jobs_path,
                                                    g_ai_manager.items[i]->job_id,
                                                    "stopped",
                                                    0,
                                                    0,
                                                    "");
        } else {
            char message[128];
            char base_message[128];
            char log_tail[256];
            read_last_log_line(g_ai_manager.items[i]->log_path, log_tail, sizeof(log_tail));
            if (WIFSIGNALED(status)) {
                snprintf(base_message, sizeof(base_message), "terminated by signal %d", WTERMSIG(status));
            } else {
                snprintf(base_message, sizeof(base_message), "exited with code %d", WEXITSTATUS(status));
            }
            if (log_tail[0] != '\0') {
                snprintf(message,
                         sizeof(message),
                         "%s: %.96s",
                         base_message,
                         log_tail);
            } else {
                snprintf(message, sizeof(message), "%s", base_message);
            }
            ai_job_db_update_runtime_persist_locked(cfg->ai_jobs_path,
                                                    g_ai_manager.items[i]->job_id,
                                                    "error",
                                                    0,
                                                    0,
                                                    message);

            if (cfg->auto_start_producer) {
                ai_job_list_t list;
                camera_list_t cameras;
                char err[256];
                int restart_index;
                int camera_index;

                if (ai_job_db_load(cfg->ai_jobs_path, &list, err, sizeof(err)) == 0) {
                    restart_index = ai_job_db_find_index(&list, g_ai_manager.items[i]->job_id);
                    if (restart_index >= 0 &&
                        list.items[restart_index].enabled &&
                        camera_db_load(cfg->db_path, &cameras, err, sizeof(err)) == 0) {
                        camera_index = camera_db_find_index(&cameras, list.items[restart_index].camera_id);
                        if (camera_index >= 0 && cameras.items[camera_index].enabled) {
                            fprintf(stdout,
                                    "Auto-restarting AI job %s after unexpected exit pid=%d\n",
                                    g_ai_manager.items[i]->job_id,
                                    (int)g_ai_manager.items[i]->pid);
                            remove_ai_worker_index_locked(i);
                            if (start_ai_worker_locked_impl(cfg, &list.items[restart_index], 0) < 0) {
                                fprintf(stderr, "failed to auto-restart AI job %s\n", list.items[restart_index].job_id);
                            }
                            camera_db_free(&cameras);
                            ai_job_db_free(&list);
                            continue;
                        }
                        camera_db_free(&cameras);
                    }
                    ai_job_db_free(&list);
                }
            }
        }
        remove_ai_worker_index_locked(i);
    }
}

static int start_ai_worker_locked_impl(const app_config_t *cfg, const ai_job_entry_t *job, int do_reap) {
    ai_worker_t **items;
    ai_worker_t *worker;
    pid_t pid;
    char *argv[20];
    int argc = 0;
    char log_path[256];
    static char primary_conf_buf[32];
    static char secondary_conf_buf[32];
    const char *class_filter = (job->class_filter && job->class_filter[0] != '\0') ? job->class_filter : "all";

    if (do_reap) {
        reap_ai_workers_locked(cfg);
    }
    if (find_ai_worker_index_locked(job->job_id) >= 0) {
        return 0;
    }

    build_ai_log_path(job->job_id, log_path, sizeof(log_path));

    pid = fork();
    if (pid < 0) {
        return -1;
    }
    if (pid == 0) {
        int log_fd = open(log_path, O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0666);
        if (log_fd >= 0) {
            dup2(log_fd, STDOUT_FILENO);
            dup2(log_fd, STDERR_FILENO);
            close(log_fd);
        }
        argv[argc++] = (char *)cfg->ai_binary_path;
        argv[argc++] = job->job_id;
        {
            static char camera_id_buf[32];
            snprintf(camera_id_buf, sizeof(camera_id_buf), "%d", job->camera_id);
            argv[argc++] = camera_id_buf;
        }
        snprintf(primary_conf_buf, sizeof(primary_conf_buf), "%.4f", job->primary_conf);
        snprintf(secondary_conf_buf, sizeof(secondary_conf_buf), "%.4f", job->secondary_conf);
        argv[argc++] = job->model_path;
        argv[argc++] = job->model_type;
        argv[argc++] = (char *)class_filter;
        argv[argc++] = "--primary-conf";
        argv[argc++] = primary_conf_buf;
        argv[argc++] = "--secondary-conf";
        argv[argc++] = secondary_conf_buf;
        if (job->class_filter && job->class_filter[0] != '\0') {
            argv[argc++] = "--class-filter";
            argv[argc++] = job->class_filter;
        }
        if (job->model_path_2 && job->model_type_2) {
            argv[argc++] = "--model-path-2";
            argv[argc++] = job->model_path_2;
            argv[argc++] = "--model-type-2";
            argv[argc++] = job->model_type_2;
        }
        if (job->transform_data && job->transform_data[0] != '\0') {
            argv[argc++] = "--transform-data";
            argv[argc++] = job->transform_data;
        }
        argv[argc] = NULL;
        execv(cfg->ai_binary_path, argv);
        perror("execv");
        _exit(127);
    }

    items = realloc(g_ai_manager.items, sizeof(*items) * (g_ai_manager.count + 1u));
    if (!items) {
        kill(pid, SIGTERM);
        waitpid(pid, NULL, 0);
        return -1;
    }
    g_ai_manager.items = items;
    worker = calloc(1u, sizeof(*worker));
    if (!worker) {
        kill(pid, SIGTERM);
        waitpid(pid, NULL, 0);
        return -1;
    }
    worker->job_id = dup_cstr(job->job_id);
    worker->camera_id = job->camera_id;
    worker->pid = pid;
    snprintf(worker->log_path, sizeof(worker->log_path), "%s", log_path);
    if (!worker->job_id) {
        free(worker);
        kill(pid, SIGTERM);
        waitpid(pid, NULL, 0);
        return -1;
    }
    g_ai_manager.items[g_ai_manager.count] = worker;
    g_ai_manager.count += 1u;
    ai_job_db_update_runtime_persist_locked(cfg->ai_jobs_path, job->job_id, "running", 1, pid, "");
    fprintf(stdout, "Started AI job %s for camera %d pid=%d\n", job->job_id, job->camera_id, (int)pid);
    return 0;
}

static int start_ai_worker_locked(const app_config_t *cfg, const ai_job_entry_t *job) {
    return start_ai_worker_locked_impl(cfg, job, 1);
}

static int stop_ai_worker_locked(const app_config_t *cfg, const char *job_id) {
    int index;
    ai_worker_t *worker;

    reap_ai_workers_locked(cfg);
    index = find_ai_worker_index_locked(job_id);
    if (index < 0) {
        ai_job_db_update_runtime_persist_locked(cfg->ai_jobs_path, job_id, "stopped", 0, 0, "");
        return 0;
    }
    worker = g_ai_manager.items[index];
    kill(worker->pid, SIGTERM);
    waitpid(worker->pid, NULL, 0);
    ai_job_db_update_runtime_persist_locked(cfg->ai_jobs_path, job_id, "stopped", 0, 0, "");
    fprintf(stdout, "Stopped AI job %s pid=%d\n", worker->job_id, (int)worker->pid);
    return remove_ai_worker_index_locked((size_t)index);
}

static int restart_ai_worker_locked(const app_config_t *cfg, const ai_job_entry_t *job) {
    if (stop_ai_worker_locked(cfg, job->job_id) < 0) {
        return -1;
    }
    if (!job->enabled) {
        return 0;
    }
    return start_ai_worker_locked(cfg, job);
}

static int start_all_ai_workers(const app_config_t *cfg) {
    ai_job_list_t list;
    camera_list_t cameras;
    char err[256];
    size_t i;

    if (!cfg->auto_start_producer) {
        return 0;
    }
    if (ai_job_db_load(cfg->ai_jobs_path, &list, err, sizeof(err)) < 0) {
        fprintf(stderr, "failed to load ai jobs: %s\n", err);
        return -1;
    }
    camera_db_global_lock();
    if (camera_db_load(cfg->db_path, &cameras, err, sizeof(err)) < 0) {
        camera_db_global_unlock();
        ai_job_db_free(&list);
        fprintf(stderr, "failed to load cameras for ai startup: %s\n", err);
        return -1;
    }
    camera_db_global_unlock();

    pthread_mutex_lock(&g_ai_mutex);
    for (i = 0; i < list.count; ++i) {
        int camera_index;
        if (!list.items[i].enabled) {
            continue;
        }
        camera_index = camera_db_find_index(&cameras, list.items[i].camera_id);
        if (camera_index < 0 || !cameras.items[camera_index].enabled) {
            continue;
        }
        if (start_ai_worker_locked(cfg, &list.items[i]) < 0) {
            pthread_mutex_unlock(&g_ai_mutex);
            ai_job_db_free(&list);
            camera_db_free(&cameras);
            return -1;
        }
    }
    pthread_mutex_unlock(&g_ai_mutex);
    ai_job_db_free(&list);
    camera_db_free(&cameras);
    return 0;
}

static void stop_all_ai_workers(const app_config_t *cfg) {
    pthread_mutex_lock(&g_ai_mutex);
    while (g_ai_manager.count > 0u) {
        stop_ai_worker_locked(cfg, g_ai_manager.items[0]->job_id);
    }
    pthread_mutex_unlock(&g_ai_mutex);
}

static int start_ai_jobs_for_camera(const app_config_t *cfg, int camera_id) {
    ai_job_list_t list;
    char err[256];
    size_t i;

    if (ai_job_db_load(cfg->ai_jobs_path, &list, err, sizeof(err)) < 0) {
        fprintf(stderr, "failed to load ai jobs: %s\n", err);
        return -1;
    }
    pthread_mutex_lock(&g_ai_mutex);
    for (i = 0; i < list.count; ++i) {
        if (list.items[i].camera_id == camera_id && list.items[i].enabled) {
            if (start_ai_worker_locked(cfg, &list.items[i]) < 0) {
                pthread_mutex_unlock(&g_ai_mutex);
                ai_job_db_free(&list);
                return -1;
            }
        }
    }
    pthread_mutex_unlock(&g_ai_mutex);
    ai_job_db_free(&list);
    return 0;
}

static int stop_ai_jobs_for_camera(const app_config_t *cfg, int camera_id) {
    size_t i = 0u;
    pthread_mutex_lock(&g_ai_mutex);
    while (i < g_ai_manager.count) {
        if (g_ai_manager.items[i]->camera_id == camera_id) {
            char *job_id = dup_cstr(g_ai_manager.items[i]->job_id);
            if (!job_id) {
                pthread_mutex_unlock(&g_ai_mutex);
                return -1;
            }
            if (stop_ai_worker_locked(cfg, job_id) < 0) {
                free(job_id);
                pthread_mutex_unlock(&g_ai_mutex);
                return -1;
            }
            free(job_id);
            continue;
        }
        i += 1u;
    }
    pthread_mutex_unlock(&g_ai_mutex);
    return 0;
}

static int send_response(int fd, int status, const char *content_type, const char *body, size_t body_len) {
    char header[512];
    int header_len = snprintf(header,
                              sizeof(header),
                              "HTTP/1.1 %d %s\r\n"
                              "Content-Type: %s\r\n"
                              "Content-Length: %zu\r\n"
                              "Connection: close\r\n"
                              "Cache-Control: no-store\r\n"
                              "\r\n",
                              status,
                              status_text(status),
                              content_type,
                              body_len);
    if (header_len < 0 || (size_t)header_len >= sizeof(header)) {
        return -1;
    }
    if (send_all(fd, header, (size_t)header_len) < 0) {
        return -1;
    }
    if (body_len > 0u && send_all(fd, body, body_len) < 0) {
        return -1;
    }
    return 0;
}

static int send_json_message(int fd, int status, const char *message) {
    char body[1024];
    struct json_object *msg = json_object_new_string(message ? message : "");
    const char *quoted = json_object_to_json_string(msg);
    int body_len = snprintf(body, sizeof(body), "{\"error\":%s}", quoted ? quoted : "\"\"");
    json_object_put(msg);
    if (body_len < 0) {
        return -1;
    }
    return send_response(fd, status, "application/json; charset=utf-8", body, (size_t)body_len);
}

static int send_json_raw(int fd, int status, const char *json) {
    return send_response(fd, status, "application/json; charset=utf-8", json, strlen(json));
}

static int read_file_text(const char *path, char **out, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    long length;
    char *buffer;

    if (!fp) {
        return -1;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return -1;
    }
    length = ftell(fp);
    if (length < 0) {
        fclose(fp);
        return -1;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return -1;
    }

    buffer = malloc((size_t)length + 1u);
    if (!buffer) {
        fclose(fp);
        return -1;
    }
    if (fread(buffer, 1, (size_t)length, fp) != (size_t)length) {
        free(buffer);
        fclose(fp);
        return -1;
    }
    buffer[length] = '\0';
    fclose(fp);
    *out = buffer;
    *out_len = (size_t)length;
    return 0;
}

static ssize_t find_header_end(const char *buffer, size_t length) {
    size_t i;
    for (i = 3; i < length; ++i) {
        if (buffer[i - 3] == '\r' && buffer[i - 2] == '\n' &&
            buffer[i - 1] == '\r' && buffer[i] == '\n') {
            return (ssize_t)(i + 1u);
        }
    }
    return -1;
}

static int read_http_request(int fd, http_request_t *req) {
    char *buffer = malloc(MAX_REQUEST_SIZE);
    size_t used = 0;
    ssize_t header_end;
    size_t content_length = 0;
    char *line_end;
    char *headers;
    char *cursor;

    if (!buffer) {
        return -1;
    }
    memset(req, 0, sizeof(*req));

    while ((header_end = find_header_end(buffer, used)) < 0) {
        ssize_t bytes = recv(fd, buffer + used, MAX_REQUEST_SIZE - used, 0);
        if (bytes <= 0) {
            free(buffer);
            return -1;
        }
        used += (size_t)bytes;
        if (used >= MAX_REQUEST_SIZE) {
            free(buffer);
            return -1;
        }
    }

    buffer[used] = '\0';
    line_end = strstr(buffer, "\r\n");
    if (!line_end) {
        free(buffer);
        return -1;
    }
    *line_end = '\0';
    if (sscanf(buffer, "%7s %255s", req->method, req->path) != 2) {
        free(buffer);
        return -1;
    }

    headers = line_end + 2;
    cursor = headers;
    while (cursor && *cursor) {
        char *next = strstr(cursor, "\r\n");
        if (!next || next == cursor) {
            break;
        }
        *next = '\0';
        if (strncasecmp(cursor, "Content-Length:", 15) == 0) {
            content_length = (size_t)strtoul(cursor + 15, NULL, 10);
        }
        cursor = next + 2;
    }

    req->body_len = content_length;
    req->body = NULL;
    if (content_length > 0u) {
        size_t body_offset = (size_t)header_end;
        size_t body_have = used > body_offset ? used - body_offset : 0u;
        req->body = malloc(content_length + 1u);
        if (!req->body) {
            free(buffer);
            return -1;
        }
        if (body_have > content_length) {
            body_have = content_length;
        }
        if (body_have > 0u) {
            memcpy(req->body, buffer + body_offset, body_have);
        }
        while (body_have < content_length) {
            ssize_t bytes = recv(fd, req->body + body_have, content_length - body_have, 0);
            if (bytes <= 0) {
                free(req->body);
                req->body = NULL;
                free(buffer);
                return -1;
            }
            body_have += (size_t)bytes;
        }
        req->body[content_length] = '\0';
    }

    free(buffer);
    return 0;
}

static void free_http_request(http_request_t *req) {
    free(req->body);
    req->body = NULL;
}

static int path_camera_id(const char *path, int *camera_id) {
    char tail[32];
    if (sscanf(path, "/api/cameras/%d%31s", camera_id, tail) == 1) {
        return 0;
    }
    return -1;
}

static int path_camera_action(const char *path, int *camera_id, char *action, size_t action_size) {
    char extra[32];
    if (!action || action_size == 0u) {
        return -1;
    }
    action[0] = '\0';
    if (sscanf(path, "/api/cameras/%d/%31[^/]%31s", camera_id, action, extra) == 2) {
        return 0;
    }
    return -1;
}

static int parse_camera_entry_body(const char *body, camera_entry_t *entry, char *err, size_t err_size) {
    struct json_object *root = json_tokener_parse(body ? body : "");
    struct json_object *id_obj = NULL;
    struct json_object *name_obj = NULL;
    struct json_object *uri_obj = NULL;
    struct json_object *codec_obj = NULL;

    memset(entry, 0, sizeof(*entry));
    if (!root || !json_object_is_type(root, json_type_object)) {
        if (root) {
            json_object_put(root);
        }
        snprintf(err, err_size, "request body must be a JSON object");
        return -1;
    }

    if (json_object_object_get_ex(root, "id", &id_obj)) {
        entry->id = json_object_get_int(id_obj);
    }
    if (json_object_object_get_ex(root, "name", &name_obj) && json_object_get_string(name_obj)) {
        entry->name = dup_cstr(json_object_get_string(name_obj));
    }
    if (json_object_object_get_ex(root, "uri", &uri_obj) && json_object_get_string(uri_obj)) {
        entry->uri = dup_cstr(json_object_get_string(uri_obj));
    }
    if (json_object_object_get_ex(root, "codec", &codec_obj) && json_object_get_string(codec_obj)) {
        const char *codec = json_object_get_string(codec_obj);
        if (codec[0] != '\0') {
            entry->codec = dup_cstr(codec);
        }
    }
    json_object_put(root);

    if ((entry->name && !entry->uri) || (!entry->name && entry->uri)) {
        snprintf(err, err_size, "name and uri are required");
        free(entry->name);
        free(entry->uri);
        free(entry->codec);
        memset(entry, 0, sizeof(*entry));
        return -1;
    }
    return 0;
}

static void free_camera_body_entry(camera_entry_t *entry) {
    free(entry->name);
    free(entry->uri);
    free(entry->codec);
    memset(entry, 0, sizeof(*entry));
}

static int path_ai_job_id(const char *path, char *job_id, size_t job_id_size) {
    char extra[32];
    if (!job_id || job_id_size == 0u) {
        return -1;
    }
    job_id[0] = '\0';
    if (sscanf(path, "/api/ai-jobs/%127[^/]%31s", job_id, extra) == 1) {
        return 0;
    }
    return -1;
}

static int path_ai_job_action(const char *path, char *job_id, size_t job_id_size, char *action, size_t action_size) {
    char extra[32];
    if (!job_id || !action || job_id_size == 0u || action_size == 0u) {
        return -1;
    }
    job_id[0] = '\0';
    action[0] = '\0';
    if (sscanf(path, "/api/ai-jobs/%127[^/]/%31[^/]%31s", job_id, action, extra) == 2) {
        return 0;
    }
    return -1;
}

static void free_ai_job_body_entry(ai_job_entry_t *entry) {
    free(entry->job_id);
    free(entry->name);
    free(entry->model_path);
    free(entry->model_type);
    free(entry->class_filter);
    free(entry->model_path_2);
    free(entry->model_type_2);
    free(entry->transform_data);
    memset(entry, 0, sizeof(*entry));
}

static int parse_ai_job_entry_body(const char *body, ai_job_entry_t *entry, char *err, size_t err_size) {
    struct json_object *root = json_tokener_parse(body ? body : "");
    struct json_object *obj = NULL;

    memset(entry, 0, sizeof(*entry));
    entry->enabled = 1;
    entry->primary_conf = 0.25;
    entry->secondary_conf = 0.25;
    if (!root || !json_object_is_type(root, json_type_object)) {
        if (root) {
            json_object_put(root);
        }
        snprintf(err, err_size, "request body must be a JSON object");
        return -1;
    }
    if (json_object_object_get_ex(root, "job_id", &obj) && json_object_get_string(obj)) {
        entry->job_id = dup_cstr(json_object_get_string(obj));
    }
    if (json_object_object_get_ex(root, "name", &obj) && json_object_get_string(obj)) {
        entry->name = dup_cstr(json_object_get_string(obj));
    }
    if (json_object_object_get_ex(root, "camera_id", &obj)) {
        entry->camera_id = json_object_get_int(obj);
    }
    if (json_object_object_get_ex(root, "enabled", &obj)) {
        entry->enabled = json_object_get_boolean(obj) ? 1 : 0;
    }
    if (json_object_object_get_ex(root, "primary_conf", &obj)) {
        entry->primary_conf = json_object_get_double(obj);
    }
    if (json_object_object_get_ex(root, "secondary_conf", &obj)) {
        entry->secondary_conf = json_object_get_double(obj);
    }
    if (json_object_object_get_ex(root, "model_path", &obj) && json_object_get_string(obj)) {
        entry->model_path = dup_cstr(json_object_get_string(obj));
    }
    if (json_object_object_get_ex(root, "model_type", &obj) && json_object_get_string(obj)) {
        entry->model_type = dup_cstr(json_object_get_string(obj));
    }
    if (json_object_object_get_ex(root, "class_filter", &obj) && json_object_get_string(obj)) {
        const char *value = json_object_get_string(obj);
        if (value[0] != '\0') {
            entry->class_filter = dup_cstr(value);
        }
    }
    if (json_object_object_get_ex(root, "model_path_2", &obj) && json_object_get_string(obj)) {
        const char *value = json_object_get_string(obj);
        if (value[0] != '\0') {
            entry->model_path_2 = dup_cstr(value);
        }
    }
    if (json_object_object_get_ex(root, "model_type_2", &obj) && json_object_get_string(obj)) {
        const char *value = json_object_get_string(obj);
        if (value[0] != '\0') {
            entry->model_type_2 = dup_cstr(value);
        }
    }
    if (json_object_object_get_ex(root, "transform_data", &obj) && json_object_get_string(obj)) {
        const char *value = json_object_get_string(obj);
        if (value[0] != '\0') {
            entry->transform_data = dup_cstr(value);
        }
    }
    json_object_put(root);
    return 0;
}

static int handle_list_cameras(int fd, const app_config_t *cfg) {
    camera_list_t list;
    char err[256];
    int rc = 0;
    struct json_object *payload = NULL;
    struct json_object *cameras = NULL;
    size_t i;
    int online_count = 0;

    camera_db_global_lock();
    rc = camera_db_load(cfg->db_path, &list, err, sizeof(err));
    camera_db_global_unlock();

    if (rc < 0) {
        camera_db_free(&list);
        return send_json_message(fd, 500, err[0] ? err : "failed to load cameras");
    }

    payload = json_object_new_object();
    cameras = json_object_new_array();
    if (!payload || !cameras) {
        if (payload) {
            json_object_put(payload);
        }
        if (cameras) {
            json_object_put(cameras);
        }
        camera_db_free(&list);
        return send_json_message(fd, 500, "failed to build response");
    }

    for (i = 0; i < list.count; ++i) {
        struct json_object *item = json_object_new_object();
        struct json_object *runtime = NULL;

        json_object_object_add(item, "id", json_object_new_int(list.items[i].id));
        json_object_object_add(item, "name", json_object_new_string(list.items[i].name ? list.items[i].name : ""));
        json_object_object_add(item, "uri", json_object_new_string(list.items[i].uri ? list.items[i].uri : ""));
        json_object_object_add(item, "enabled", json_object_new_boolean(list.items[i].enabled));
        if (list.items[i].codec && list.items[i].codec[0] != '\0') {
            json_object_object_add(item, "codec", json_object_new_string(list.items[i].codec));
        }

        runtime = json_object_new_object();
        json_object_object_add(runtime, "state", json_object_new_string(list.items[i].runtime.state ? list.items[i].runtime.state : "idle"));
        json_object_object_add(runtime, "connected", json_object_new_boolean(list.items[i].runtime.connected));
        json_object_object_add(runtime, "reconnect_attempts", json_object_new_int((int)list.items[i].runtime.reconnect_attempts));
        json_object_object_add(runtime, "produced_frames", json_object_new_int64((int64_t)list.items[i].runtime.produced_frames));
        json_object_object_add(runtime, "last_error", json_object_new_string(list.items[i].runtime.last_error ? list.items[i].runtime.last_error : ""));
        json_object_object_add(runtime, "updated_at_epoch_ms", json_object_new_int64(list.items[i].runtime.updated_at_epoch_ms));
        json_object_object_add(item, "runtime", runtime);
        if (list.items[i].runtime.connected) {
            online_count += 1;
        }

        json_object_array_add(cameras, item);
    }

    json_object_object_add(payload, "cameras", cameras);
    json_object_object_add(payload, "online_count", json_object_new_int(online_count));
    json_object_object_add(payload, "total_count", json_object_new_int((int)list.count));

    {
        const char *payload_str = json_object_to_json_string_ext(payload, JSON_C_TO_STRING_PRETTY);
        int ret = send_json_raw(fd, 200, payload_str);
        json_object_put(payload);
        camera_db_free(&list);
        return ret;
    }
}

static int handle_create_camera(int fd, const app_config_t *cfg, const http_request_t *req) {
    camera_list_t list;
    camera_entry_t entry;
    char err[256];
    char body[256];
    int rc;
    int new_camera_id = 0;
    camera_entry_t *created_entry = NULL;

    if (parse_camera_entry_body(req->body, &entry, err, sizeof(err)) < 0) {
        return send_json_message(fd, 400, err);
    }

    camera_db_global_lock();
    rc = camera_db_load(cfg->db_path, &list, err, sizeof(err));
    if (rc == 0) {
        rc = camera_db_add(&list, &entry, entry.id <= 0, err, sizeof(err));
    }
    if (rc == 0) {
        if (entry.id > 0) {
            new_camera_id = entry.id;
        } else if (list.count > 0u) {
            new_camera_id = list.items[list.count - 1u].id;
        }
        rc = camera_db_save(cfg->db_path, &list, err, sizeof(err));
    }
    camera_db_global_unlock();
    free_camera_body_entry(&entry);

    if (rc < 0) {
        camera_db_free(&list);
        if (strstr(err, "already exists")) {
            return send_json_message(fd, 409, err);
        }
        return send_json_message(fd, 400, err);
    }

    snprintf(body, sizeof(body), "{\"ok\":true}");
    if (new_camera_id > 0) {
        int idx = camera_db_find_index(&list, new_camera_id);
        if (idx >= 0) {
            created_entry = &list.items[idx];
        }
    }
    if (cfg->auto_start_producer && created_entry && created_entry->enabled) {
        pthread_mutex_lock(&g_producer_mutex);
        if (start_camera_worker_locked(created_entry) < 0) {
            pthread_mutex_unlock(&g_producer_mutex);
            camera_db_free(&list);
            return send_json_message(fd, 500, "camera saved but failed to start new worker");
        }
        pthread_mutex_unlock(&g_producer_mutex);
        if (start_ai_jobs_for_camera(cfg, created_entry->id) < 0) {
            camera_db_free(&list);
            return send_json_message(fd, 500, "camera saved but failed to start ai jobs for that camera");
        }
    }
    camera_db_free(&list);
    return send_json_raw(fd, 201, body);
}

static int handle_update_camera(int fd, const app_config_t *cfg, const http_request_t *req, int camera_id) {
    camera_list_t list;
    camera_entry_t entry;
    char err[256];
    int rc;
    camera_entry_t *updated_entry = NULL;

    if (parse_camera_entry_body(req->body, &entry, err, sizeof(err)) < 0) {
        return send_json_message(fd, 400, err);
    }

    camera_db_global_lock();
    rc = camera_db_load(cfg->db_path, &list, err, sizeof(err));
    if (rc == 0) {
        rc = camera_db_update(&list, camera_id, &entry, err, sizeof(err));
    }
    if (rc == 0) {
        rc = camera_db_save(cfg->db_path, &list, err, sizeof(err));
    }
    camera_db_global_unlock();
    free_camera_body_entry(&entry);

    if (rc < 0) {
        camera_db_free(&list);
        if (strcmp(err, "camera not found") == 0) {
            return send_json_message(fd, 404, err);
        }
        return send_json_message(fd, 400, err);
    }

    {
        int idx = camera_db_find_index(&list, camera_id);
        if (idx >= 0) {
            updated_entry = &list.items[idx];
        }
    }
    if (cfg->auto_start_producer && updated_entry) {
        if (stop_ai_jobs_for_camera(cfg, camera_id) < 0) {
            camera_db_free(&list);
            return send_json_message(fd, 500, "camera updated but failed to stop ai jobs for that camera");
        }
        pthread_mutex_lock(&g_producer_mutex);
        if (restart_camera_worker_locked(updated_entry) < 0) {
            pthread_mutex_unlock(&g_producer_mutex);
            camera_db_free(&list);
            return send_json_message(fd, 500, "camera updated but failed to restart that worker");
        }
        pthread_mutex_unlock(&g_producer_mutex);
        if (updated_entry->enabled && start_ai_jobs_for_camera(cfg, camera_id) < 0) {
            camera_db_free(&list);
            return send_json_message(fd, 500, "camera updated but failed to restart ai jobs for that camera");
        }
    }
    camera_db_free(&list);
    return send_json_raw(fd, 200, "{\"ok\":true}");
}

static int handle_delete_camera(int fd, const app_config_t *cfg, int camera_id) {
    camera_list_t list;
    char err[256];
    int rc;

    camera_db_global_lock();
    rc = camera_db_load(cfg->db_path, &list, err, sizeof(err));
    if (rc == 0) {
        rc = camera_db_delete(&list, camera_id, err, sizeof(err));
    }
    if (rc == 0) {
        rc = camera_db_save(cfg->db_path, &list, err, sizeof(err));
    }
    camera_db_global_unlock();

    if (rc < 0) {
        camera_db_free(&list);
        if (strcmp(err, "camera not found") == 0) {
            return send_json_message(fd, 404, err);
        }
        return send_json_message(fd, 400, err);
    }

    if (cfg->auto_start_producer) {
        if (stop_ai_jobs_for_camera(cfg, camera_id) < 0) {
            camera_db_free(&list);
            return send_json_message(fd, 500, "failed to stop ai jobs for deleted camera");
        }
        pthread_mutex_lock(&g_producer_mutex);
        stop_camera_worker_locked(camera_id);
        pthread_mutex_unlock(&g_producer_mutex);
    }
    camera_db_free(&list);
    return send_response(fd, 204, "application/json; charset=utf-8", "", 0);
}

static int handle_start_camera(int fd, const app_config_t *cfg, int camera_id) {
    camera_list_t list;
    camera_entry_t *entry = NULL;
    char err[256];
    int rc;

    if (!cfg->auto_start_producer) {
        return send_json_message(fd, 409, "embedded producer is disabled");
    }

    camera_db_global_lock();
    rc = camera_db_load(cfg->db_path, &list, err, sizeof(err));
    if (rc == 0) {
        rc = camera_db_set_enabled(&list, camera_id, 1, err, sizeof(err));
    }
    if (rc == 0) {
        rc = camera_db_save(cfg->db_path, &list, err, sizeof(err));
    }
    camera_db_global_unlock();
    if (rc < 0) {
        camera_db_free(&list);
        if (strcmp(err, "camera not found") == 0) {
            return send_json_message(fd, 404, err);
        }
        return send_json_message(fd, 500, err[0] ? err : "failed to update camera");
    }

    {
        int index = camera_db_find_index(&list, camera_id);
        if (index >= 0) {
            entry = &list.items[index];
        }
    }

    pthread_mutex_lock(&g_producer_mutex);
    if (start_camera_worker_locked(entry) < 0) {
        pthread_mutex_unlock(&g_producer_mutex);
        camera_db_free(&list);
        return send_json_message(fd, 500, "failed to start camera worker");
    }
    pthread_mutex_unlock(&g_producer_mutex);
    if (start_ai_jobs_for_camera(cfg, camera_id) < 0) {
        camera_db_free(&list);
        return send_json_message(fd, 500, "failed to start ai jobs for camera");
    }
    camera_db_free(&list);
    return send_json_raw(fd, 200, "{\"ok\":true}");
}

static int handle_stop_camera(int fd, const app_config_t *cfg, int camera_id) {
    camera_list_t list;
    char err[256];
    int rc;

    if (!cfg->auto_start_producer) {
        return send_json_message(fd, 409, "embedded producer is disabled");
    }

    camera_db_global_lock();
    rc = camera_db_load(cfg->db_path, &list, err, sizeof(err));
    if (rc == 0) {
        rc = camera_db_set_enabled(&list, camera_id, 0, err, sizeof(err));
    }
    if (rc == 0) {
        rc = camera_db_save(cfg->db_path, &list, err, sizeof(err));
    }
    camera_db_global_unlock();
    if (rc < 0) {
        camera_db_free(&list);
        if (strcmp(err, "camera not found") == 0) {
            return send_json_message(fd, 404, err);
        }
        return send_json_message(fd, 500, err[0] ? err : "failed to update camera");
    }

    pthread_mutex_lock(&g_producer_mutex);
    if (stop_camera_worker_locked(camera_id) < 0) {
        pthread_mutex_unlock(&g_producer_mutex);
        camera_db_free(&list);
        return send_json_message(fd, 500, "failed to stop camera worker");
    }
    pthread_mutex_unlock(&g_producer_mutex);
    if (stop_ai_jobs_for_camera(cfg, camera_id) < 0) {
        camera_db_free(&list);
        return send_json_message(fd, 500, "failed to stop ai jobs for camera");
    }
    camera_db_free(&list);
    return send_json_raw(fd, 200, "{\"ok\":true}");
}

static int handle_list_ai_jobs(int fd, const app_config_t *cfg) {
    ai_job_list_t list;
    struct json_object *payload = NULL;
    struct json_object *jobs = NULL;
    char err[256];
    size_t i;
    int running_count = 0;

    pthread_mutex_lock(&g_ai_mutex);
    reap_ai_workers_locked(cfg);
    if (ai_job_db_load(cfg->ai_jobs_path, &list, err, sizeof(err)) < 0) {
        pthread_mutex_unlock(&g_ai_mutex);
        return send_json_message(fd, 500, err[0] ? err : "failed to load ai jobs");
    }
    pthread_mutex_unlock(&g_ai_mutex);

    payload = json_object_new_object();
    jobs = json_object_new_array();
    if (!payload || !jobs) {
        if (payload) {
            json_object_put(payload);
        }
        if (jobs) {
            json_object_put(jobs);
        }
        ai_job_db_free(&list);
        return send_json_message(fd, 500, "failed to build response");
    }

    for (i = 0; i < list.count; ++i) {
        struct json_object *item = json_object_new_object();
        struct json_object *runtime = json_object_new_object();
        json_object_object_add(item, "job_id", json_object_new_string(list.items[i].job_id ? list.items[i].job_id : ""));
        json_object_object_add(item, "name", json_object_new_string(list.items[i].name ? list.items[i].name : ""));
        json_object_object_add(item, "camera_id", json_object_new_int(list.items[i].camera_id));
        json_object_object_add(item, "enabled", json_object_new_boolean(list.items[i].enabled));
        json_object_object_add(item, "primary_conf", json_object_new_double(list.items[i].primary_conf));
        json_object_object_add(item, "secondary_conf", json_object_new_double(list.items[i].secondary_conf));
        json_object_object_add(item, "model_path", json_object_new_string(list.items[i].model_path ? list.items[i].model_path : ""));
        json_object_object_add(item, "model_type", json_object_new_string(list.items[i].model_type ? list.items[i].model_type : ""));
        json_object_object_add(item, "class_filter", json_object_new_string(list.items[i].class_filter ? list.items[i].class_filter : "all"));
        if (list.items[i].model_path_2) {
            json_object_object_add(item, "model_path_2", json_object_new_string(list.items[i].model_path_2));
        }
        if (list.items[i].model_type_2) {
            json_object_object_add(item, "model_type_2", json_object_new_string(list.items[i].model_type_2));
        }
        if (list.items[i].transform_data) {
            json_object_object_add(item, "transform_data", json_object_new_string(list.items[i].transform_data));
        }
        json_object_object_add(runtime, "state", json_object_new_string(list.items[i].runtime.state ? list.items[i].runtime.state : "idle"));
        json_object_object_add(runtime, "running", json_object_new_boolean(list.items[i].runtime.running));
        json_object_object_add(runtime, "pid", json_object_new_int(list.items[i].runtime.pid));
        json_object_object_add(runtime, "last_error", json_object_new_string(list.items[i].runtime.last_error ? list.items[i].runtime.last_error : ""));
        json_object_object_add(runtime, "updated_at_epoch_ms", json_object_new_int64(list.items[i].runtime.updated_at_epoch_ms));
        json_object_object_add(item, "runtime", runtime);
        if (list.items[i].runtime.running) {
            running_count += 1;
        }
        json_object_array_add(jobs, item);
    }

    json_object_object_add(payload, "jobs", jobs);
    json_object_object_add(payload, "running_count", json_object_new_int(running_count));
    json_object_object_add(payload, "total_count", json_object_new_int((int)list.count));
    {
        const char *payload_str = json_object_to_json_string_ext(payload, JSON_C_TO_STRING_PRETTY);
        int ret = send_json_raw(fd, 200, payload_str);
        json_object_put(payload);
        ai_job_db_free(&list);
        return ret;
    }
}

static int handle_create_ai_job(int fd, const app_config_t *cfg, const http_request_t *req) {
    ai_job_list_t list;
    ai_job_entry_t entry;
    char err[256];
    int rc;
    ai_job_entry_t *created = NULL;

    if (parse_ai_job_entry_body(req->body, &entry, err, sizeof(err)) < 0) {
        return send_json_message(fd, 400, err);
    }
    pthread_mutex_lock(&g_ai_mutex);
    rc = ai_job_db_load(cfg->ai_jobs_path, &list, err, sizeof(err));
    if (rc == 0) {
        rc = ai_job_db_add(&list, &entry, err, sizeof(err));
    }
    if (rc == 0) {
        ai_job_runtime_t runtime;
        memset(&runtime, 0, sizeof(runtime));
        runtime.state = "idle";
        runtime.running = 0;
        runtime.pid = 0;
        runtime.last_error = "";
        runtime.updated_at_epoch_ms = now_epoch_ms();
        rc = ai_job_db_set_runtime(&list, entry.job_id, &runtime, err, sizeof(err));
    }
    if (rc == 0) {
        rc = ai_job_db_save(cfg->ai_jobs_path, &list, err, sizeof(err));
    }
    if (rc == 0) {
        int index = ai_job_db_find_index(&list, entry.job_id);
        if (index >= 0) {
            created = &list.items[index];
        }
    }
    if (rc == 0 && cfg->auto_start_producer && created && created->enabled) {
        camera_list_t cameras;
        if (camera_db_load(cfg->db_path, &cameras, err, sizeof(err)) == 0) {
            int camera_index = camera_db_find_index(&cameras, created->camera_id);
            if (camera_index >= 0 && cameras.items[camera_index].enabled) {
                rc = start_ai_worker_locked(cfg, created);
            }
            camera_db_free(&cameras);
        }
    }
    pthread_mutex_unlock(&g_ai_mutex);
    free_ai_job_body_entry(&entry);
    if (rc < 0) {
        ai_job_db_free(&list);
        if (strstr(err, "already exists")) {
            return send_json_message(fd, 409, err);
        }
        return send_json_message(fd, 400, err[0] ? err : "failed to create ai job");
    }
    ai_job_db_free(&list);
    return send_json_raw(fd, 201, "{\"ok\":true}");
}

static int handle_update_ai_job(int fd, const app_config_t *cfg, const http_request_t *req, const char *job_id) {
    ai_job_list_t list;
    ai_job_entry_t entry;
    ai_job_entry_t *updated = NULL;
    char err[256];
    int rc;

    if (parse_ai_job_entry_body(req->body, &entry, err, sizeof(err)) < 0) {
        return send_json_message(fd, 400, err);
    }
    pthread_mutex_lock(&g_ai_mutex);
    rc = ai_job_db_load(cfg->ai_jobs_path, &list, err, sizeof(err));
    if (rc == 0) {
        rc = ai_job_db_update(&list, job_id, &entry, err, sizeof(err));
    }
    if (rc == 0) {
        int index = ai_job_db_find_index(&list, job_id);
        if (index >= 0) {
            updated = &list.items[index];
        }
    }
    if (rc == 0) {
        rc = ai_job_db_save(cfg->ai_jobs_path, &list, err, sizeof(err));
    }
    if (rc == 0 && cfg->auto_start_producer && updated) {
        rc = restart_ai_worker_locked(cfg, updated);
    }
    pthread_mutex_unlock(&g_ai_mutex);
    free_ai_job_body_entry(&entry);
    if (rc < 0) {
        ai_job_db_free(&list);
        if (strcmp(err, "ai job not found") == 0) {
            return send_json_message(fd, 404, err);
        }
        return send_json_message(fd, 400, err[0] ? err : "failed to update ai job");
    }
    ai_job_db_free(&list);
    return send_json_raw(fd, 200, "{\"ok\":true}");
}

static int handle_delete_ai_job(int fd, const app_config_t *cfg, const char *job_id) {
    ai_job_list_t list;
    char err[256];
    int rc;

    pthread_mutex_lock(&g_ai_mutex);
    rc = ai_job_db_load(cfg->ai_jobs_path, &list, err, sizeof(err));
    if (rc == 0) {
        rc = ai_job_db_delete(&list, job_id, err, sizeof(err));
    }
    if (rc == 0) {
        rc = ai_job_db_save(cfg->ai_jobs_path, &list, err, sizeof(err));
    }
    if (rc == 0 && cfg->auto_start_producer) {
        rc = stop_ai_worker_locked(cfg, job_id);
    }
    pthread_mutex_unlock(&g_ai_mutex);
    if (rc < 0) {
        ai_job_db_free(&list);
        if (strcmp(err, "ai job not found") == 0) {
            return send_json_message(fd, 404, err);
        }
        return send_json_message(fd, 400, err[0] ? err : "failed to delete ai job");
    }
    ai_job_db_free(&list);
    return send_response(fd, 204, "application/json; charset=utf-8", "", 0);
}

static int handle_start_ai_job(int fd, const app_config_t *cfg, const char *job_id) {
    ai_job_list_t list;
    ai_job_entry_t *entry = NULL;
    char err[256];
    int rc;

    if (!cfg->auto_start_producer) {
        return send_json_message(fd, 409, "embedded producer is disabled");
    }
    pthread_mutex_lock(&g_ai_mutex);
    rc = ai_job_db_load(cfg->ai_jobs_path, &list, err, sizeof(err));
    if (rc == 0) {
        rc = ai_job_db_set_enabled(&list, job_id, 1, err, sizeof(err));
    }
    if (rc == 0) {
        int index = ai_job_db_find_index(&list, job_id);
        if (index >= 0) {
            entry = &list.items[index];
        }
    }
    if (rc == 0) {
        rc = ai_job_db_save(cfg->ai_jobs_path, &list, err, sizeof(err));
    }
    if (rc == 0 && entry) {
        rc = start_ai_worker_locked(cfg, entry);
    }
    pthread_mutex_unlock(&g_ai_mutex);
    if (rc < 0) {
        ai_job_db_free(&list);
        if (strcmp(err, "ai job not found") == 0) {
            return send_json_message(fd, 404, err);
        }
        return send_json_message(fd, 500, err[0] ? err : "failed to start ai job");
    }
    ai_job_db_free(&list);
    return send_json_raw(fd, 200, "{\"ok\":true}");
}

static int handle_stop_ai_job(int fd, const app_config_t *cfg, const char *job_id) {
    ai_job_list_t list;
    char err[256];
    int rc;

    if (!cfg->auto_start_producer) {
        return send_json_message(fd, 409, "embedded producer is disabled");
    }
    pthread_mutex_lock(&g_ai_mutex);
    rc = ai_job_db_load(cfg->ai_jobs_path, &list, err, sizeof(err));
    if (rc == 0) {
        rc = ai_job_db_set_enabled(&list, job_id, 0, err, sizeof(err));
    }
    if (rc == 0) {
        rc = ai_job_db_save(cfg->ai_jobs_path, &list, err, sizeof(err));
    }
    if (rc == 0) {
        rc = stop_ai_worker_locked(cfg, job_id);
    }
    pthread_mutex_unlock(&g_ai_mutex);
    if (rc < 0) {
        ai_job_db_free(&list);
        if (strcmp(err, "ai job not found") == 0) {
            return send_json_message(fd, 404, err);
        }
        return send_json_message(fd, 500, err[0] ? err : "failed to stop ai job");
    }
    ai_job_db_free(&list);
    return send_json_raw(fd, 200, "{\"ok\":true}");
}

static int handle_root(int fd, const app_config_t *cfg) {
    char *html = NULL;
    size_t length = 0;
    int rc = read_file_text(cfg->ui_path, &html, &length);
    if (rc < 0) {
        return send_json_message(fd, 500, "failed to load UI file");
    }
    rc = send_response(fd, 200, "text/html; charset=utf-8", html, length);
    free(html);
    return rc;
}

static int has_rknn_suffix(const char *name) {
    size_t len;
    if (!name) {
        return 0;
    }
    len = strlen(name);
    return len >= 5u && strcmp(name + len - 5u, ".rknn") == 0;
}

static int compare_json_strings(const void *a, const void *b) {
    struct json_object *const *left = (struct json_object *const *)a;
    struct json_object *const *right = (struct json_object *const *)b;
    const char *ls = json_object_get_string(*left);
    const char *rs = json_object_get_string(*right);
    return strcmp(ls ? ls : "", rs ? rs : "");
}

static int handle_ai_options(int fd, const app_config_t *cfg) {
    static const char *model_types[] = {
        "yolov8_detect",
        "yolov8_seg",
        "yolov8_pose",
        "face_recognition",
    };
    static const char *transform_options[] = {
        "align_face",
        "align_plate",
    };
    struct json_object *payload = NULL;
    struct json_object *types = NULL;
    struct json_object *transforms = NULL;
    struct json_object *weights = NULL;
    DIR *dir = NULL;
    struct dirent *ent;
    int rc = 0;

    payload = json_object_new_object();
    types = json_object_new_array();
    transforms = json_object_new_array();
    weights = json_object_new_array();
    if (!payload || !types || !transforms || !weights) {
        if (payload) {
            json_object_put(payload);
        }
        if (types) {
            json_object_put(types);
        }
        if (transforms) {
            json_object_put(transforms);
        }
        if (weights) {
            json_object_put(weights);
        }
        return send_json_message(fd, 500, "failed to build AI options");
    }

    for (size_t i = 0; i < sizeof(model_types) / sizeof(model_types[0]); ++i) {
        json_object_array_add(types, json_object_new_string(model_types[i]));
    }
    for (size_t i = 0; i < sizeof(transform_options) / sizeof(transform_options[0]); ++i) {
        json_object_array_add(transforms, json_object_new_string(transform_options[i]));
    }

    dir = opendir(cfg->weights_dir);
    if (dir) {
        while ((ent = readdir(dir)) != NULL) {
            char full_path[1024];
            struct stat st;
            if (ent->d_name[0] == '.') {
                continue;
            }
            if (!has_rknn_suffix(ent->d_name)) {
                continue;
            }
            if (snprintf(full_path, sizeof(full_path), "%s/%s", cfg->weights_dir, ent->d_name) >= (int)sizeof(full_path)) {
                continue;
            }
            if (stat(full_path, &st) != 0 || !S_ISREG(st.st_mode)) {
                continue;
            }
            json_object_array_add(weights, json_object_new_string(full_path));
        }
        closedir(dir);
        if (json_object_array_length(weights) > 1) {
            json_object_array_sort(weights, compare_json_strings);
        }
    }

    json_object_object_add(payload, "model_types", types);
    json_object_object_add(payload, "transform_options", transforms);
    json_object_object_add(payload, "weights", weights);
    json_object_object_add(payload, "weights_dir", json_object_new_string(cfg->weights_dir));
    {
        const char *payload_str = json_object_to_json_string_ext(payload, JSON_C_TO_STRING_PRETTY);
        rc = send_json_raw(fd, 200, payload_str);
    }
    json_object_put(payload);
    return rc;
}

static int dispatch_request(int fd, const app_config_t *cfg, const http_request_t *req) {
    int camera_id;
    char action[32];
    char job_id[128];

    if (strcmp(req->path, "/") == 0 || strcmp(req->path, "/index.html") == 0) {
        if (strcmp(req->method, "GET") != 0) {
            return send_json_message(fd, 405, "method not allowed");
        }
        return handle_root(fd, cfg);
    }

    if (strcmp(req->path, "/api/cameras") == 0) {
        if (strcmp(req->method, "GET") == 0) {
            return handle_list_cameras(fd, cfg);
        }
        if (strcmp(req->method, "POST") == 0) {
            return handle_create_camera(fd, cfg, req);
        }
        return send_json_message(fd, 405, "method not allowed");
    }

    if (strcmp(req->path, "/api/ai-options") == 0) {
        if (strcmp(req->method, "GET") != 0) {
            return send_json_message(fd, 405, "method not allowed");
        }
        return handle_ai_options(fd, cfg);
    }

    if (strcmp(req->path, "/api/ai-jobs") == 0) {
        if (strcmp(req->method, "GET") == 0) {
            return handle_list_ai_jobs(fd, cfg);
        }
        if (strcmp(req->method, "POST") == 0) {
            return handle_create_ai_job(fd, cfg, req);
        }
        return send_json_message(fd, 405, "method not allowed");
    }

    if (path_ai_job_action(req->path, job_id, sizeof(job_id), action, sizeof(action)) == 0) {
        if (strcmp(req->method, "POST") != 0) {
            return send_json_message(fd, 405, "method not allowed");
        }
        if (strcmp(action, "start") == 0) {
            return handle_start_ai_job(fd, cfg, job_id);
        }
        if (strcmp(action, "stop") == 0) {
            return handle_stop_ai_job(fd, cfg, job_id);
        }
        return send_json_message(fd, 404, "not found");
    }

    if (path_ai_job_id(req->path, job_id, sizeof(job_id)) == 0) {
        if (strcmp(req->method, "PUT") == 0) {
            return handle_update_ai_job(fd, cfg, req, job_id);
        }
        if (strcmp(req->method, "DELETE") == 0) {
            return handle_delete_ai_job(fd, cfg, job_id);
        }
        return send_json_message(fd, 405, "method not allowed");
    }

    if (path_camera_action(req->path, &camera_id, action, sizeof(action)) == 0) {
        if (strcmp(req->method, "POST") != 0) {
            return send_json_message(fd, 405, "method not allowed");
        }
        if (strcmp(action, "start") == 0) {
            return handle_start_camera(fd, cfg, camera_id);
        }
        if (strcmp(action, "stop") == 0) {
            return handle_stop_camera(fd, cfg, camera_id);
        }
        return send_json_message(fd, 404, "not found");
    }

    if (path_camera_id(req->path, &camera_id) == 0) {
        if (strcmp(req->method, "PUT") == 0) {
            return handle_update_camera(fd, cfg, req, camera_id);
        }
        if (strcmp(req->method, "DELETE") == 0) {
            return handle_delete_camera(fd, cfg, camera_id);
        }
        return send_json_message(fd, 405, "method not allowed");
    }

    return send_json_message(fd, 404, "not found");
}

static int create_server_socket(const app_config_t *cfg) {
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
    int one = 1;
    struct sockaddr_in addr;

    if (fd < 0) {
        return -1;
    }
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg->port);
    if (inet_pton(AF_INET, cfg->host, &addr.sin_addr) != 1) {
        close(fd);
        return -1;
    }
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        close(fd);
        return -1;
    }
    if (listen(fd, 16) < 0) {
        close(fd);
        return -1;
    }
    return fd;
}

int main(int argc, char **argv) {
    app_config_t cfg;
    int server_fd;

    setvbuf(stdout, NULL, _IOLBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);

    if (parse_args(argc, argv, &cfg) < 0) {
        return 1;
    }

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    if (cfg.auto_start_producer) {
        if (start_all_camera_workers(&cfg) < 0) {
            fprintf(stderr, "failed to start camera workers\n");
            return 1;
        }
        if (start_all_ai_workers(&cfg) < 0) {
            stop_all_camera_workers();
            fprintf(stderr, "failed to start ai workers\n");
            return 1;
        }
    }

    server_fd = create_server_socket(&cfg);
    if (server_fd < 0) {
        stop_all_ai_workers(&cfg);
        stop_all_camera_workers();
        fprintf(stderr, "failed to bind %s:%u: %s\n", cfg.host, cfg.port, strerror(errno));
        return 1;
    }

    fprintf(stdout,
            "Camera API server listening on http://%s:%u\n"
            "Using database: %s\n"
            "Using runtime state source: %s\n"
            "Using AI jobs: %s\n"
            "Using AI binary: %s\n"
            "Using weights dir: %s\n"
            "Using UI file: %s\n",
            cfg.host, cfg.port, cfg.db_path, cfg.status_path, cfg.ai_jobs_path, cfg.ai_binary_path, cfg.weights_dir, cfg.ui_path);

    while (g_running) {
        struct pollfd pfd;
        int ready;
        int client_fd;
        http_request_t req;

        memset(&pfd, 0, sizeof(pfd));
        pfd.fd = server_fd;
        pfd.events = POLLIN;
        ready = poll(&pfd, 1, 500);
        if (ready < 0) {
            if (errno == EINTR) {
                continue;
            }
            fprintf(stderr, "poll: %s\n", strerror(errno));
            break;
        }
        if (ready == 0) {
            pthread_mutex_lock(&g_ai_mutex);
            reap_ai_workers_locked(&cfg);
            pthread_mutex_unlock(&g_ai_mutex);
            continue;
        }

        client_fd = accept4(server_fd, NULL, NULL, SOCK_CLOEXEC);
        if (client_fd < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
                continue;
            }
            fprintf(stderr, "accept4: %s\n", strerror(errno));
            break;
        }
        if (read_http_request(client_fd, &req) == 0) {
            dispatch_request(client_fd, &cfg, &req);
            free_http_request(&req);
        } else {
            send_json_message(client_fd, 400, "failed to parse request");
        }
        close(client_fd);
    }

    close(server_fd);
    stop_all_ai_workers(&cfg);
    stop_all_camera_workers();
    return 0;
}
