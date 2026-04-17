#define _GNU_SOURCE

#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include <SDL.h>

#include "rk_rgb_ipc.h"

typedef struct {
    const char *config_path;
    const char *socket_path;
    const char *shm_name;
    const char *socket_prefix;
    const char *shm_prefix;
    int camera_id;
    bool dump_once;
    const char *dump_path;
    bool request_full_once;
    const char *full_dump_path;
    bool request_crop_once;
    const char *crop_dump_path;
    uint32_t crop_x;
    uint32_t crop_y;
    uint32_t crop_width;
    uint32_t crop_height;
    uint32_t crop_out_width;
    uint32_t crop_out_height;
} app_config_t;

typedef struct {
    int fd;
    void *map;
} mapped_slot_t;

static void usage(const char *argv0) {
    fprintf(stderr,
            "Usage: %s [--camera-id N] [--config cameras.json]\n"
            "          [--socket-prefix /tmp/rk_rgb_cam] [--shm-prefix /rk_rgb_cam]\n"
            "          [--dump frame.ppm]\n"
            "          [--request-full frame.ppm]\n"
            "          [--request-crop frame.ppm --box x,y,w,h [--crop-size w,h]]\n",
            argv0);
}

static int parse_args(int argc, char **argv, app_config_t *cfg) {
    static const struct option options[] = {
        {"config", required_argument, NULL, 'c'},
        {"camera-id", required_argument, NULL, 'i'},
        {"socket", required_argument, NULL, 's'},
        {"shm", required_argument, NULL, 'm'},
        {"socket-prefix", required_argument, NULL, 'S'},
        {"shm-prefix", required_argument, NULL, 'M'},
        {"dump", required_argument, NULL, 'd'},
        {"request-full", required_argument, NULL, 'f'},
        {"request-crop", required_argument, NULL, 'r'},
        {"box", required_argument, NULL, 'b'},
        {"crop-size", required_argument, NULL, 'p'},
        {"help", no_argument, NULL, '?'},
        {0, 0, 0, 0},
    };
    int opt;
    cfg->config_path = "cameras.json";
    cfg->socket_path = NULL;
    cfg->shm_name = NULL;
    cfg->socket_prefix = "/tmp/rk_rgb_cam";
    cfg->shm_prefix = "/rk_rgb_cam";
    cfg->camera_id = 0;
    cfg->dump_once = false;
    cfg->dump_path = NULL;
    cfg->request_full_once = false;
    cfg->full_dump_path = NULL;
    cfg->request_crop_once = false;
    cfg->crop_dump_path = NULL;
    cfg->crop_x = 0;
    cfg->crop_y = 0;
    cfg->crop_width = 0;
    cfg->crop_height = 0;
    cfg->crop_out_width = 0;
    cfg->crop_out_height = 0;

    while ((opt = getopt_long(argc, argv, "c:i:s:m:S:M:d:f:r:b:p:?", options, NULL)) != -1) {
        switch (opt) {
            case 'c':
                cfg->config_path = optarg;
                break;
            case 'i':
                cfg->camera_id = (int)strtol(optarg, NULL, 10);
                break;
            case 's':
                cfg->socket_path = optarg;
                break;
            case 'm':
                cfg->shm_name = optarg;
                break;
            case 'S':
                cfg->socket_prefix = optarg;
                break;
            case 'M':
                cfg->shm_prefix = optarg;
                break;
            case 'd':
                cfg->dump_once = true;
                cfg->dump_path = optarg;
                break;
            case 'f':
                cfg->request_full_once = true;
                cfg->full_dump_path = optarg;
                break;
            case 'r':
                cfg->request_crop_once = true;
                cfg->crop_dump_path = optarg;
                break;
            case 'b':
                if (sscanf(optarg, "%u,%u,%u,%u", &cfg->crop_x, &cfg->crop_y, &cfg->crop_width, &cfg->crop_height) != 4) {
                    usage(argv[0]);
                    return -1;
                }
                break;
            case 'p':
                if (sscanf(optarg, "%u,%u", &cfg->crop_out_width, &cfg->crop_out_height) != 2) {
                    usage(argv[0]);
                    return -1;
                }
                break;
            case '?':
            default:
                usage(argv[0]);
                return -1;
        }
    }

    if (!cfg->socket_path) {
        static char socket_path[128];
        snprintf(
            socket_path,
            sizeof(socket_path),
            cfg->camera_id > 0 ? "%s_%d.sock" : "/tmp/rk_rgb.sock",
            cfg->socket_prefix,
            cfg->camera_id
        );
        cfg->socket_path = socket_path;
    }
    if (!cfg->shm_name) {
        static char shm_name[RK_RGB_IPC_SHM_NAME_LEN];
        snprintf(
            shm_name,
            sizeof(shm_name),
            cfg->camera_id > 0 ? "%s_%d" : "/rk_rgb",
            cfg->shm_prefix,
            cfg->camera_id
        );
        cfg->shm_name = shm_name;
    }
    if (cfg->request_crop_once && (cfg->crop_width == 0 || cfg->crop_height == 0)) {
        fprintf(stderr, "--request-crop requires --box x,y,w,h\n");
        return -1;
    }
    return 0;
}

static int connect_socket(const char *socket_path) {
    struct sockaddr_un addr;
    int fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        fprintf(stderr, "socket: %s\n", strerror(errno));
        return -1;
    }
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(socket_path) >= sizeof(addr.sun_path)) {
        fprintf(stderr, "socket path too long: %s\n", socket_path);
        close(fd);
        return -1;
    }
    memcpy(addr.sun_path, socket_path, strlen(socket_path) + 1u);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        fprintf(stderr, "connect: %s\n", strerror(errno));
        close(fd);
        return -1;
    }
    return fd;
}

static int receive_init(int sock_fd, rk_rgb_init_msg_t *init_msg, int *fds) {
    struct msghdr msg;
    struct iovec iov;
    char cmsg_buffer[CMSG_SPACE(sizeof(int) * RK_RGB_IPC_MAX_SLOTS)];
    struct cmsghdr *cmsg;
    ssize_t bytes;

    memset(&msg, 0, sizeof(msg));
    memset(cmsg_buffer, 0, sizeof(cmsg_buffer));
    iov.iov_base = init_msg;
    iov.iov_len = sizeof(*init_msg);
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buffer;
    msg.msg_controllen = sizeof(cmsg_buffer);

    bytes = recvmsg(sock_fd, &msg, 0);
    if (bytes < 0) {
        fprintf(stderr, "recvmsg: %s\n", strerror(errno));
        return -1;
    }
    if ((size_t)bytes != sizeof(*init_msg)) {
        fprintf(stderr, "Unexpected init size %zd\n", bytes);
        return -1;
    }
    if (strncmp(init_msg->magic, RK_RGB_IPC_MAGIC, strlen(RK_RGB_IPC_MAGIC)) != 0) {
        fprintf(stderr, "Bad producer magic\n");
        return -1;
    }

    cmsg = CMSG_FIRSTHDR(&msg);
    if (!cmsg || cmsg->cmsg_level != SOL_SOCKET || cmsg->cmsg_type != SCM_RIGHTS) {
        fprintf(stderr, "Producer did not send dma-buf fds\n");
        return -1;
    }
    memcpy(fds, CMSG_DATA(cmsg), init_msg->infer_slot_count * sizeof(int));
    return 0;
}

static int dump_ppm(const char *path, uint32_t width, uint32_t height, uint32_t stride, const void *map) {
    FILE *fp = fopen(path, "wb");
    const uint8_t *row = (const uint8_t *)map;
    uint32_t y;
    if (!fp) {
        fprintf(stderr, "fopen(%s): %s\n", path, strerror(errno));
        return -1;
    }
    fprintf(fp, "P6\n%u %u\n255\n", width, height);
    for (y = 0; y < height; ++y) {
        fwrite(row, 1, width * 3u, fp);
        row += stride * 3u;
    }
    fclose(fp);
    return 0;
}

static void map_infer_box_to_orig(const rk_rgb_init_msg_t *init_msg,
                                  uint32_t infer_x,
                                  uint32_t infer_y,
                                  uint32_t infer_w,
                                  uint32_t infer_h,
                                  uint32_t *orig_x,
                                  uint32_t *orig_y,
                                  uint32_t *orig_w,
                                  uint32_t *orig_h) {
    uint32_t content_x = init_msg->infer_content_x;
    uint32_t content_y = init_msg->infer_content_y;
    uint32_t content_w = init_msg->infer_content_width ? init_msg->infer_content_width : init_msg->infer_width;
    uint32_t content_h = init_msg->infer_content_height ? init_msg->infer_content_height : init_msg->infer_height;
    uint32_t x1 = infer_x;
    uint32_t y1 = infer_y;
    uint32_t x2 = infer_x + infer_w;
    uint32_t y2 = infer_y + infer_h;

    if (x1 < content_x) x1 = content_x;
    if (y1 < content_y) y1 = content_y;
    if (x2 > content_x + content_w) x2 = content_x + content_w;
    if (y2 > content_y + content_h) y2 = content_y + content_h;

    if (x2 <= x1 || y2 <= y1 || content_w == 0u || content_h == 0u) {
        *orig_x = 0;
        *orig_y = 0;
        *orig_w = 0;
        *orig_h = 0;
        return;
    }

    *orig_x = (uint32_t)(((uint64_t)(x1 - content_x) * init_msg->orig_width) / content_w);
    *orig_y = (uint32_t)(((uint64_t)(y1 - content_y) * init_msg->orig_height) / content_h);
    *orig_w = (uint32_t)(((uint64_t)(x2 - x1) * init_msg->orig_width) / content_w);
    *orig_h = (uint32_t)(((uint64_t)(y2 - y1) * init_msg->orig_height) / content_h);
}

static int render_frame(SDL_Texture *texture,
                        SDL_Renderer *renderer,
                        uint32_t stride,
                        const void *map) {
    int err = SDL_UpdateTexture(
        texture,
        NULL,
        map,
        (int)(stride * 3u)
    );
    if (err != 0) {
        fprintf(stderr, "SDL_UpdateTexture: %s\n", SDL_GetError());
        return -1;
    }

    err = SDL_RenderClear(renderer);
    if (err != 0) {
        fprintf(stderr, "SDL_RenderClear: %s\n", SDL_GetError());
        return -1;
    }

    err = SDL_RenderCopy(renderer, texture, NULL, NULL);
    if (err != 0) {
        fprintf(stderr, "SDL_RenderCopy: %s\n", SDL_GetError());
        return -1;
    }

    SDL_RenderPresent(renderer);
    return 0;
}

static int receive_response(int sock_fd, rk_rgb_resp_msg_t *resp, int *response_fd) {
    struct msghdr msg;
    struct iovec iov;
    char cmsg_buffer[CMSG_SPACE(sizeof(int))];
    struct cmsghdr *cmsg;
    ssize_t bytes;

    *response_fd = -1;
    memset(&msg, 0, sizeof(msg));
    memset(cmsg_buffer, 0, sizeof(cmsg_buffer));
    iov.iov_base = resp;
    iov.iov_len = sizeof(*resp);
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buffer;
    msg.msg_controllen = sizeof(cmsg_buffer);

    bytes = recvmsg(sock_fd, &msg, 0);
    if (bytes < 0) {
        fprintf(stderr, "recvmsg response: %s\n", strerror(errno));
        return -1;
    }
    if ((size_t)bytes != sizeof(*resp)) {
        fprintf(stderr, "Unexpected response size %zd\n", bytes);
        return -1;
    }
    cmsg = CMSG_FIRSTHDR(&msg);
    if (cmsg && cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
        memcpy(response_fd, CMSG_DATA(cmsg), sizeof(int));
    }
    return 0;
}

static int request_rgb_image(int sock_fd,
                             const rk_rgb_cmd_msg_t *cmd,
                             const char *dump_path) {
    rk_rgb_resp_msg_t resp;
    int response_fd = -1;
    void *map = NULL;
    fprintf(stdout,
            "Requesting %s for seq=%llu",
            cmd->type == RK_RGB_CMD_CROP_RGB ? "crop RGB" : "full RGB",
            (unsigned long long)cmd->seq);
    if (cmd->type == RK_RGB_CMD_CROP_RGB) {
        fprintf(stdout,
                " box=%u,%u,%u,%u out=%u,%u",
                cmd->x, cmd->y, cmd->width, cmd->height,
                cmd->out_width, cmd->out_height);
    }
    fprintf(stdout, "\n");

    if (send(sock_fd, cmd, sizeof(*cmd), 0) != (ssize_t)sizeof(*cmd)) {
        fprintf(stderr, "send request: %s\n", strerror(errno));
        return -1;
    }
    if (receive_response(sock_fd, &resp, &response_fd) < 0) {
        return -1;
    }
    if (resp.status != 0 || response_fd < 0) {
        fprintf(stderr, "request %u failed for seq %llu: status=%d\n",
                cmd->request_id,
                (unsigned long long)cmd->seq,
                resp.status);
        if (response_fd >= 0) {
            close(response_fd);
        }
        return -1;
    }
    map = mmap(NULL, resp.bytes_used, PROT_READ, MAP_SHARED, response_fd, 0);
    if (map == MAP_FAILED) {
        fprintf(stderr, "mmap response fd: %s\n", strerror(errno));
        close(response_fd);
        return -1;
    }
    if (dump_ppm(dump_path, resp.width, resp.height, resp.stride, map) == 0) {
        fprintf(stdout, "Saved response RGB image to %s\n", dump_path);
    }
    munmap(map, resp.bytes_used);
    close(response_fd);
    return 0;
}

int main(int argc, char **argv) {
    app_config_t cfg;
    rk_rgb_init_msg_t init_msg;
    rk_rgb_shared_state_t *shared = NULL;
    mapped_slot_t slots[RK_RGB_IPC_MAX_SLOTS];
    int slot_fds[RK_RGB_IPC_MAX_SLOTS];
    int shm_fd = -1;
    int sock_fd = -1;
    uint64_t last_seq = 0;
    struct timespec last_report;
    uint64_t frames_since_report = 0;
    uint32_t i;
    SDL_Window *window = NULL;
    SDL_Renderer *renderer = NULL;
    SDL_Texture *texture = NULL;
    bool sdl_ready = false;
    bool keep_running = true;
    bool one_shot_requests = false;
    bool request_done = false;

    setvbuf(stdout, NULL, _IOLBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);

    if (parse_args(argc, argv, &cfg) < 0) {
        return 1;
    }
    one_shot_requests = cfg.request_full_once || cfg.request_crop_once;

    memset(&init_msg, 0, sizeof(init_msg));
    memset(slots, 0, sizeof(slots));
    for (i = 0; i < RK_RGB_IPC_MAX_SLOTS; ++i) {
        slot_fds[i] = -1;
        slots[i].fd = -1;
        slots[i].map = NULL;
    }

    sock_fd = connect_socket(cfg.socket_path);
    if (sock_fd < 0) {
        return 1;
    }
    if (receive_init(sock_fd, &init_msg, slot_fds) < 0) {
        close(sock_fd);
        return 1;
    }

    shm_fd = shm_open(cfg.shm_name, O_RDONLY, 0);
    if (shm_fd < 0) {
        fprintf(stderr, "shm_open(%s): %s\n", cfg.shm_name, strerror(errno));
        return 1;
    }
    shared = mmap(NULL, sizeof(*shared), PROT_READ, MAP_SHARED, shm_fd, 0);
    if (shared == MAP_FAILED) {
        fprintf(stderr, "mmap shared state: %s\n", strerror(errno));
        close(shm_fd);
        return 1;
    }

    for (i = 0; i < init_msg.infer_slot_count; ++i) {
        slots[i].fd = slot_fds[i];
        slots[i].map = mmap(NULL, init_msg.infer_slot_bytes, PROT_READ, MAP_SHARED, slots[i].fd, 0);
        if (slots[i].map == MAP_FAILED) {
            fprintf(stderr, "mmap slot %u: %s\n", i, strerror(errno));
            return 1;
        }
    }

    fprintf(stdout,
            "Consumer attached:\n"
            "  camera: %d\n"
            "  shm:    %s\n"
            "  infer:  %ux%u stride=%u slots=%u bytes/slot=%u\n"
            "  orig:   %ux%u stride=%u hstride=%u bytes/slot=%u\n",
            cfg.camera_id, cfg.shm_name, init_msg.infer_width, init_msg.infer_height,
            init_msg.infer_stride, init_msg.infer_slot_count, init_msg.infer_slot_bytes,
            init_msg.orig_width, init_msg.orig_height, init_msg.orig_stride,
            init_msg.orig_height_stride, init_msg.orig_slot_bytes);

    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        fprintf(stderr, "SDL_Init: %s\n", SDL_GetError());
        return 1;
    }
    window = SDL_CreateWindow(
        "RK RGB Consumer",
        SDL_WINDOWPOS_CENTERED,
        SDL_WINDOWPOS_CENTERED,
        (int)init_msg.infer_width,
        (int)init_msg.infer_height,
        SDL_WINDOW_RESIZABLE
    );
    if (!window) {
        fprintf(stderr, "SDL_CreateWindow: %s\n", SDL_GetError());
        SDL_Quit();
        return 1;
    }
    renderer = SDL_CreateRenderer(window, -1, SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);
    if (!renderer) {
        fprintf(stderr, "SDL_CreateRenderer: %s\n", SDL_GetError());
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }
    texture = SDL_CreateTexture(
        renderer,
        SDL_PIXELFORMAT_RGB24,
        SDL_TEXTUREACCESS_STREAMING,
        (int)init_msg.infer_width,
        (int)init_msg.infer_height
    );
    if (!texture) {
        fprintf(stderr, "SDL_CreateTexture: %s\n", SDL_GetError());
        SDL_DestroyRenderer(renderer);
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }
    sdl_ready = true;

    clock_gettime(CLOCK_MONOTONIC, &last_report);
    while (keep_running) {
        uint32_t latest_slot = atomic_load_explicit(&shared->latest_slot, memory_order_acquire);
        uint64_t seq;
        struct timespec now;
        double elapsed;
        SDL_Event event;

        while (SDL_PollEvent(&event)) {
            if (event.type == SDL_QUIT) {
                keep_running = false;
            }
        }

        if (latest_slot >= init_msg.infer_slot_count) {
            usleep(1000);
            continue;
        }

        seq = atomic_load_explicit(&shared->infer_slots[latest_slot].seq, memory_order_acquire);
        if (seq != 0 && cfg.request_full_once) {
            rk_rgb_cmd_msg_t cmd;
            memset(&cmd, 0, sizeof(cmd));
            snprintf(cmd.magic, sizeof(cmd.magic), "%s", RK_RGB_IPC_MAGIC);
            cmd.version = RK_RGB_IPC_VERSION;
            cmd.type = RK_RGB_CMD_GET_FULL_RGB;
            cmd.request_id = 1u;
            cmd.seq = seq;
            if (request_rgb_image(sock_fd, &cmd, cfg.full_dump_path) == 0) {
                cfg.request_full_once = false;
                request_done = true;
            }
        }

        if (seq != 0 && cfg.request_crop_once) {
            rk_rgb_cmd_msg_t cmd;
            uint32_t x;
            uint32_t y;
            uint32_t w;
            uint32_t h;
            map_infer_box_to_orig(&init_msg, cfg.crop_x, cfg.crop_y, cfg.crop_width, cfg.crop_height,
                                  &x, &y, &w, &h);
            memset(&cmd, 0, sizeof(cmd));
            snprintf(cmd.magic, sizeof(cmd.magic), "%s", RK_RGB_IPC_MAGIC);
            cmd.version = RK_RGB_IPC_VERSION;
            cmd.type = RK_RGB_CMD_CROP_RGB;
            cmd.request_id = 2u;
            cmd.seq = seq;
            cmd.x = x;
            cmd.y = y;
            cmd.width = w;
            cmd.height = h;
            cmd.out_width = cfg.crop_out_width;
            cmd.out_height = cfg.crop_out_height;
            if (request_rgb_image(sock_fd, &cmd, cfg.crop_dump_path) == 0) {
                cfg.request_crop_once = false;
                request_done = true;
            }
        }

        if (seq == 0 || seq == last_seq) {
            if (one_shot_requests && request_done && !cfg.request_full_once && !cfg.request_crop_once) {
                keep_running = false;
                continue;
            }
            usleep(1000);
            continue;
        }

        last_seq = seq;
        frames_since_report += 1;

        if (cfg.dump_once) {
            if (dump_ppm(cfg.dump_path, init_msg.infer_width, init_msg.infer_height, init_msg.infer_stride, slots[latest_slot].map) == 0) {
                fprintf(stdout, "Dumped one RGB frame to %s\n", cfg.dump_path);
            }
            cfg.dump_once = false;
        }

        if (sdl_ready && render_frame(texture, renderer, init_msg.infer_stride, slots[latest_slot].map) < 0) {
            keep_running = false;
        }

        clock_gettime(CLOCK_MONOTONIC, &now);
        elapsed = (double)(now.tv_sec - last_report.tv_sec) +
                  (double)(now.tv_nsec - last_report.tv_nsec) / 1000000000.0;
        if (elapsed >= 5.0) {
            fprintf(stdout, "Consumer saw %llu new RGB frames in %.2fs (%.2f fps)\n",
                    (unsigned long long)frames_since_report,
                    elapsed,
                    frames_since_report / elapsed);
            frames_since_report = 0;
            last_report = now;
        }

        if (one_shot_requests && request_done && !cfg.request_full_once && !cfg.request_crop_once) {
            keep_running = false;
        }
    }

    if (texture) {
        SDL_DestroyTexture(texture);
    }
    if (renderer) {
        SDL_DestroyRenderer(renderer);
    }
    if (window) {
        SDL_DestroyWindow(window);
    }
    if (sdl_ready) {
        SDL_Quit();
    }
    for (i = 0; i < init_msg.infer_slot_count; ++i) {
        if (slots[i].map && slots[i].map != MAP_FAILED) {
            munmap(slots[i].map, init_msg.infer_slot_bytes);
        }
        if (slots[i].fd >= 0) {
            close(slots[i].fd);
        }
    }
    if (shared && shared != MAP_FAILED) {
        munmap(shared, sizeof(*shared));
    }
    if (shm_fd >= 0) {
        close(shm_fd);
    }
    if (sock_fd >= 0) {
        close(sock_fd);
    }
    return 0;
}
