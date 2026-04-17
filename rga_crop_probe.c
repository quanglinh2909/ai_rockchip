#define _GNU_SOURCE

#include <errno.h>
#include <fcntl.h>
#include <linux/dma-heap.h>
#include <rga/im2d.h>
#include <rga/im2d_single.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

typedef struct {
    const char *name;
    int x;
    int y;
    int w;
    int h;
} crop_case_t;

static int open_dma_heap(void) {
    static const char *candidates[] = {
        "/dev/dma_heap/system-uncached",
        "/dev/dma_heap/system",
        "/dev/dma_heap/linux,cma",
        "/dev/dma_heap/default_cma_region",
    };
    size_t i;
    for (i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
        int fd = open(candidates[i], O_RDWR | O_CLOEXEC);
        if (fd >= 0) {
            return fd;
        }
    }
    return -1;
}

static int dma_heap_alloc_fd(int heap_fd, size_t bytes) {
    struct dma_heap_allocation_data data;
    memset(&data, 0, sizeof(data));
    data.len = bytes;
    data.fd_flags = O_RDWR | O_CLOEXEC;
    if (ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &data) < 0) {
        return -1;
    }
    return (int)data.fd;
}

static void fill_fd_bytes(int fd, size_t bytes, uint8_t seed) {
    uint8_t *map = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    size_t i;
    if (map == MAP_FAILED) {
        return;
    }
    for (i = 0; i < bytes; ++i) {
        map[i] = (uint8_t)(seed + (uint8_t)(i & 0x3f));
    }
    munmap(map, bytes);
}

static int run_probe(const char *label,
                     bool use_imcrop,
                     int src_format,
                     int src_width,
                     int src_height,
                     int src_stride,
                     int src_height_stride,
                     int dst_format,
                     int dst_width,
                     int dst_height,
                     int dst_stride,
                     int dst_height_stride,
                     const crop_case_t *crop,
                     int heap_fd) {
    int src_fd = -1;
    int dst_fd = -1;
    size_t src_bytes;
    size_t dst_bytes;
    rga_buffer_t src_buffer;
    rga_buffer_t dst_buffer;
    im_rect src_rect;
    im_rect dst_rect;
    im_rect empty_rect;
    IM_STATUS status;

    if (src_format == RK_FORMAT_YCbCr_420_SP || src_format == RK_FORMAT_YCrCb_420_SP) {
        src_bytes = (size_t)src_stride * (size_t)src_height_stride * 3u / 2u;
    } else {
        src_bytes = (size_t)src_stride * (size_t)src_height_stride * 3u;
    }
    dst_bytes = (size_t)dst_stride * (size_t)dst_height_stride * 3u;

    src_fd = dma_heap_alloc_fd(heap_fd, src_bytes);
    dst_fd = dma_heap_alloc_fd(heap_fd, dst_bytes);
    if (src_fd < 0 || dst_fd < 0) {
        fprintf(stderr, "%s: dma_heap allocation failed: %s\n", label, strerror(errno));
        goto fail;
    }

    fill_fd_bytes(src_fd, src_bytes, 17u);
    fill_fd_bytes(dst_fd, dst_bytes, 0u);

    src_buffer = wrapbuffer_fd(src_fd, src_width, src_height, src_format, src_stride, src_height_stride);
    dst_buffer = wrapbuffer_fd(dst_fd, dst_width, dst_height, dst_format, dst_stride, dst_height_stride);

    memset(&src_rect, 0, sizeof(src_rect));
    memset(&dst_rect, 0, sizeof(dst_rect));
    memset(&empty_rect, 0, sizeof(empty_rect));

    src_rect.x = crop->x;
    src_rect.y = crop->y;
    src_rect.width = crop->w;
    src_rect.height = crop->h;
    dst_rect.x = 0;
    dst_rect.y = 0;
    dst_rect.width = crop->w;
    dst_rect.height = crop->h;

    if (use_imcrop) {
        status = imcrop(src_buffer, dst_buffer, src_rect, 1);
    } else {
        status = improcess(src_buffer, dst_buffer, (rga_buffer_t){0}, src_rect, dst_rect, empty_rect, IM_SYNC);
    }
    printf("%s mode=%s case=%s crop=%d,%d,%d,%d status=%d msg=%s\n",
           label,
           use_imcrop ? "imcrop" : "improcess",
           crop->name,
           crop->x, crop->y, crop->w, crop->h,
           (int)status,
           imStrError(status));

    close(src_fd);
    close(dst_fd);
    return (status == IM_STATUS_SUCCESS || status == IM_STATUS_NOERROR) ? 0 : -1;

fail:
    if (src_fd >= 0) {
        close(src_fd);
    }
    if (dst_fd >= 0) {
        close(dst_fd);
    }
    return -1;
}

int main(void) {
    static const crop_case_t cases[] = {
        { "control_big", 256, 256, 256, 256 },
        { "plate_a_pad128", 1616, 64, 128, 128 },
        { "plate_b_pad128", 1792, 928, 128, 128 },
        { "plate_c_pad128", 320, 416, 128, 128 },
        { "plate_a", 1648, 80, 64, 80 },
        { "plate_b", 1856, 944, 64, 128 },
        { "plate_c", 346, 428, 64, 96 },
    };
    int heap_fd;
    size_t i;

    heap_fd = open_dma_heap();
    if (heap_fd < 0) {
        fprintf(stderr, "failed to open dma_heap: %s\n", strerror(errno));
        return 1;
    }

    printf("Testing NV12 -> RGB with source stride 2560, height_stride 1088\n");
    for (i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        run_probe("nv12_to_rgb",
                  false,
                  RK_FORMAT_YCbCr_420_SP,
                  1920, 1088,
                  2560, 1088,
                  RK_FORMAT_RGB_888,
                  cases[i].w, cases[i].h,
                  cases[i].w, cases[i].h,
                  &cases[i],
                  heap_fd);
    }

    printf("Testing RGB -> RGB with source stride 1920, height_stride 1088\n");
    for (i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        run_probe("rgb_to_rgb",
                  false,
                  RK_FORMAT_RGB_888,
                  1920, 1088,
                  1920, 1088,
                  RK_FORMAT_RGB_888,
                  cases[i].w, cases[i].h,
                  cases[i].w, cases[i].h,
                  &cases[i],
                  heap_fd);
    }

    printf("Testing RGB -> RGB with source stride 2048, height_stride 1088\n");
    for (i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        run_probe("rgb_to_rgb_wide",
                  false,
                  RK_FORMAT_RGB_888,
                  1920, 1088,
                  2048, 1088,
                  RK_FORMAT_RGB_888,
                  cases[i].w, cases[i].h,
                  cases[i].w, cases[i].h,
                  &cases[i],
                  heap_fd);
    }

    printf("Testing RGB -> RGB via imcrop with source stride 1920, height_stride 1088\n");
    for (i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        run_probe("rgb_to_rgb",
                  true,
                  RK_FORMAT_RGB_888,
                  1920, 1088,
                  1920, 1088,
                  RK_FORMAT_RGB_888,
                  cases[i].w, cases[i].h,
                  cases[i].w, cases[i].h,
                  &cases[i],
                  heap_fd);
    }

    close(heap_fd);
    return 0;
}
