CC ?= gcc
CFLAGS ?= -O2 -g -std=c11 -Wall -Wextra -pedantic
JSON_CFLAGS := $(shell pkg-config --cflags json-c)
JSON_LIBS := $(shell pkg-config --libs json-c)
SDL_CFLAGS := $(shell pkg-config --cflags sdl2)
SDL_LIBS := $(shell pkg-config --libs sdl2)
FFMPEG_TREE ?= /home/orangepi/dev/ffmpeg
FFMPEG_TREE_CFLAGS := -I$(FFMPEG_TREE)
FFMPEG_TREE_LIBS := -Wl,--whole-archive \
	$(FFMPEG_TREE)/libavformat/libavformat.a \
	$(FFMPEG_TREE)/libavcodec/libavcodec.a \
	$(FFMPEG_TREE)/libavutil/libavutil.a \
	$(FFMPEG_TREE)/libswresample/libswresample.a \
	-Wl,--no-whole-archive \
	-lpthread -lm -latomic -llzma -lz -lbz2 -lX11 -ldrm -lrga -lrockchip_mpp

all: rkmpp_rgb_producer rgb_dma_consumer camera_api_server rga_crop_probe

rkmpp_rgb_producer: rkmpp_rgb_producer.c rk_rgb_ipc.h camera_db.c camera_db.h camera_status.c camera_status.h
	$(CC) $(CFLAGS) $(FFMPEG_TREE_CFLAGS) $(JSON_CFLAGS) -o $@ rkmpp_rgb_producer.c camera_db.c camera_status.c $(FFMPEG_TREE_LIBS) $(JSON_LIBS)

rgb_dma_consumer: rgb_dma_consumer.c rk_rgb_ipc.h
	$(CC) $(CFLAGS) $(SDL_CFLAGS) -o $@ rgb_dma_consumer.c $(SDL_LIBS)

camera_api_server: camera_api_server.c camera_db.c camera_db.h camera_status.c camera_status.h ai_job_db.c ai_job_db.h producer_service.h rkmpp_rgb_producer.c rk_rgb_ipc.h
	$(CC) $(CFLAGS) -DRK_PRODUCER_DISABLE_MAIN $(FFMPEG_TREE_CFLAGS) $(JSON_CFLAGS) -o $@ camera_api_server.c rkmpp_rgb_producer.c camera_db.c camera_status.c ai_job_db.c $(FFMPEG_TREE_LIBS) $(JSON_LIBS) -lpthread

rga_crop_probe: rga_crop_probe.c
	$(CC) $(CFLAGS) -o $@ rga_crop_probe.c -ldrm -lrga

ai_detect_legacy:
	$(MAKE) -C ai detect_ai_legacy

ai_detect_ipc:
	$(MAKE) -C ai rk_rgb_detect_ai

clean:
	rm -f rkmpp_rgb_producer rgb_dma_consumer camera_api_server rga_crop_probe
	$(MAKE) -C ai clean
