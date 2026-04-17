CC ?= gcc
CXX ?= g++
CFLAGS ?= -O2 -g -Wall -Wextra -pedantic
CXXFLAGS ?= -O2 -g -std=c++14 -Wall -Wextra -pedantic

OPENCV_CFLAGS := $(shell pkg-config --cflags opencv4)
OPENCV_LIBS := $(shell pkg-config --libs opencv4)

RKNN_API_PATH ?= /home/orangepi/Documents/rknn-toolkit2/rknpu2/runtime/Linux/librknn_api
RKNN_INCLUDE_DIR ?= $(RKNN_API_PATH)/include
RKNN_LIB_DIR ?= $(RKNN_API_PATH)/aarch64
RKNN_LIBS := -L$(RKNN_LIB_DIR) -lrknnrt

INCLUDES := -Iinclude/detect_ai -I$(RKNN_INCLUDE_DIR) $(OPENCV_CFLAGS)
COMMON_LIBS := $(RKNN_LIBS) $(OPENCV_LIBS) -lpthread -lrt -ldl -lm

AI_CORE_SRCS := \
	src/bytetrack_lite.cc \
	src/face_align.cc \
	src/face_recognition.cc \
	src/file_utils.c \
	src/model_dispatch.cc \
	src/plate_align.cc \
	src/postprocess.cc \
	src/yolov8.cc \
	src/yolov8_pose.cc \
	src/yolov8_seg.cc

AI_CORE_OBJS := $(AI_CORE_SRCS:.cc=.o)
AI_CORE_OBJS := $(AI_CORE_OBJS:.c=.o)

.PHONY: all clean

all: detect_ai_legacy rk_rgb_detect_ai test_image_infer test_face_embedding

detect_ai_legacy: apps/detect_ai_legacy_main.o $(AI_CORE_OBJS)
	$(CXX) -o $@ $^ $(COMMON_LIBS)

rk_rgb_detect_ai: apps/rk_rgb_detect_ai_main.o $(AI_CORE_OBJS)
	$(CXX) -o $@ $^ $(COMMON_LIBS)

test_image_infer: apps/test_image_infer_main.o $(AI_CORE_OBJS)
	$(CXX) -o $@ $^ $(COMMON_LIBS)

test_face_embedding: apps/test_face_embedding_main.o $(AI_CORE_OBJS)
	$(CXX) -o $@ $^ $(COMMON_LIBS)

apps/detect_ai_legacy_main.o: apps/detect_ai_legacy_main.cc
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c -o $@ $<

apps/rk_rgb_detect_ai_main.o: apps/rk_rgb_detect_ai_main.cc
	$(CXX) $(CXXFLAGS) $(INCLUDES) -I.. -c -o $@ $<

apps/test_image_infer_main.o: apps/test_image_infer_main.cc
	$(CXX) $(CXXFLAGS) $(INCLUDES) -I.. -c -o $@ $<

apps/test_face_embedding_main.o: apps/test_face_embedding_main.cc
	$(CXX) $(CXXFLAGS) $(INCLUDES) -I.. -c -o $@ $<

src/%.o: src/%.cc
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c -o $@ $<

src/%.o: src/%.c
	$(CC) $(CFLAGS) $(INCLUDES) -c -o $@ $<

clean:
	rm -f detect_ai_legacy rk_rgb_detect_ai test_image_infer test_face_embedding apps/*.o src/*.o
