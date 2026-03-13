LISA_ROOT := $(shell cd ../.. && pwd)

CXX      := g++
CXXFLAGS := -std=c++20 -O2 -I$(LISA_ROOT)/include -DRTL_ARC -fpermissive
TARGET   := weights_encoder_x86

SRCS := test_x86.cpp \
        $(LISA_ROOT)/lisa/npx_apis/npu_conv/common/npu_conv_hlapi.cc \
        $(LISA_ROOT)/lisa/npx_apis/tensor_api/tensor_hw_config.cpp

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CXX) $(CXXFLAGS) -o $@ $^

clean:
	rm -f $(TARGET) output.bin
