CXX ?= clang++
CXXFLAGS ?= -O3 -march=armv8.2-a+fp16 -Wall -I../../core/include
lfm2_npu_decode: lfm2_npu_decode.cpp ../../core/src/npu_g6.c
	$(CXX) $(CXXFLAGS) -o $@ lfm2_npu_decode.cpp -x c ../../core/src/npu_g6.c -ldl -lm
clean:
	rm -f lfm2_npu_decode
