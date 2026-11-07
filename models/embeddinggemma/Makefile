CC ?= clang
CFLAGS ?= -O2 -Wall -I../../core/include -I../../common
all: egemma_server egemma_probe
egemma_server: egemma_server.c ../../core/src/npu_g6.c ../../common/spm_bpe.c
	$(CC) $(CFLAGS) -o $@ $^ -ldl -lm -lpthread
egemma_probe: egemma_probe.c ../../core/src/npu_g6.c
	$(CC) $(CFLAGS) -o $@ $^ -ldl -lm
clean:
	rm -f egemma_server egemma_probe
