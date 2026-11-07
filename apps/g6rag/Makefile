CC ?= clang
CFLAGS ?= -O2 -Wall -I../../common
g6rag: g6rag.c ../../common/json.c ../../common/spm_bpe.c
	$(CC) $(CFLAGS) -o $@ $^ -lm
clean:
	rm -f g6rag
