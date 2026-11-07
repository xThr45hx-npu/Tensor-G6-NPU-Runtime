// spm_test <model> < lines  ->  one line of ids per input line (newline-terminated input lines, "\n" escapes decoded)
#include "spm_bpe.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
  spm *s = spm_load(argv[1]); if (!s) return 1; static char line[1 << 20], buf[1 << 20]; static int32_t ids[1 << 18];
  while (fgets(line, sizeof line, stdin)) {
    int n = (int)strlen(line); if (n && line[n - 1] == '\n') line[--n] = 0;
    int m = 0; for (int i = 0; i < n; ++i) { if (line[i] == '\\' && i + 1 < n) { char c = line[++i]; buf[m++] = c == 'n' ? '\n' : c == 't' ? '\t' : c; } else buf[m++] = line[i]; }
    int k = spm_encode(s, buf, m, ids, 1 << 18); for (int i = 0; i < k; ++i) printf("%s%d", i ? " " : "", ids[i]); printf("\n");
  }
  spm_free(s); return 0;
}
