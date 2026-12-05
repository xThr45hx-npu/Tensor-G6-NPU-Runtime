// g4desc — print a libnpu_g4 VII descriptor as hex (for byte-exact tests against vendor captures). No device needed.
//   g4desc scratch <va> <size> | wake | load <exec_va> <exec_size> [idx:va:size ...] | exec <token> <in va:size,...> <out va:size,...>
//   g4desc parse <model.dgc0>
#include "npu_g4.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
static int pairs(char *s, g4_iova *v) {
  int n = 0; for (char *t = strtok(s, ","); t && n < G4_MAX_IO; t = strtok(NULL, ",")) { v[n].va = strtoull(t, &t, 0); v[n].size = strtoull(t + 1, 0, 0); n++; }
  return n;
}
int main(int argc, char **argv) {
  if (argc < 2) return 1;
  uint8_t b[4096]; size_t n = 0;
  if (!strcmp(argv[1], "scratch") && argc == 4) n = g4_desc_scratch(b, sizeof b, strtoull(argv[2], 0, 0), strtoull(argv[3], 0, 0));
  else if (!strcmp(argv[1], "wake")) n = g4_desc_wake(b, sizeof b);
  else if (!strcmp(argv[1], "load") && argc >= 4) {
    g4_segva s[G4_MAX_SEG]; int ns = 0;
    for (int i = 4; i < argc && ns < G4_MAX_SEG; i++) { char *p = argv[i]; s[ns].index = strtoul(p, &p, 0); s[ns].va = strtoull(p + 1, &p, 0); s[ns].size = strtoull(p + 1, 0, 0); ns++; }
    n = g4_desc_load(b, sizeof b, strtoull(argv[2], 0, 0), strtoull(argv[3], 0, 0), s, ns);
  } else if (!strcmp(argv[1], "exec") && argc == 5) {
    g4_iova in[G4_MAX_IO], out[G4_MAX_IO]; int ni = pairs(argv[3], in), no = pairs(argv[4], out);
    n = g4_desc_exec(b, sizeof b, strtoull(argv[2], 0, 0), in, ni, out, no);
  } else if (!strcmp(argv[1], "parse") && argc == 3) {
    int fd = open(argv[2], O_RDONLY); struct stat st; if (fd < 0 || fstat(fd, &st)) { perror(argv[2]); return 1; }
    void *p = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0); g4_info I; char e[200];
    if (g4_parse(p, st.st_size, &I, e, sizeof e)) { printf("PARSE ERROR: %s\n", e); return 2; }
    printf("wrapper=%zu version=%u exec=0x%llx+0x%llx cluster=%u name=%s\n", I.wrapper, I.version,
           (unsigned long long)I.exec_off, (unsigned long long)I.exec_size, I.cluster, I.exec_name);
    for (int i = 0; i < I.nin; i++) printf("  in[%d]  %-24s %u B\n", i, I.in[i].name, I.in[i].size);
    for (int i = 0; i < I.nout; i++) printf("  out[%d] %-24s %u B\n", i, I.out[i].name, I.out[i].size);
    for (int i = 0; i < I.nseg; i++) printf("  seg[%d] val %u %-40s %s0x%llx +0x%llx\n", i, I.seg[i].index, I.seg[i].name,
                                            I.seg[i].scratch ? "scratch " : "@", (unsigned long long)I.seg[i].off, (unsigned long long)I.seg[i].size);
    return 0;
  }
  if (!n) { fprintf(stderr, "bad args or overflow\n"); return 1; }
  for (size_t i = 0; i < n; i++) printf("%02x", b[i]);
  printf("\n"); return 0;
}
