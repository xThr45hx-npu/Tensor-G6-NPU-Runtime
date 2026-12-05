// dspark.h — PrismML DSpark drafter (CPU) for Bonsai-27B; see dspark.c
#pragma once
typedef struct Dspark Dspark;
Dspark *dspark_load(const char *gguf_path, int window);          // window = cached context positions (drafter context_length 4096)
const int *dspark_target_layers(const Dspark *d);                // 5 target layer indices whose l_out feeds the drafter
int dspark_mask_token(const Dspark *d);
const float *dspark_output_norm(const Dspark *d);
void dspark_reset(Dspark *d, int pos);                          // empty cache, next context row = pos
int dspark_cached(const Dspark *d);                              // end of the cached context (next position to add)
void dspark_add_ctx(Dspark *d, const float *F, int n, int pos0); // F [n][5*5120] target taps for positions pos0..
void dspark_trunk(Dspark *d, int anchor, int start, float *out); // out [4][5120] normalized rows for the shared LM head
void dspark_markov(Dspark *d, const float *logits, int anchor, int nd, int *out);   // logits [4][vocab] -> nd draft tokens
void dspark_block_input(Dspark *d, int anchor, float *x);       // x [4][5120] trunk input rows (embedding + log-SNR)
void dspark_k_post(const Dspark *d, int l, float *k, int pos);  // raw k [512] of layer l -> per-head norm + rope at pos
float dspark_rope_base(const Dspark *d);
int dspark_window(const Dspark *d);
double dspark_markov_cand(const Dspark *d);                     // mean Markov candidates scored per step (pruned argmax)
void dspark_markov_a(const Dspark *d, int tok, float *a);      // Markov A row of tok (256 floats) for the NPU Markov program
int dspark_vocab(const Dspark *d);
