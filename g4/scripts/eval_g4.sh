#!/system/bin/sh
# eval_g4.sh: LFM2.5-8B-A1B quality + speed on the G4 — CPU vs NPU dense (int4+Hadamard / int4 / bf16). Results -> eval.txt
cd /data/local/tmp/lfm/bin-npu; R=/data/local/tmp/lfm/eval.txt; : > $R
E="env -u LD_PRELOAD LD_LIBRARY_PATH=. G4NPU_KERNELS=/data/local/tmp/lfm/g4npu_kernels"
H=../LFM2.5-8B-A1B-Q4_0-denseBF16.gguf; Q=../LFM2.5-8B-A1B-Q4_0.gguf
P="-f ../wiki.test.raw -c 512 --chunks 8 -t 4 --no-repack"
echo "== completion: hybrid, NPU int4+Hadamard (decode)" >> $R
$E G4NPU_W=i4 G4NPU_HR=1 timeout 900 ./llama-completion -m $H -p "The three primary colors of light are" -n 48 --temp 0 -t 4 -no-cnv --no-repack 2>/dev/null >> $R; echo >> $R
ppl() { tag=$1; shift; echo "== $tag" >> $R; s=$(date +%s); "$@" > /data/local/tmp/lfm/ppl_$tag.log 2>&1; echo "rc=$? $(( $(date +%s) - s )) s" >> $R; grep -E "Final estimate|g4npu:" /data/local/tmp/lfm/ppl_$tag.log >> $R; }
ppl A_q40_cpu        $E GGML_DISABLE_G4NPU=1 timeout 1800 ./llama-perplexity -m $Q $P
ppl B_hybrid_cpu     $E GGML_DISABLE_G4NPU=1 timeout 1800 ./llama-perplexity -m $H $P
ppl C_npu_i4_hr      $E G4NPU_W=i4 G4NPU_HR=1 G4NPU_MAX_M=512 timeout 3600 ./llama-perplexity -m $H $P
ppl D_npu_i4_norot   $E G4NPU_W=i4 G4NPU_HR=0 G4NPU_MAX_M=512 timeout 3600 ./llama-perplexity -m $H $P
ppl E_npu_bf16       $E G4NPU_W=bf16 G4NPU_MAX_M=512 timeout 3600 ./llama-perplexity -m $H $P
echo "== bench decode: hybrid NPU int4+Hadamard" >> $R
$E G4NPU_W=i4 G4NPU_HR=1 timeout 900 ./llama-bench -m $H -p 0 -n 32 -t 4 -r 3 --repack off 2>&1 | grep -E "^\|" >> $R
echo "== bench decode: hybrid CPU" >> $R
$E GGML_DISABLE_G4NPU=1 timeout 900 ./llama-bench -m $H -p 0 -n 32 -t 4 -r 3 --repack off 2>&1 | grep -E "^\|" >> $R
echo ALLDONE >> $R
