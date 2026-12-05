#!/system/bin/sh
# kld_g4.sh: KL divergence of each variant vs the hybrid model on CPU (BF16 dense + stock Q4_0 experts) = the reference.
# Isolates the cost of the dense-weight path: stock Q4_0 dense (CPU) vs NPU int4+Hadamard / int4 / bf16.
cd /data/local/tmp/lfm/bin-npu; R=/data/local/tmp/lfm/kld.txt; : > $R; B=/data/local/tmp/lfm/kld_base.bin
E="env -u LD_PRELOAD LD_LIBRARY_PATH=. G4NPU_KERNELS=/data/local/tmp/lfm/g4npu_kernels"
H=../LFM2.5-8B-A1B-Q4_0-denseBF16.gguf; Q=../LFM2.5-8B-A1B-Q4_0.gguf
P="-f ../wiki.test.raw -c 512 --chunks 4 -t 4 --no-repack"
echo "== base: hybrid CPU (BF16 dense)" >> $R
$E GGML_DISABLE_G4NPU=1 timeout 2400 ./llama-perplexity -m $H $P --kl-divergence-base $B > /data/local/tmp/lfm/kld_base.log 2>&1; echo "rc=$?" >> $R
kld() { tag=$1; shift; echo "== $tag" >> $R; s=$(date +%s); "$@" --kl-divergence-base $B --kl-divergence > /data/local/tmp/lfm/kld_$tag.log 2>&1; echo "rc=$? $(( $(date +%s) - s )) s" >> $R
        grep -E "Mean    KLD|Same top p|Mean    PPL\(Q\)|RMS Δp|Maximum KLD|99.0%   KLD" /data/local/tmp/lfm/kld_$tag.log >> $R; }
kld q40_cpu_dense      $E GGML_DISABLE_G4NPU=1 timeout 2400 ./llama-perplexity -m $Q $P
kld npu_i4_hr          $E G4NPU_W=i4 G4NPU_HR=1 G4NPU_MAX_M=512 timeout 3600 ./llama-perplexity -m $H $P
kld npu_i4_norot       $E G4NPU_W=i4 G4NPU_HR=0 G4NPU_MAX_M=512 timeout 3600 ./llama-perplexity -m $H $P
kld npu_bf16           $E G4NPU_W=bf16 G4NPU_MAX_M=512 timeout 3600 ./llama-perplexity -m $H $P
rm -f $B; echo ALLDONE >> $R
