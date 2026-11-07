#!/system/bin/sh
# run_jit.sh — TEST ONLY (gnarl). ob_mb on the G6 NPU three ways through stock LiteRT (com.box.gallery libs in G6_NPU_Models):
#   aot  = beta-SDK AOT tflite (control, as Opus ran the motion models)
#   ours = plain tflite, JIT via libLiteRtCompilerPlugin_g6serve.so serving the precompiled bytecode (no compile)
#   odc  = plain tflite, JIT via Google's own plugin -> vendor on-device compiler (libedgetpu_litert.so)
H=/data/data/com.termux/files/home
HUB=$H/agents/G6_NPU_Models
D=/data/local/tmp/gnarl_jit
export LD_PRELOAD=$H/litertlm_cli/libwaitfix.so
export LD_LIBRARY_PATH=$HUB:/system/lib64:/vendor/lib64
cd $D
echo "##### aot"
$D/motion_run_jit $D/compiled_Tensor_G6_ob_mb.tflite $HUB $D/out_aot 20 feats=$D/ob_mb.in.feats.bin 2>&1 | tail -12
echo "##### ours"
MR_PLUGIN_DIR=$D/plugin G6SERVE_BYTECODE=$D/ob_mb_g6.bytecode G6SERVE_ENTRY=subgraph_0_fn \
  $D/motion_run_jit $D/ob_mb.tflite $HUB $D/out_ours 20 feats=$D/ob_mb.in.feats.bin 2>&1 | tail -30
echo "##### odc"
MR_PLUGIN_DIR=$HUB $D/motion_run_jit $D/ob_mb.tflite $HUB $D/out_odc 20 feats=$D/ob_mb.in.feats.bin 2>&1 | tail -30
ls -la $D/out_*
