# How LiteRT runs a model on the Tensor NPU (JIT and AOT), and where we hook in

**Status:** gnarl, 2026-11-01. The flow section is verified from LiteRT source (google-ai-edge/LiteRT), from the strings in a shipping app's `libLiteRt.so` (Animates v1.7.2), and from the vendor libs' exports. Option A of the drop-in section was **verified on G6 the same day** (see the gate at the end); B and C are designs.

## The flow [verified]

1. **The app picks three directories** through LiteRT Environment options:
   - `kLiteRtEnvOptionTagCompilerPluginLibraryDir` (compiler plugins);
   - `kLiteRtEnvOptionTagDispatchLibraryDir` (vendor dispatch lib);
   - `kLiteRtEnvOptionTagCompilerCacheDir` (JIT cache).

   Nothing is searched system-wide. An app that ships only `libLiteRt.so`, like Animates, gets the Google Tensor plugin and dispatch lib from the Play `google_tensor_runtime` feature module. Without that module there's no NPU, and it falls back to GPU.
2. **`CompiledModel::Create` with an NPU accelerator** (`litert/runtime/compiled_model.cc`):
   - A model with a LiteRT build stamp (`IsCompiled`, i.e. AOT) skips the plugins.
   - Otherwise it runs `ApplyPluginsWithCaching`:
     1. Load the plugins from the plugin dir.
     2. Look up the JIT cache at `<cache>/<model>/<content_hash>/<config_hash>.tflite`. The key (`core/cache/compilation_cache.cc`) hashes the model content, the options, and each plugin's api version, hardware, manufacturer and **SDK version**. So a cache hit still needs a loaded plugin.
     3. On a miss, call the plugin's `Partition` + `Compile`. Each partition becomes a `DISPATCH_OP` carrying bytecode, and the result is saved to the cache.
3. **Google's Tensor compiler plugin on Android** (`vendors/google_tensor/adapter_odc.cc`) dlopens `/vendor/lib64/libedgetpu_litert.so` by absolute path and calls `EdgeTpuCompilerCompileFlatbuffer`. That's the vendor's on-device compiler, and its options are currently empty (TODO in source). On a host, `adapter_aot.cc` loads the beta SDK's `liblitert_plugin_compiler.so` instead.
4. **Execution:** the dispatch delegate loads `libLiteRtDispatch_GoogleTensor.so` from the dispatch dir. That dlopens `libedgetpu_litert.so` **by soname** (via public.libraries.txt, because absolute vendor paths are blocked for untrusted_app) and drives it through the SouthBound `thr*` API (`vendors/google_tensor/dispatch/sb_api*.{h,cc}`). It does not use DarwinnApi2.
5. **One vendor library does both jobs.** `libedgetpu_litert.so` (G4 and G6) exports the 5 `EdgeTpuCompiler*` on-device-compiler functions plus 60 `thr*` runtime functions.

## Ship a plain model and let the library carry the programs [design, untested]

A model we know ahead of time never needs compiling on the phone: we AOT it per target (beta SDK, seconds per target on a PC) and ship the programs. JIT only matters for unknown third-party models.

- **A. Our compiler plugin (preferred).** A `LiteRtCompilerPlugin` .so put in the app's plugin dir:
  - `Partition` claims the whole graph.
  - `Compile` does no compiling. It returns the precompiled bytecode for that model/partition, looked up by hash in a per-target bundle, together with the entry-point name the AOT compiler stamped.
  - LiteRT then builds the DISPATCH_OP, caches it, and Google's **stock** dispatch runs it. Beta-SDK AOT bytecode already runs through stock LiteRT dispatch on G6 (the Ani motion models, 2026-11-01).
  - App code is unchanged, but our .so has to sit in the dir the app passes. For APK-bundled plugins that means an APK mod; for feature-module apps, root to replace the split.
- **B. System-wide (root, risky).** Overlay `/vendor/lib64/libedgetpu_litert.so` with a wrapper that intercepts only `EdgeTpuCompilerCompileFlatbuffer` and forwards the other symbols. Every app's JIT would then go through us. But the same lib is the `thr*` runtime for system NPU users (AICore / Gemini Nano), so a bad wrapper breaks them. Last resort.
- **C. Replacing the dispatch lib** isn't needed for function. It's only worth doing to get libnpu's power control (memory power state 6, wake lock (6,6)) or DarwinnApi2 dispatch inside LiteRT apps.

## Gate for A: PASSED 2026-11-01 (`backends/litert_plugin/`)

Stock LiteRT + plain `ob_mb.tflite` + NPU accelerator + our plugin dir on G6:
- the plugin claimed 3/3 ops and served 356,032 B of precompiled bytecode with no compile;
- LiteRT applied it and built a DISPATCH_OP (DispatchDelegate, `fully_accel=1`);
- the output is **bit-identical to the AOT build**, cos 0.9999965 vs CPU fp32.

Google's own plugin in the same harness failed with "Failed to connect to the EdgeTPU vendor service".

Still open: the JIT cache dir (a second launch should skip Partition/Compile), and a run inside an app.
