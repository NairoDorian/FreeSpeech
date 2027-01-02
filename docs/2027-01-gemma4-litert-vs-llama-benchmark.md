# Gemma 4 E2B Head-to-Head Benchmark: LiteRT-LM 0.21.0 vs llama.cpp (RTX 4070 Laptop GPU)

**Date:** 2027-01-02  
**Machine:** Windows 11 x64 · NVIDIA GeForce RTX 4070 Laptop GPU (8,188 MiB VRAM, driver `621.47`, baseline VRAM `1,528 MiB`)  
**Script:** `scratch/bench_gemma4_litert_vs_llama.py` (strict real measurements; zero synthetic estimates)

## Software & Models Under Test

| Runtime             | Version / Build                                                                                                                 | Model Artifact                                                                               | Size                       |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- | -------------------------- |
| **LiteRT-LM**       | `litert-lm 0.21.0` + `ai-edge-litert-sdk-nvidia 2.5.1` (`tensorrt-rtx-cu12-libs 1.7.1.116`, `nvidia-cuda-runtime-cu12 12.9.79`) | `litert-community/gemma-4-E2B-it-litert-lm` (`gemma-4-E2B-it.litertlm`, mixed 2/4/8-bit QAT) | 2.31 GiB (2,481,831,936 B) |
| **llama.cpp**       | `llama-server.exe` (CUDA, `n_slots = 4`, `kv_unified = true`, `-ngl 99 -c 4096`)                                                | `gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf` (Unsloth QAT)                                           | 2.40 GiB                   |
| **llama.cpp + MTP** | Same `llama-server.exe` with `-md mtp-gemma-4-E2B-it-Q4_0.gguf`                                                                 | `mtp-gemma-4-E2B-it-Q4_0.gguf` (56.5 MiB)                                                    | —                          |

> **Critical CLI discovery (`litert-lm 0.21.0`):**
>
> - NVIDIA TensorRT-RTX runs via **`--backend=npu`** (NOT `gpu`, which runs LiteRT's ML Drift WebGPU backend).
> - `litert-lm serve` reads backend/cache/thinking/speculative settings exclusively from `--config <config.json>` (`"backend"` enum is `["cpu", "gpu", "npu"]`; `"auto"` is rejected and must be omitted).
> - FreeSpeech's `crates/fs-app/src/llm/litert.rs` has been aligned to this exact schema (`TensorRtRtx -> "npu"`, `Auto -> omitted`, `cache = "disk"`, `thinking = false`, per-supervisor `--config`).

---

## 1. Raw Kernel Throughput (`litert-lm benchmark`, 256 prefill / 256 decode, 4096 ctx)

| Backend                                         |                         Cold Init |    Warm Init (Disk Cache) |               Prefill Speed |           Decode Speed |               TTFT |                 Peak VRAM |
| ----------------------------------------------- | --------------------------------: | ------------------------: | --------------------------: | ---------------------: | -----------------: | ------------------------: |
| **LiteRT-LM TensorRT-RTX (`--backend=npu`)**    | 199.77 s _(one-time AOT compile)_ | **2.22 s** _(90× faster)_ | **3,351.6 – 4,126.6 tok/s** | **71.8 – 121.7 tok/s** | **70.3 – 90.3 ms** |             **2,629 MiB** |
| **LiteRT-LM ML Drift WebGPU (`--backend=gpu`)** |                           68.32 s |                    6.56 s |     1,156.8 – 4,035.5 tok/s |      43.8 – 70.0 tok/s |    77.7 – 244.1 ms |         2,843 – 2,856 MiB |
| **LiteRT-LM XNNPACK (`--backend=cpu`)**         |                            7.05 s |                         — |                  74.9 tok/s |             4.89 tok/s |         3,620.8 ms | 1,535 MiB _(OS baseline)_ |

**Takeaway (Raw Kernels):** On RTX 4070 Laptop GPU, **TensorRT-RTX (`npu`) is 3× faster to warm-start (2.22 s vs 6.56 s), up to 1.7× faster in decode (121.7 vs 70.0 tok/s), and uses ~214 MiB less VRAM than ML Drift WebGPU (`gpu`)**, and ~15–25× faster than XNNPACK CPU. First-ever launch compiles TensorRT AOT engines (~3.3 min) into `litert_nvidia_tensorrt_aot_cache/` next to the model, after which every subsequent start takes ~2.2 s.

---

## 2. Real End-to-End FreeSpeech HTTP `/v1/chat/completions` Benchmark

Three realistic FreeSpeech dictation workloads, SSE streaming, `temperature = 0.0`, `thinking = false` (`--reasoning off --reasoning-budget 0` on `llama-server.exe`, `"thinking": false` in `litert-lm` config), 1 warm-up + 3 timed runs (**median reported**):

- **P1 (`p1_short_cleanup`):** 25-word raw dictation with fillers (`um`, `uh`, `like`) -> ~27 output tokens.
- **P2 (`p2_tech_cleanup`):** 120-word technical dictation (GPUI, CUDA, WASAPI, SQLite, TensorRT, FFT) -> ~115 output tokens.
- **P3 (`p3_multi_stt_merge`):** 3-model Multi-STT consensus merge (Parakeet V3 + Whisper Large V3 Turbo + Nemotron Streaming) -> ~31 output tokens.

### Median End-to-End Results

| Server / Backend                               |  First Warmup |                    P1 Short Cleanup (27 tok) |                     P2 Tech Cleanup (~115 tok) |                  P3 Multi-STT Merge (31 tok) |     Peak VRAM |
| ---------------------------------------------- | ------------: | -------------------------------------------: | ---------------------------------------------: | -------------------------------------------: | ------------: |
| **`llama-server.exe` CUDA (`QAT UD-Q4_K_XL`)** |    **564 ms** | **40.3 ms TTFT · 91.3 tok/s · 325 ms total** | **48.5 ms TTFT · 86.4 tok/s · 1,365 ms total** | **74.1 ms TTFT · 87.9 tok/s · 426 ms total** |     3,027 MiB |
| **`litert-lm serve` TensorRT-RTX (`npu`)**     |      7,363 ms |  2,083 ms TTFT · 24.0 tok/s · 3,172 ms total |    2,771 ms TTFT · 48.6 tok/s · 4,787 ms total |  3,011 ms TTFT · 54.5 tok/s · 3,571 ms total | **2,639 MiB** |
| **`litert-lm serve` ML Drift (`gpu`)**         |    111,410 ms |  9,081 ms TTFT · 7.5 tok/s · 12,565 ms total |   5,234 ms TTFT · 21.9 tok/s · 10,072 ms total |  2,888 ms TTFT · 48.7 tok/s · 3,949 ms total |     2,866 MiB |
| **`llama-server.exe` CUDA + MTP (`-md`)**      | _Load assert_ |            _Failed on load (see note below)_ |                                              — |                                            — |             — |

> **Note on `llama-server.exe` + Gemma 4 MTP draft (`mtp-gemma-4-E2B-it-Q4_0.gguf`):**
> Passing `-md mtp-gemma-4-E2B-it-Q4_0.gguf` to this local `llama-server.exe` build failed during initialization with `GGML_ASSERT(ubatch->embd_state && "this graph requires a state embedding, see llama_batch_ext_set_embd_state()")` (Gemma 4's MTP head requires dedicated MTP support rather than standard `-md` external draft loading in this build). Plain CUDA `gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf` loaded and served cleanly.

---

## 3. Analysis & Recommendation for FreeSpeech

1. **Why `llama-server.exe` CUDA wins end-to-end HTTP dictation latency today (325 ms vs 3,172 ms = 9.7× faster on P1):**
   - Although raw LiteRT-LM TensorRT-RTX kernels achieve **70–90 ms TTFT** and **up to 121.7 tok/s** in `litert-lm benchmark`, `litert-lm 0.21.0`'s Python HTTP server (`litert-lm serve`) creates and tears down a fresh conversation/session on every `/v1/chat/completions` request, adding **~2.0–3.0 s of per-request session overhead**.
   - `llama-server.exe` keeps persistent C++ KV slots warm (`kv_unified = true`), achieving **40–74 ms TTFT** and **86–91 tok/s** over HTTP, delivering sub-half-second dictation cleanup (**325 ms**) and Multi-STT consensus merging (**426 ms**).
2. **Where LiteRT-LM shines today (and why FreeSpeech ships both):**
   - **Lower VRAM footprint:** LiteRT-LM TensorRT-RTX uses **2,639 MiB peak VRAM** vs **3,027 MiB** for `llama-server.exe` (~388 MiB savings — meaningful when sharing an 8 GB laptop GPU with a CUDA STT model!).
   - **Cross-vendor NPU acceleration:** On Intel Core Ultra laptops (**OpenVINO NPU**) and Apple Silicon Macs (**Apple Core AI / ANE**), LiteRT-LM unlocks ultra-low-power NPU execution that `llama.cpp` does not support.
   - **Long-context & future server pooling:** Once `litert-lm serve` eliminates per-request conversation teardown (or FreeSpeech embeds LiteRT-LM's C API directly), TensorRT-RTX's **4,127 tok/s prefill** and **121.7 tok/s decode** will directly challenge or beat `llama.cpp` on RTX GPUs as well.
3. **FreeSpeech Default Recommendation:**
   - **NVIDIA RTX GPUs (dictation cleanup / Multi-STT merge today):** Prefer **`llama-server.exe` CUDA** for lowest real-time latency (~325–426 ms), or **LiteRT-LM TensorRT-RTX (`--backend=npu`)** when conserving GPU VRAM alongside heavy STT models.
   - **Intel NPU / Apple Silicon NPU / zero-CUDA laptops:** Use **LiteRT-LM** (`OpenVINO NPU`, `Core ML`, or `ML Drift GPU`) with `gemma-4-E2B-it` / `gemma-4-E4B-it`.
