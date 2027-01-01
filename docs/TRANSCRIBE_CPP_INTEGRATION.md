# FreeSpeech and transcribe.cpp: paired development contract

Last audited: 2026-10-16. FreeSpeech and the local transcribe.cpp fork are developed
together. Inspect the engine's implementation when changing capture-to-inference
behavior, and inspect FreeSpeech's real use when changing the engine. Do not infer the
consumer contract from an upstream README or an old plan alone.

## Local peer discovery and branch safety

- App: `C:/Users/Z/Downloads/PROJECTS/Handy_V2`.
- Engine: normally `../transcribe-fork`, or
  `C:/Users/Z/Downloads/PROJECTS/transcribe-fork`.
- A managed feature worktree may live elsewhere. Use `git worktree list` in the
  engine to find `codex/vad-integration` before reading VAD development; the
  canonical folder may still be on main with unrelated uncommitted work.
- Read both `AGENTS.md` files, engine `CONTRIBUTING.md`, app
  [performance rules](PERFORMANCE.md), and the engine's
  `docs/freespeech-engine-integration.md`. That note is the reciprocal source map.
- The engine's `docs/fork/README.md` is the entry point to what the fork
  changes against upstream: defaults that differ (each with its off switch),
  the API it adds, and its document map. `docs/environment-variables.md`
  lists every runtime switch it reads.
- Read the engine's
  `docs/plans/2026-10-three-tier-super-vad-and-firered-architecture-plan.md` for
  current VAD/RNNoise work, instead of treating September prose as current code.
- Inspect both branch/dirty states before editing. Preserve unrelated work and
  do not switch, reset, merge or update the peer merely to inspect it. If it is
  absent, report the boundary assumptions that remain unverified.

## Files to read together

| Change                                        | App sources                                                                                  | Engine sources                                                                                                  |
| --------------------------------------------- | -------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Stream defaults / API / lifecycle             | `src-tauri/src/managers/transcription.rs`, all StreamOptions builders                        | `include/transcribe.h`, `src/transcribe-asr.cpp`, Rust `streaming.rs` / `session.rs`                            |
| VAD policy and timing                         | `managers/audio.rs`, `audio_toolkit/vad/{mod,gate}.rs`, SpeechClock in `audio/recorder.rs`   | `src/transcribe-vad-gate.*`, `src/transcribe-earshot*`, Rust `earshot.rs` (`VadGate`, `score_frames`)           |
| Noise suppression / sample rate / final tails | `audio_toolkit/audio/{denoise,resampler,recorder}.rs`                                        | `src/transcribe-denoise.cpp`, `src/transcribe-rnnoise.*`, Rust `denoise.rs` (`Denoiser`); ASR takes 16 kHz mono |
| Pause/chunk/text ownership                    | `multi_stt_stream.rs`, `multi_streaming.rs`, `live_mode.rs`, `file_transcription.rs`         | Stream cursors, finalize behavior and family-specific silence handling                                          |
| Diagnostics / history                         | `live_fft/`, `managers/history.rs`, `settings.rs`, `shortcut/mod.rs`                         | Raw scores, voiced/retained states and their distinct telemetry contracts                                       |
| Built dependency                              | `src-tauri/Cargo.{toml,lock}`, `scripts/check-transcribe-deps.ts`, `native_build_identity()` | Public ABI hash, generated bindings, native install and model composite options                                 |

Before the VAD merge, the engine's embedded Earshot occupied
`src/transcribe-vad.*`. The VAD integration separates it into
`src/transcribe-earshot.*` so the upstream Silero role can coexist. Locate symbols
with `rg` if the engine checkout has another layout.

## Verified current behavior and outstanding work

At audit time app HEAD was `51a69d55` on `Handy_Multi_STT`. Its committed lock
referenced engine `ba949120`; the dirty working lock referenced `468e8776`.
Neither implies that a running executable was rebuilt against that revision.
`TRANSCRIBE_DIR` / `TRANSCRIBE_PREBUILT_DIR` can select a prebuilt native install,
and the Tauri runner can refresh git pins. Record actual build provenance for
comparisons; do not change pins as a side effect of a documentation task.

Capture currently owns mono conversion, optional 48 kHz RNNoise, 16 kHz framing,
Rust Earshot and SmoothedVad, the speech clock and UI taps. Native ASR streams
use `..Default::default()`, whose engine VAD default is true: capture filtering
can be followed by another Earshot evaluation inside each engine stream. The
app VAD toggle and sensitivity slider currently control the Rust detector;
engine telemetry is not the source of the app's speaking indicator or WPM.
The ownership fix remains planned, not implemented by these notes.

RNNoise's probability gate, Earshot's keep/drop policy and semantic endpointing
are three different operations. Suppression defaults off; when enabled it uses
480-sample / 10 ms frames at 48 kHz. Strength zero still runs the network and
any enabled probability gate. Preserve dry/wet alignment, tails, resets, raw
audio, FFT tap points and live settings when changing this chain.

SmoothedVad's circular buffer is already preallocated. Remaining candidates are
allocating Rubato output plus another copy in `FrameResampler::process_chunk`,
and per-model `frame.to_vec()` calls in `StreamRouter::feed`. Measure these
before attributing speedups to a language change or stacking more VAD models.

The app's 450 ms pre-roll, 60 ms onset and 450/1650 ms offline/streaming tails
round up to whole Earshot frames. Its speech clock defers short pauses and only
counts them when speech resumes. Embedded engine telemetry has different
hangover accounting. History re-analysis at threshold 0.5 is another policy;
imported files do not currently use the microphone denoise/VAD chain.

Upstream Silero VAD was merged in `c63b18e2` on 2026-10-10. Its standalone role
supports streaming probabilities with partial-frame buffering and offline
segments; the latest public API has no live START/END iterator. The local
`codex/vad-integration` engine worktree prepares that code on top of fork main
`692350de`, without committing. FireRed, Smart Turn, shared engine pre-roll and
the RNNoise frontend remain proposals. Read current Git status before assuming
any of these changes have landed or that the app consumes them.

## Working rules across the pair

1. Trace capture -> preprocessing -> queue -> ASR feed/finalize -> displayed text
   and telemetry, in both projects, before editing defaults or moving work.
2. Give each transform one owner per source; share prepared audio across models.
   Keep original-time and retained-audio coordinates explicit. A late detector
   cannot recover speech discarded earlier.
3. Preserve UI controls, source taps, cancellation, error handling, final tails,
   WPM monotonicity, Live Mode and Multi-STT chunk ownership. Preserve R2T2's
   documented silence-skip opt-out.
4. Keep C ABI additions compatible and regenerate/review all bindings. Test the
   app against the actual new native build, not merely an unchanged Cargo pin.
5. Update this note, the engine's reciprocal note, and the active plan together
   when responsibility or behavior changes. Label proposals and historical
   measurements; do not promise zero clipping/hallucinations or mobile battery
   savings without corresponding evidence.
6. Follow each repo's verification policy for the changed layer. A headless ASR
   replay may bypass microphone/VAD/RNNoise/UI; use capture/queue metrics and
   paired raw/processed quality checks for preprocessing claims.

The [September plan](archive/2026-09-native-earshot-vad-and-freespeech-integration-plan.md) (archived) is
historical context. This note corrects its former claim that engine VAD was
unused and its unverified UI/WPM parity promises. New work follows the revised
plan in the local engine checkout.

## Research follow-up: 2026-10-16

The engine VAD worktree now carries revision 8 of the roadmap, plus
`docs/research/2026-10-vad-preprocessing-evidence.md` and
`docs/plans/2026-10-voxlock-voice-isolation-plan.md`. Read them before changing
preprocessing. The source-level review found different Rust/C++ hysteresis and
hangover rounding, toggle resets that can discard pending audio, and unbounded
per-model feed channels. A deterministic source probe separates buffer delay
from compute time; it is not a FreeSpeech ASR performance claim.

VoxLock is an optional enrolled-speaker waveform-isolation candidate. Its live
auto-enrollment initially passes through audio, so short dictation needs an
explicit pre-enrolled profile if isolation is promised from the start. Keep
profile/UI/storage in the app and share one native audio context across all
ASR models. File/meeting workflows must opt in rather than lose other speakers
implicitly. No runtime, dependency, profile feature or audio default was changed
by this research update. The plan records feasibility and native port gates.

The revision 9 follow-up adds the engine's
`docs/plans/2026-10-audio-frontend-contract.md`: read it for physical/prepared/
retained/text timelines, capture gap positions, the recorder Stop handshake,
model locks and skip-aware acceptance. Preserve Multi-STT's text/drain gate
when adding semantic endpointing. The VoxLock plan now includes an executed
identity-stub wrapper probe; this is not a real-model quality result.

## Update: 2026-11-14 (engine side)

Read [the November handoff](2026-11-transcribe-fork-handoff.md) first. Since
the audit above: `codex/vad-integration` was committed, merged into engine `main`
and deleted, so Silero (`transcribe_cpp::vad`) and the engine Earshot
(`transcribe_cpp::earshot`) both live on `main`; the engine took upstream 0.4.2
and ggml 1.0, gained a language allowlist (`RunOptions::allowed_languages`,
`allowlist_letters`) and a CPU Whisper fix, and is pushed at `63fd4906`. No app
code changed. One measured VAD fact for the ownership decision above: the
engine stream gate (enabled by default for FreeSpeech's streams) drops a whole quiet
utterance (−62 dBFS RMS) that streams correctly with the gate disabled —
details and the recommended single owner are in the handoff, §3.

## Update: 2026-11-15 (app side, plan only)

The user asked for the app work. The ordered plan is
[`2026-11-freespeech-update-master-plan.md`](2026-11-freespeech-update-master-plan.md):
engine bump to `cfb07a12` (Phase 2), `VadGate` + `Denoiser` + `score_frames`
replacing the Rust `earshot` / `nnnoiseless` layers with `enable_vad = false`
on every native stream (Phase 5), and "languages I speak" through
`RunOptions::allowed_languages` plus upstream Handy's spoken-language detector
(Phase 6). No app code changed with this note; update this section as each
phase lands.

## Update: 2026-11-17 (app side, Phase 5 landed)

The engine owns VAD and noise suppression; the paragraphs of the 2026-10-16
audit about Rust Earshot, `SmoothedVad` and the double gate are history.

- Capture: one `transcribe_cpp::VadGate` per recorder (`SpeechGate`, fed one
  256-sample frame per call), its threshold moved in place by the slider and
  its hangover set per recording (450 / 1650 ms). Onset and pre-roll are
  passed explicitly; the exit edge is the engine's derived one (corrected
  2026-11-18, below). FreeSpeech's `SpeechClock` still counts the gate's raw
  `voiced` verdict; the gate's own clock is not read.
- Noise suppression: `transcribe_cpp::Denoiser` inside `DenoiseChain`; params
  cross the FFI only when a slider moved; `flush` replaces the silent frame.
- Streams: `StreamOptions { enable_vad: false, .. }` at the live builder,
  `benchmark_stream` and `replay_stream_once`. The engine's per-stream silence
  gate no longer runs on audio the app already filtered.
- History re-analysis: `transcribe_cpp::score_frames` + the same
  two-threshold rule (`vad::voiced_ms`).
- Removed crates: `earshot`, `nnnoiseless`.
- Behaviour change: no −45 dBFS pre-gate; the quiet FLEURS French clip
  (−62 dBFS RMS, peak −47.5 dBFS) reads 76 % voiced through
  `vad_speech_clock_probe`, where the old pre-gate scored every frame 0 — the
  live app lost that clip at capture. Correction to the 2026-11-14 note: at
  `cfb07a12` the engine stream gate no longer empties that clip's stream
  (a headless Nemotron replay transcribes it with the gate on and off); the
  empty transcript was measured on the earlier engine.

## Update: 2026-11-18 (engine `8b27bc6b`)

The pin moved from `cfb07a12` to `8b27bc6b` (six engine commits: the app's
own integration note, the Parakeet GPU decoder and conformer attention on
CUDA, the Granite / Qwen3 step pipeline, review fixes, the whole-fork audit,
and the docs reorganization under `docs/fork/`). No Rust API the app uses
changed. What it means here:

- **Fix in the app, found by the engine's `vad-gate` change.** `SpeechGate`
  passed `exit_threshold` explicitly. The engine treats an explicit exit as
  the caller's fixed edge, and keeps it across `set_threshold`, so the VAD
  slider moved mid-session left the gate exiting at the old edge: raised to
  0.7 it still left speech at 0.35, lowered to 0.3 both edges sat at 0.3 and
  the hysteresis was gone (at `cfb07a12` the same call clamped the old exit
  under the new threshold, wrong the same way). The gate now gets no exit
  edge, so the engine derives `max(t - 0.15, 0.01)` at construction and on
  every change. `gate.rs`'s `the_exit_edge_follows_every_threshold_change`
  checks every frame's verdict against the rule over the gate's own scores,
  and `vad_speech_clock_probe` does the same on a real recording.
- **GPU speed, no app change.** On CUDA / ROCm / Vulkan Parakeet's TDT and
  RNN-T predictor + joint run on the model's GPU (decode 2.7x for v3 to 5.2x
  for Nemotron on CUDA, byte-identical transcripts; F32 copies of the
  decoder weights add a little VRAM per loaded Parakeet model). Canary,
  Cohere, Sortformer and GigaAM no longer send attention to the CPU on CUDA
  (encoder 1.8-2.45x). Granite, Qwen3-ASR and R2T2 launch each greedy step
  while the previous one runs, and keep that pipeline's buffers per session,
  so a decode no longer `cudaFree`s mid-run and stalls the other models of a
  Multi-STT setup. Those figures are the engine's (CUDA, RTX 4070 Laptop).
  Measured through the app on the CPU lane's Vulkan and CPU devices, old pin
  against new, same app code: transcripts identical in all 18 cases, Vulkan
  1.24-1.51x faster for Nemotron and the three Parakeets, R2T2 batch 1.10x,
  Granite and Qwen3 level, CPU level everywhere. On CUDA (fast-lane builds of
  both pins): Nemotron 2.06-2.45x batch and 1.63-1.71x streaming, Parakeet
  Ultra / v3 / Redux 1.34-1.80x, Granite / Qwen3 / R2T2 level. **One
  regression:** on the Intel iGPU (Vulkan) the Parakeet-family models are
  3-10 % slower because the engine now runs their decoder on every Vulkan GPU,
  integrated ones included; `TRANSCRIBE_PARAKEET_DEVICE_DECODER=0` restores
  the old numbers, and the fix (keep an IGPU on the host decoder by default)
  is the engine's. R2T2 streaming on the RTX's Vulkan read 1-3 % slower but
  showed no code-level cause (laptop GPU clock drift). Details in
  [STT_BENCHMARKS.md](STT_BENCHMARKS.md). Switches
  to turn each engine change off are in the engine's `docs/fork/README.md`.
- **Streaming fixes the app inherits.** Stream text never commits or shows
  half a UTF-8 character. The silence fast-path fixes (timeline mapping, the
  16 ms loudest-window onset check, NaN thresholds) do not apply: every app
  stream runs with `enable_vad = false`.
- **Third-party notices.** The engine compiles Earshot (MIT), RNNoise through
  nnnoiseless (BSD-3-Clause), Silero VAD, cJSON and audio.cpp ports into the
  library, and now installs their texts under `share/licenses/transcribe/`.
  `build.rs` (`stage_engine_licenses`) copies them into
  `resources/licenses/transcribe/`, which every bundle ships, macOS's static
  build included.
- **Build cache.** `TRANSCRIBE_MODELS` is now part of the native cache key and
  each cache root keeps its newest `TRANSCRIBE_CACHE_KEEP` (6) entries. The
  runner's per-lane roots (`cpu-only`, `local-<hash>`, `matrix-<hash>`) are
  never eviction candidates: only `<os>_<arch>_<env>_<16 hex>` names are.
  `TRANSCRIBE_PREBUILT_DIR` still aliases `TRANSCRIBE_DIR`.
- **Plugin search order** (`arch-dl` builds only, which no app posture
  enables): registered directories, `TRANSCRIBE_ARCH_DIR`, the library's
  folder; the model's folder only with `TRANSCRIBE_ARCH_SEARCH_MODEL_DIR=1`,
  never the working directory. `arch_plugins.rs` registered the models folder
  and its `arch/`, which would have undone that refusal (registered
  directories are searched first); it no longer does, and it registers the
  shipped locations (beside the executable) before the user's plugins folder,
  so a stale hand-dropped module cannot replace a shipped one.
- The log callback no longer unwinds a panic into C (`fern` with both
  standard streams closed), which would have aborted the app.

## Update: 2026-11-18 (engine `e5d0af8d`)

- Pin moved to `e5d0af8d`: the Parakeet / Nemotron decoder stays on the host
  for an integrated GPU (the iGPU regression measured above), discrete CUDA,
  ROCm and Vulkan unchanged; the choice is per session from the model's own
  device, so a Multi-STT set on CUDA and the iGPU gets each its own. No API
  change. Through the app: Intel iGPU back to `cfb07a12`'s numbers, RTX
  Vulkan keeps the GPU decoder ([STT_BENCHMARKS.md](STT_BENCHMARKS.md)).
- **Lane cross-contamination.** The engine's build script restores its cache,
  or installs, into the same `OUT_DIR` whatever the configuration, and
  neither removes what the previous configuration installed: after a
  `dev:fast` build a `dev:cpu` build kept `ggml-cuda.dll`, the library
  loaded it from that folder (a CPU-lane exe listed a CUDA device), the app
  staged it and the engine saved it into the CPU cache entry. App side,
  `build.rs` prunes `ggml*.dll` it did not stage from the development
  directories. Engine side, the fix is to clear `OUT_DIR`'s install tree
  before a cache restore or `cmake --install` (and the cache entry before a
  save), and to prune stale ggml DLLs in `stage_windows_dlls`.
- Pin moved to `b34474e6`, that engine-side fix (only
  `bindings/rust/sys/build.rs` and its README; no library, API or ABI
  change). The CMake build tree is kept, so incremental builds stay
  incremental; the app's own pruning in `build.rs` stays as well.

## Update: 2026-11-25 (engine `60644e11`)

Moved by `bun run update` (the git pin tracks the fork's `main`), from
`b34474e6`. What changed for the app:

- **Parakeet takes `RunOptions::vocabulary`** (upstream #221, `35d86179`):
  the TDT and RNN-T greedy decoders use the terms as phrase boosting, and the
  model advertises `Feature::Vocabulary` for every non-CTC head. FreeSpeech reads
  the feature per model (`vocabulary_for_model`), so Parakeet batch runs now
  send the custom words and skip the fuzzy post-correction with no app change.
  Streaming and CTC heads ignore the terms; FreeSpeech's live streams never sent
  them, so they keep the fuzzy correction. Boosting only re-ranks a token the
  model already chose to emit, so it cannot produce the read-back
  `echoes_vocabulary` guards against.
- **Cargo 1.100's build-dir layout** (upstream #264, `4ae6a164`): the
  binding finds the Windows DLLs under the new per-unit `build/<crate>/<hash>/
out` folders. Needed by the stable 1.100 / nightly 1.102 toolchains the app
  now builds with (the app's `build.rs` staged 13 runtime files on the first
  build).
- **ggml 1.0.0** (`cfa237c2`, then master `d9fe7bff`, examples only).
- **System BLAS off by default** (`a0729fa5`): libtranscribe no longer links
  OpenBLAS on Linux (Apple keeps Accelerate); the engine measured no
  significant difference. FreeSpeech dropped the OpenBLAS runtime dependency from
  its deb / rpm bundles, BUILD.md and CI on 2026-11-27, porting upstream
  Handy `1f2e9ea9` (#2565), which made the same change after a Linux build.
  `-DTRANSCRIBE_USE_SYSTEM_BLAS=ON` in `TRANSCRIBE_CMAKE_ARGS` restores the
  old link (and would need `libopenblas` back in the bundles).
- The fork's own lint cleanup for clippy 1.100 / nightly and refreshed
  dependencies. No API or ABI change the app calls.

Verified: CPU-lane `cargo check`, `clippy --all-targets` and the Rust test
suite (see the dependency commit).

## Update: 2026-11-18 (app side, a contract the app now relies on)

- **`ErrorKind::Backend` from run / feed / finalize is now load-bearing.**
  FreeSpeech's in-process recovery (upstream `2eab8fc`, adapted; `transcription.rs`
  `BackendRunError`, `transcribe_recovering`) drops an engine whose `run`
  returned it, reloads the model once on the same backend, then on CPU for
  the session; a stream whose `feed` returned it stops feeding and the batch
  path recovers at stop. The engine maps every C++ exception at its API to
  `TRANSCRIBE_ERR_BACKEND`, which is what makes a Vulkan device-lost
  recoverable. Keep that mapping; a backend failure reported as another kind
  would be retried on the broken engine forever.
- **A CUDA fault still ends the process.** ggml's CUDA backend reports errors
  through `GGML_ABORT`, so nothing comes back to recover from. Upstream
  survives it only by running the engine in a worker process (declined for
  FreeSpeech, D2). An engine-side option to return CUDA errors as
  `TRANSCRIBE_ERR_BACKEND` instead of aborting would make CUDA, the first-
  choice backend, recoverable too; the app needs no change for it.

## Update: 2026-12-14 (`transcribe.cpp` 0.6.0, R2T2 streaming fix, `audio.cpp` ports, and `text.full` finalization)

- **Engine 0.6.0 (`c5d6ebe0`) and `transcribe-cpp-types`:** FreeSpeech now pins
  `transcribe-cpp`, `transcribe-cpp-sys`, and the new pure-Rust
  `transcribe-cpp-types` crate at `0.6.0` (`c5d6ebe0`, ggml 1.2.0). Both
  `src-tauri/Cargo.toml` (`[patch.crates-io]`) and
  `scripts/check-transcribe-deps.ts` track all three packages.
  `KNOWN_ARCHES` (`src-tauri/src/managers/model_capabilities.rs`) adds
  `cohere_v2`, `granite_speech5_ctc`, `nemotron3_diar`, `ecapa_tdnn`, `sava`,
  `silero_vad`, and `smart_turn`; `native_streaming_latency_kind`
  (`src-tauri/src/managers/model.rs`) maps `nemotron-labs-unified-asr` to
  `ParakeetBuffered`.
- **`audio.cpp` ports in the engine (`transcribe.cpp` `309734eb`, deps `c5d6ebe0`):**
  - `patches/ggml/0105-vulkan-uma-prefer-host-cached.patch`: on UMA Vulkan
    devices, prefer `eDeviceLocal | eHostVisible | eHostCoherent | eHostCached`
    first so ggml 1.2.0's `ggml_vk_buffer_host_read_direct` takes the zero-copy
    cached path instead of staging copies (`audio.cpp #1616`).
  - `src/arch/cohere_v2/{align.h,align.cpp,model.cpp}`: parallelized host CTC
    `log_softmax_stats` normalization across `s->n_threads` (`audio.cpp #1654`),
    cutting host word-timestamp cost with bit-identical output.
  - Bumped engine Rust (`serde* 1.0.230`, `cc 1.14.0`, `find-msvc-tools 1.18`)
    and TypeScript (`koffi 3.5.0`, `@types/node 26.6.12`, `typescript`
    `7.2.0-dev.20261214.1`) dependencies.
- **RNNoise & VAD verification:** confirmed FreeSpeech already runs both in
  `transcribe.cpp` — `src-tauri/src/audio_toolkit/audio/denoise.rs` uses
  `transcribe_cpp::Denoiser` (no `nnnoiseless` crate),
  `src-tauri/src/audio_toolkit/vad/{gate,mod}.rs` uses `transcribe_cpp::VadGate`
  and `score_frames` (no Rust `earshot` crate), and `transcription.rs` sets
  `enable_vad: false` in all 3 engine stream/run configs so VAD runs once in
  capture. Engine embeds Earshot 1.2.2; `audio.cpp`'s Earshot 2.0.0 (`#1519`)
  is tracked as a dedicated future follow-up.
- **R2T2 streaming fix (`transcribe.cpp` `dcf35d6a`):** fixed three bugs in
  `src/arch/qwen3_asr/r2t2-stream.cpp` that caused dropped sentences and
  mid-stream prefix divergence:
  1. Warm-up ticks (`chunk_id < k_unfixed_chunk_num = 2`) no longer publish
     non-empty `fixed_text` before `build_stream_prefix` begins conditioning on
     the prefix.
  2. `R2T2StreamState::locked_prefix_raw` enforces a monotonic committed-prefix
     floor across ticks, trims trailing ASCII whitespace before committing, and
     uses `decode_rollback_prefix`'s UTF-8 `U+FFFD` guard on `final_flush` as
     well as non-final ticks.
  3. `drain_chunks` passes `max_new_tokens = 0` (full dynamic decode budget) on
     `final_flush` and scales non-final ticks covering `> 800 ms` of coalesced
     audio up to 256 tokens instead of truncating at 32 tokens.
- **App-side authoritative finalization and live display reconciliation
  (`src-tauri/src/managers/transcription.rs`):**
  - `StreamCmd::Finalize` now reads `final_stream_text(&text)` (`&text.full`),
    not `text.display()`, and delivers `(&finalized_text, "")` to
    `notify_stream_text_sink` and `DirectStreamWriter`. Because
    `committed_text` is strictly append-only and can freeze if any re-attending
    model revises an earlier byte while `finalize()` clears `tentative_text`,
    reading `text.display()` dropped every sentence after that point from
    pasted text, history, Multi-STT, and Live Mode.
  - `StreamCmd::Feed` also wakes on `update.result_changed` and reconciles
    `(text.committed, text.tentative)` against `text.full` via
    `reconcile_stream_display` (splitting on the longest common UTF-8
    char-aligned prefix when diverged) so the live overlay and direct writer
    never show a seam glitch or drop a revised tail.

## Update: 2026-12-14 (`transcribe.cpp` `48f4fd70`: Earshot 2.0.0 VAD, frontend & Parakeet CPU perf, CUDA pool-trim lock)

- **Engine pin updated (`c5d6ebe0` → `48f4fd70`):**
  - **Earshot 2.0.0 default VAD (`5515d09c`):** `transcribe.cpp` now ships
    Earshot 2.0.0 (`Version::V2`, 0 Q15 LSB diff vs upstream Rust, 0.946 vs
    0.923 F1, 1.45×–1.74× faster streaming & batch) behind the unchanged
    `transcribe_vad_*`, `transcribe_vad_gate_*`, and
    `transcribe_vad_score_frames` C ABI. `TRANSCRIBE_EARSHOT_VERSION=1` selects
    the bundled Earshot 1.2.2 network for A/B comparison. FreeSpeech needs no
    API changes and immediately uses Earshot 2.0.0 for capture gating and
    history re-analysis.
  - **Mel & Kaldi-Fbank frontends (`33b4f56e`):** precomputed `RealFftPow2`,
    fused single-pass pow2 mel + AVX2/NEON filterbank dot, radix-5 non-pow2
    `n_fft=400` DFT, and SIMD/threaded `KaldiFbank` (1.5×–3.4× faster mel).
  - **Parakeet TDT & streaming RNN-T CPU decoder (`dc9ca65b`):** packed
    `g_Wxh` + fused `ggml_custom_4d` LSTM cell, hoisted `pred_proj`, 1-node
    `JointGraph`/`JointGraphBatch`, adaptive streaming RNN-T joint batching +
    cross-chunk predictor state cache, and cutoff-pruned `token_confidence`.
  - **CUDA pool-trim safety (`2041d6fc`):** `ggml_backend_cuda_trim_pools` now
    waits on `ggml_cuda_lock` / `ggml_cuda_lock_counter == 0` before
    synchronizing and unmapping VMM pools (ported from `audio.cpp#1598`),
    preventing Multi-STT CUDA graph capture races.

## Update: 2026-12-16 (Confucius4-R2T2 1.7B upgraded quants & 0.6B catalog + local probe)

- **Catalog updated (`scripts/gen_catalog.py` + `src-tauri/src/catalog/catalog.json`):**
  - Under `davidxifeng/Confucius4-R2T2-gguf` (`Confucius4-R2T2`, 1.7B): upgraded
    `Q4_K_M` to `r2t2-1.7b-q4_k_m.gguf` (`1,318,213,440` B, `4.37%` full 4,733-clip
    FLEURS), added `Q3_K_M` (`r2t2-1.7b-q3_k_m.gguf`, `1,194,350,400` B, `4.52%`)
    from `Nairod785/Confucius4-R2T2-1.7B-GGUF` pinned at
    `66d1eb220580db18986630c44c45b934ff05d1e6`, and set `default_quant` to `"Q4_K_M"`.
  - Added `Confucius4-R2T2 0.6B` (`Nairod785/Confucius4-R2T2-0.6B-GGUF`, pinned at
    `f6a9611f9a59e50ae5909b2997b165d850f9d83b`) with `Q6_K` (`r2t2-0.6b-q6_k.gguf`,
    `680,541,600` B, `7.10%`, default) and `IQ4_XS` (`r2t2-0.6b-iq4_xs.gguf`,
    `560,789,408` B, `7.29%`), wired to `NativeStreamingLatencyKind::R2T2ChunkMs`
    (80–2000 ms continuous chunk slider).
- **Local GGUF header detection (`model_capabilities.rs` + `model.rs`):**
  - `CapabilityProbe::from_metadata` now recognizes foreign `audiocpp` packages
    with `audiocpp.model_spec.family == "confucius4_r2t2"` as `qwen3_asr`
    (`Compatibility::Compatible`, `supports_streaming = true`,
    `supports_language_detect = true`, `supports_translation = false`), and
    `native_streaming_latency_kind` also matches `r2t2-` filename hints so
    manually dropped R2T2 1.7B / 0.6B GGUFs work cleanly.
- **Engine requirement note:** `r2t2-1.7b-q4_k_m.gguf` and `r2t2-0.6b-q6_k.gguf`
  use only stock `Q4_K`/`Q6_K`/`Q8_0` weights, while `r2t2-1.7b-q3_k_m.gguf`
  (`Q3_K`), `r2t2-0.6b-iq4_xs.gguf` (`Q5_1`/`IQ4_XS`), and `confucius4-r2t2-0.6b`
  variant detection require building FreeSpeech against the updated
  `transcribe-fork` engine commit (either locally via `TRANSCRIBE_DIR` or once
  `transcribe-fork` `main` is pushed and `Cargo.lock` bumped).

## Update: 2026-12-24 (`transcribe.cpp` `60a7c1af`: ggml 1.3.0, runtime shaderc, dep refresh)

- **Engine pin updated (`d89b743a` → `60a7c1af`):**
  - `src-tauri/Cargo.lock` now pins
    `git+https://github.com/NairoDorian/transcribe.cpp?branch=main#60a7c1af727649f7386a6ce5eb6f2034e9e71729`
    (`check:no-downgrade` green).
  - Pulls in `ggml v1.3.0` (`1b7fc2e9`) with refreshed patches `0101`/`0102`/`0103`
    (coexisting with upstream `GGML_TYPE_PTQ1_0 = 143` and `uint3 ne33` shared-mask
    indexing), Rust/npm/Python/CI/`clang-format 23.1.8` refreshes, and 27/28
    relocked `scripts/envs/*` environments.
  - **Vulkan build note (`ggml v1.3.0`):** `ggml-vulkan` now builds `shaderc`
    v2026.4 from source via `ExternalProject_Add` / `FetchContent` from
    `codeload.github.com`. If GitHub downloads stall on IPv6/TLS, pre-fetch the
    4 SHA256-verified tarballs listed in
    `ggml/src/ggml-vulkan/cmake/shaderc/sources.json` via `curl -4` and pass
    `-DGGML_VULKAN_SHADERC_SOURCE_DIR=<path>` via `CMAKE_ARGS` or
    `TRANSCRIBE_CMAKE_ARGS`.
  - No C ABI or Rust wrapper API changes; FreeSpeech builds against the new pin
    unchanged.

## Update: 2026-12-26 (`transcribe.cpp` `bb2e1d34`: fork audit bug fixes)

- **Engine pin updated (`60a7c1af` → `bb2e1d34`):**
  - `src-tauri/Cargo.lock` now pins
    `git+https://github.com/NairoDorian/transcribe.cpp?branch=main#bb2e1d34825cefc095433fcf92d9db983cc454ed`
    (only the 3 `transcribe-cpp*` `source` lines changed; `check:no-downgrade`
    green).
  - Pulls in code commit `957e07ee` (11 triple-checked fork audit fixes and
    regression tests): `0101` `ggml_backend_cuda_clear_graph` locking and
    `cudaDeviceSynchronize()`, `conformer.cpp` strided GLU `ggml_sigmoid`,
    `cohere_v2/align.cpp` `run_on_threads`, deadlock-free Earshot v1/v2 barrier
    abort on launch failure, scalar `compute_filterbank_dot` bounds and exact
    zero-bin `compute_magnitude_spectrum_f32`, Parakeet `token_confidence`
    non-finite guards, `KaldiFbankFrontend` `n_threads` propagation (`1` in
    batch loops), non-pow2 `pad_mode == "none"`, `RealFftPow2::ready()` guards,
    and C ABI `catch (...)` in `denoise`/`vad_gate`.
  - No C ABI or Rust wrapper API changes; FreeSpeech builds against the new pin
    unchanged.

## Update: 2026-12-31 (`transcribe.cpp` `3cac337f`: ggml 1.4.0, TinyASR)

- **Engine pin updated (`bb2e1d34` → `3cac337f`):**
  - `src-tauri/Cargo.lock` pins the three `transcribe-cpp*` crates at that
    commit, moved by `bun scripts/check-transcribe-deps.ts`.
  - Pulls in ggml 1.4.0 and the `tinyasr` family. The full model set, which
    every lane builds, includes it.
- **TinyASR in the app** (Telegram's streaming recognizers, Apache-2.0;
  the engine's page is its `docs/models/tinyasr.md`):
  - Three catalog entries (`AUTHORED_MODELS` in `scripts/gen_catalog.py`):
    `fr-de`, `en-es-it-pt`, `en-ru-uk`, Q8_0. The files are on the engine's
    GitHub release `0.6.0-fork.1`, which must therefore stay; a catalog file's
    `url` is what downloads from outside Hugging Face. The speed and accuracy
    scores are provisional.
  - The engine answers a GPU request with an error, so `resolve_model_backend`
    gives CPU to every TinyASR file (`runs_on_cpu_only`), and the backend
    pickers offer Auto and CPU only.
  - A pack hears one language per run and detects none. The app already turns
    Auto into a language for such models: in a batch run through the spoken
    languages and the detector, in a live stream through the one spoken
    language, else English, else the pack's first.
  - Its streams decode with `RunOptions::vocabulary`, so live runs send the
    custom words and skip the fuzzy correction (`vocabulary_for_stream`).
  - No latency control: a pack gives text every 320 ms (`fr-de` 640 ms). The
    end-of-turn head of two packs is not used.
- **Parakeet and Nemotron streams take the vocabulary too** (engine `0ca4c37`),
  so `vocabulary_for_stream` sends it to every Parakeet model with
  `Feature::Vocabulary` (the CTC heads have none). R2T2's streams still do not
  read it.
- **Engine mends the app gets without a change** (`2da3b7b`): committed text
  that stopped growing after a lone-space token, Parakeet Unified streams
  keeping all their audio, aborted Parakeet feeds losing finished chunks, short
  Hindi and Bengali transcripts on Qwen3-ASR. Sessions with more than 512
  threads are refused; the app never sets a thread count.
- ggml 1.4.0's Vulkan build compiles and runs a small shaderc test program, and
  fuses ops with shaders compiled at run time. If a Vulkan device misbehaves,
  `GGML_VK_DISABLE_CODEGEN=1` and `GGML_VK_DISABLE_GRAPH_REPLAY=1` tell which
  half is at fault.
