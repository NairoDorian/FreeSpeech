# FreeSpeech

**Free, open source speech-to-text that runs on your own computer, written entirely in Rust.**

FreeSpeech 0.12.0 is a native desktop app built with [GPUI](https://www.gpui.rs/): no webview, no JavaScript runtime. Press a shortcut, speak, and the words appear in whatever field you were typing in. Speech recognition is local; the language-model features are optional and only talk to the backend you choose.

It began as a personal fork of [Handy](https://github.com/cjpais/Handy) by CJ Pais, the MIT-licensed foundation this project is built on, credited in [License](#license). It has since become its own project with its own name, identity and release line. A Handy install's settings, history, recordings and notes are brought over the first time FreeSpeech starts.

## What it does

**Dictation**

- Hold the shortcut to talk, or tap it to lock recording on (`Ctrl+Space` by default, `Escape` cancels; both can be rebound).
- Speech is gated by the engine's voice activity detector, with optional RNNoise noise suppression.
- Every model runs through [transcribe.cpp](https://github.com/NairoDorian/transcribe.cpp): Whisper, Parakeet, Moonshine, SenseVoice, Canary, Cohere, Voxtral, Qwen3-ASR, TinyASR and more, as GGUF files from the in-app catalog.
- Text is pasted, typed, or typed live while you speak.

**Multi-STT**

- Run several speech models on the same recording and merge their outputs with a language model.

**Language-model "brain"** (optional, for post-processing and merging)

- OpenAI- or Anthropic-compatible HTTP endpoints.
- A supervised local [`llama.cpp`](https://github.com/ggml-org/llama.cpp) server.
- [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) running Gemma 4 locally.
- The `agy` and `claude` command-line agents.

**Voice output**

- Text-to-speech through [audio.cpp](https://github.com/0xShug0/audio.cpp). Its runtime is not bundled: FreeSpeech loads it from the `tts-runtime` folder in the app data directory.

**Workspaces**

- **History** with audio playback, batch **file transcription**, **Live Mode** for long sessions, and the **Recall** vault of Markdown notes with optional encryption.
- **Statistics**: daily usage, decode latency percentiles and a per-model breakdown.

**Design**

- The Obsidian Precision Acoustic interface (a dark and a light theme) and the Resonant Acoustic Frame emblem.
- A recording overlay with a miniature scope, a **Live FFT** analyser with a circular view, and the **Épuré Live Canvas**: your transcript on pure black.

**Automation**

- `freespeech-cli` for headless work, and an **MCP** server so local agents can use the running app within the permissions you grant.

## Install

Download a build from the [releases page](https://github.com/NairoDorian/FreeSpeech/releases), install it, and start FreeSpeech. That page is the only distribution channel: there is no Homebrew cask or winget package.

Release builds from this source tree cover **Windows x64**, **macOS on Apple Silicon** and **Linux x64**. Other targets can be [built from source](BUILD.md) but are not built by the release workflow.

The installers run models on the CPU, on Vulkan, or on Metal on macOS. NVIDIA owners can download the CUDA add-on for their card from inside the app.

> **First launch:** the builds are not signed with a Microsoft or Apple developer certificate. On Windows, SmartScreen may say "Windows protected your PC": choose **More info → Run anyway**. On macOS, if the app "cannot be opened", allow it under **System Settings → Privacy & Security → Open Anyway**.

## Quick start from source

```bash
git clone https://github.com/NairoDorian/FreeSpeech.git
cd FreeSpeech
git config core.hooksPath .githooks   # once per clone

cargo xtask dev --cpu    # CPU and Vulkan, no CUDA toolkit needed
cargo xtask dev --fast   # adds CUDA kernels for your GPU only
```

You need a Rust toolchain, CMake, a C++ compiler and the Vulkan SDK (Windows and Linux). [BUILD.md](BUILD.md) lists the details for each platform.

## Command line

The desktop binary accepts flags that reach an instance already running:

```bash
freespeech --toggle                  # start or stop recording
freespeech --toggle-post-process     # the same, with post-processing
freespeech --cancel                  # cancel the current operation
freespeech --start-hidden            # start without showing the window
freespeech --help
```

`freespeech-cli` works without a window:

```bash
freespeech-cli devices                     # compute devices
freespeech-cli models --installed          # model ids
freespeech-cli transcribe recording.wav    # add --model, --language or --json
freespeech-cli bench recording.wav         # time repeated runs
freespeech-cli recall-export --output DIR  # export Recall notes (--decrypt if encrypted)
freespeech-cli mcp                         # MCP server on stdio
```

### Linux shortcuts on Wayland

Wayland may not let an app register a global shortcut. Bind the command `freespeech --toggle` to a key in your desktop environment or window manager, for example in Sway or i3:

```ini
bindsym $mod+o exec freespeech --toggle
```

For typing into other apps, install one of `wtype`, `kwtype` (KDE), `dotool`, `ydotool` or `xdotool` (X11).

## Transcription hook

An optional script can rewrite the text just before it is inserted. Put it in a `hooks` folder inside the app data directory:

- **Windows:** `hooks\transcription.exe`, `.cmd`, `.bat` or `.ps1` (the first one found is used).
- **macOS and Linux:** `hooks/transcription`, made executable with `chmod +x`.

The text arrives on stdin and what the script prints is inserted instead. Printing nothing inserts nothing. If the script fails, is cancelled or runs longer than 30 seconds, the original text is used.

```powershell
# %APPDATA%\com.nairodorian.freespeech\hooks\transcription.ps1
$text = -join $input
$text -replace '\s*\bnew line\b\s*', "`n"
```

## Where your data is

| Platform | App data directory                                                              |
| -------- | ------------------------------------------------------------------------------- |
| Windows  | `%APPDATA%\com.nairodorian.freespeech\` (logs under `%LOCALAPPDATA%`)           |
| macOS    | `~/Library/Application Support/com.nairodorian.freespeech/`                     |
| Linux    | `~/.local/share/com.nairodorian.freespeech/` (`$XDG_DATA_HOME` when it is set) |

A portable install keeps everything in a `Data/` folder beside the program.

### Installing a model by hand

If the app cannot download (a proxy or a restricted network), fetch the `.gguf` file in a browser and save it as `models/<publisher>/<repository>/<file name>` inside the app data directory, keeping the file name. For example:

```
models/handy-computer/parakeet-unified-en-0.6b-gguf/parakeet-unified-en-0.6b-Q8_0.gguf
```

from `https://huggingface.co/handy-computer/parakeet-unified-en-0.6b-gguf/resolve/main/parakeet-unified-en-0.6b-Q8_0.gguf`. `freespeech-cli models` lists the ids, which follow the same layout.

## Platform notes

- **Windows, apps run as administrator:** Windows does not let FreeSpeech paste or type into them unless FreeSpeech runs as administrator too. The transcript is still in History.
- **macOS, Bluetooth headsets:** recording from one lowers playback quality because Bluetooth switches to two-way audio. Use the built-in or an external microphone.
- **macOS, `fn` / Globe key:** shortcuts that use it only work on Apple keyboards. Third-party keyboards handle `Fn` in firmware and send nothing to the computer.

## Updates

Releases are signed with the project's own [minisign](https://jedisct1.github.io/minisign/) key. The public half is built into the app (`crates/fs-update`), and an update is applied only when its signature verifies. Set `FREESPEECH_DISABLE_UPDATER=1` to switch the updater off.

## Contributing

Bugs go to [issues](https://github.com/NairoDorian/FreeSpeech/issues); feature ideas to [discussions](https://github.com/NairoDorian/FreeSpeech/discussions). Read [CONTRIBUTING.md](CONTRIBUTING.md) first, and run `cargo xtask gate` before opening a pull request. The workspace layout and engineering rules are in [AGENTS.md](AGENTS.md).

## License

MIT License; see [LICENSE](LICENSE).

FreeSpeech is open-source software, but the FreeSpeech name, logo, icon, and brand assets are not open-source. Unofficial forks, rewrites, and redistributions must use their own branding and must not imply endorsement or affiliation.

The upstream **[Handy](https://github.com/cjpais/Handy)** project by CJ Pais is MIT licensed, and its copyright notice is preserved in [LICENSE](LICENSE) as the licence requires. All of FreeSpeech's own branding, naming and assets are original to this project. The Handy name, logo, icon and brand assets belong to their authors and are also not open-source: its mention here is attribution, not affiliation.

## Acknowledgments

- **Handy** by CJ Pais, the MIT-licensed speech-to-text application this project was forked from
- **Whisper** by OpenAI, for the speech recognition model
- **ggml** and **transcribe.cpp**, for cross-platform inference and acceleration
- **audio.cpp**, for text-to-speech
- **GPUI** by Zed Industries, for the native interface
- **TinyASR** by Telegram ([TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR), Apache-2.0), small live speech models, ported to transcribe.cpp by patricksamuelevans
- **Earshot** (pykeio), a fast voice activity detector, ported into transcribe.cpp
- **RNNoise** (Xiph) and **nnnoiseless**, for noise suppression, ported into transcribe.cpp (their license texts ship with the app)
- The community contributors who make FreeSpeech better
