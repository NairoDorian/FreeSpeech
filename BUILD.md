# Building FreeSpeech

FreeSpeech is a Cargo workspace. Every task runs through Cargo, and the repository's own automation is `cargo xtask` (see `xtask/`). No JavaScript toolchain is needed.

> FreeSpeech began as a fork of the MIT-licensed [Handy](https://github.com/cjpais/Handy) project by CJ Pais and is now its own project, on `main` of `NairoDorian/FreeSpeech`.

## Prerequisites

Everywhere:

- [Rust](https://rustup.rs/), latest stable
- [CMake](https://cmake.org/download/) on `PATH`: transcribe.cpp is compiled from source
- A C++ compiler
- Optional: `cargo-nextest` (faster tests) and `sccache` (used for the C and C++ compiles)

### Windows

- Visual Studio 2022 or its Build Tools, with the C++ workload
- [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) (`winget install KhronosGroup.VulkanSDK`), needed on x86_64 even for CPU builds; open a new terminal afterwards so `VULKAN_SDK` is set
- [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) 13.x, only for `--fast` and `--full`
- [NSIS](https://nsis.sourceforge.io/) 3.x, only for the installer

Windows on ARM is CPU-only and needs neither SDK.

### macOS

Xcode Command Line Tools (`xcode-select --install`) and `brew install cmake ninja`. Apple Silicon uses Metal; Intel Macs build the engine without a GPU backend.

### Linux

GCC 12 or newer (or Clang 16+), since the engine is C++23, plus the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) and, for `--fast` and `--full`, the CUDA Toolkit.

```bash
# Ubuntu / Debian
sudo apt install build-essential clang libclang-dev pkg-config cmake ninja-build \
  libasound2-dev libdbus-1-dev libssl-dev libfontconfig-dev libfreetype-dev \
  libxkbcommon-dev libxkbcommon-x11-dev libwayland-dev \
  libx11-dev libx11-xcb-dev libxcb1-dev \
  libvulkan-dev glslc spirv-headers
```

## Get the source

```bash
git clone https://github.com/NairoDorian/FreeSpeech.git
cd FreeSpeech
git config core.hooksPath .githooks   # once per clone
```

## Run and build

```bash
cargo xtask dev --cpu                          # the usual working loop
cargo xtask build --release -p freespeech -p freespeech-cli
cargo xtask build --check --changed            # cargo check what you touched
```

### Build lanes

| Lane     | Engine configuration                                 | Use it for                                             |
| -------- | ---------------------------------------------------- | ------------------------------------------------------ |
| `--cpu`  | CUDA off, its own native cache. **The default**      | Everyday work and release installers                   |
| `--fast` | CUDA for the local GPU only (`auto`)                 | Changes to the GPU path: kernels, devices, VRAM, speed |
| `--full` | The full CUDA architecture matrix (`default`)        | Checking CUDA across GPU generations                   |

Every lane compiles all model families in, and Vulkan stays on where the platform has it. The CUDA modules users download are built per architecture by `gpu-backends.yml`.

The first build compiles the native engine and takes a while. `cargo xtask prune --dry-run` shows what can be removed from `target/`; without `--dry-run` it removes it.

## Test and verify

```bash
cargo xtask test --changed          # packages you touched and their dependents
cargo xtask test -p fs-core         # one package
cargo xtask test --group headless   # core, headless, ui, apps or all
cargo xtask gate --quick            # formatting, layers, identity (the commit hook)
cargo xtask gate                    # plus clippy -D warnings and the tests
cargo xtask gate --check-fresh      # also fails if GPUI units were rebuilt
```

## Icons

```bash
cargo xtask icons
```

Regenerates the window, tray and packaging icons from the code in `xtask/src/icons.rs`. Commit what it writes.

## Package (Windows)

`package` stages what is already built, so build first:

```bash
cargo xtask build --release -p freespeech -p freespeech-cli
cargo xtask package --release --portable
```

The installer and the portable folder land in `target/dist/`. Add `--dry-run` to stage the payload without running NSIS.

macOS (`.app.tar.gz`) and Linux (`.AppImage`, `.deb`) packages are assembled by `.github/workflows/release.yml`.

## Release

Run the **Release** workflow from GitHub Actions. It:

1. Reads the version from `[workspace.package]` in `Cargo.toml` and creates a draft release.
2. Builds and packages Windows x64, macOS arm64 and Linux x64.
3. Builds the CUDA add-ons through `gpu-backends.yml`.
4. Signs the artifacts, writes `latest.json` and `SHA256SUMS.txt`, and attaches everything to the draft.
5. Publishes, if you asked it to and the artifacts were signed.

`cargo xtask release --version X.Y.Z --dir <artifacts> --base-url <url>` is the manifest step on its own. It expects a `.sig` file beside each artifact.

### Signing key

Updates are verified with a minisign key. The public half is `PUBLIC_KEY` in `crates/fs-update/src/verify.rs`. CI reads the private half from the `TAURI_SIGNING_PRIVATE_KEY` repository secret (or `FREESPEECH_SIGNING_PRIVATE_KEY`), with `TAURI_SIGNING_PRIVATE_KEY_PASSWORD` if the key has a password. The secret keeps its old name so existing setups go on working.

Never commit the private key, and keep a backup outside the build machine: installed copies reject updates signed by any other key.

The builds carry no Authenticode or Apple Developer ID signature; the macOS app is signed ad hoc.

## Nix / NixOS

`flake.nix` packages FreeSpeech for `x86_64-linux` and `aarch64-linux`:

```bash
nix build .#freespeech
nix develop        # Rust toolchain, CMake, Ninja and the native libraries
```

The Nix build is CPU and Vulkan, and disables the updater (`FREESPEECH_DISABLE_UPDATER=1`), which cannot write to `/nix/store`.

```nix
inputs.freespeech.url = "github:NairoDorian/FreeSpeech";

# NixOS: the package and the udev rule for global hotkeys
imports = [ inputs.freespeech.nixosModules.default ];
programs.freespeech.enable = true;
users.users.you.extraGroups = [ "input" ];

# home-manager: a systemd user service that starts it with the session
imports = [ inputs.freespeech.homeManagerModules.default ];
services.freespeech.enable = true;
```

## Troubleshooting

### Windows: path-limit errors (`MSB3491`, `FTK1011`, `MSB6003`)

The native Vulkan build nests deeply enough to pass Windows' 260-character limit. transcribe.cpp normally works around this with a short NTFS junction under `%LOCALAPPDATA%\tcs`. If the junction is blocked, use a short target directory:

```powershell
$env:CARGO_TARGET_DIR = "C:\h"
```

### Windows: SPIRV-Headers not found

Some Vulkan SDK installs do not expose `SPIRV-HeadersConfig.cmake`. Install the header-only package with vcpkg and point CMake at it:

```powershell
vcpkg install spirv-headers:x64-windows
$env:CMAKE_PREFIX_PATH = "$env:VCPKG_INSTALLATION_ROOT/installed/x64-windows" -replace '\\','/'
```

### macOS: Accessibility stays enabled but the app cannot paste after a rebuild

Ad-hoc signed builds get a new code identity each time, while the old Accessibility entry still looks enabled. Reset it and grant it again:

```bash
tccutil reset Accessibility com.nairodorian.freespeech
```

### Linux: shared libraries

The engine's shared libraries (`libtranscribe`, ggml and its backend modules) are built under `target/<profile>/build/`. `cargo run` finds them; a binary copied elsewhere needs them beside it or on its rpath, which is what the packages do (`/usr/lib/FreeSpeech`).
