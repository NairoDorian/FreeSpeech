{
  description = "FreeSpeech — real-time speech to text";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    { self, nixpkgs }:
    let
      supportedSystems = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      forAllSystems = nixpkgs.lib.genAttrs supportedSystems;
      version = (fromTOML (builtins.readFile ./Cargo.toml)).workspace.package.version;

      # Native libraries, shared by the package build and the dev shell.
      # Keep in sync: a dependency needed to compile goes here.
      buildLibs =
        pkgs: with pkgs; [
          alsa-lib
          dbus
          fontconfig
          freetype
          libxkbcommon
          openssl
          shaderc
          spirv-headers
          vulkan-headers
          vulkan-loader
          wayland
          libx11
          libxcb
        ];

      # Libraries the app opens at run time with dlopen, which the linker
      # therefore records nowhere.
      runtimeLibs =
        pkgs: with pkgs; [
          libxkbcommon
          vulkan-loader
          wayland
          libx11
          libxcb
        ];

      buildTools =
        pkgs: with pkgs; [
          cmake
          ninja
          pkg-config
          shaderc # glslc, for the engine's Vulkan shaders
          rustPlatform.bindgenHook
        ];
    in
    {
      packages = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          lib = pkgs.lib;
          combinedAlsaPlugins = pkgs.symlinkJoin {
            name = "combined-alsa-plugins";
            paths = [
              "${pkgs.pipewire}/lib/alsa-lib"
              "${pkgs.alsa-plugins}/lib/alsa-lib"
            ];
          };
        in
        {
          freespeech = pkgs.rustPlatform.buildRustPackage {
            pname = "freespeech";
            inherit version;
            src = self;

            cargoLock = {
              lockFile = ./Cargo.lock;
              # Fetch git dependencies with builtins.fetchGit, so no output hash
              # has to be updated when a pin moves. Fine for a standalone flake
              # (nixpkgs itself does not allow it).
              allowBuiltinFetchGit = true;
            };

            # .cargo/config.toml tunes local builds to the host CPU; a package
            # must run on any machine of its system.
            postPatch = ''
              sed -i '/target-cpu=native/d' .cargo/config.toml
            '';

            nativeBuildInputs = buildTools pkgs ++ [ pkgs.makeWrapper ];
            buildInputs = buildLibs pkgs;

            # cmake is here for the engine's build script, not for this
            # derivation's own configure step.
            dontUseCmakeConfigure = true;

            cargoBuildFlags = [
              "-p"
              "freespeech"
              "-p"
              "freespeech-cli"
            ];

            env = {
              OPENSSL_NO_VENDOR = "1";
              TRANSCRIBE_MODEL_SET = "full";
              TRANSCRIBE_CMAKE_ARGS = "-DTRANSCRIBE_CUDA=OFF";
              # The engine is a shared library with loadable backend modules,
              # installed below in $out/lib/freespeech.
              RUSTFLAGS = "-C link-arg=-Wl,-rpath,$ORIGIN/../lib/freespeech";
            };

            # Tests need audio devices, model files and a Vulkan device, none of
            # which the build sandbox has.
            doCheck = false;

            # The engine's libraries are build-script outputs, which the default
            # install step does not copy.
            postInstall = ''
              manifest=$(find target -name transcribe-link.json -path '*/lib*/*' -print -quit)
              if [ -z "$manifest" ]; then
                echo "error: transcribe-link.json not found in target/" >&2
                exit 1
              fi
              prefix=$(dirname "$(dirname "$manifest")")
              mkdir -p $out/lib/freespeech
              # Only the installed folders: the CMake build tree beside them
              # holds second copies of the same libraries.
              for dir in "$prefix"/lib "$prefix"/lib64 "$prefix"/bin; do
                if [ -d "$dir" ]; then
                  find "$dir" -name '*.so*' -exec cp -a -n -t $out/lib/freespeech {} +
                fi
              done
              if [ -d "$prefix/share/licenses/transcribe" ]; then
                mkdir -p $out/share/licenses/freespeech
                cp -r "$prefix/share/licenses/transcribe" $out/share/licenses/freespeech/
              fi

              # The 256 px icon `cargo xtask icons` writes, once it is
              # committed; the 32 px tray icon otherwise.
              if [ -f packaging/icons/freespeech-256.png ]; then
                install -Dm644 packaging/icons/freespeech-256.png \
                  $out/share/icons/hicolor/256x256/apps/freespeech.png
              else
                install -Dm644 crates/fs-platform/assets/tray/tray_color_idle.png \
                  $out/share/icons/hicolor/32x32/apps/freespeech.png
              fi
              mkdir -p $out/share/applications
              printf '%s\n' '[Desktop Entry]' 'Type=Application' 'Name=FreeSpeech' \
                'Exec=freespeech' 'Icon=freespeech' 'Terminal=false' \
                'Categories=Utility;AudioVideo;' > $out/share/applications/freespeech.desktop
            '';

            # Self-update cannot work against an immutable /nix/store path, so
            # the Nix-built package always disables the updater.
            postFixup = ''
              for bin in freespeech freespeech-cli; do
                wrapProgram $out/bin/$bin \
                  --prefix LD_LIBRARY_PATH : "${lib.makeLibraryPath (runtimeLibs pkgs)}" \
                  --set ALSA_PLUGIN_DIR "${combinedAlsaPlugins}" \
                  --set FREESPEECH_DISABLE_UPDATER 1
              done
            '';

            meta = {
              description = "A free, open source, and extensible speech-to-text application that works completely offline";
              homepage = "https://github.com/NairoDorian/FreeSpeech";
              license = lib.licenses.mit;
              mainProgram = "freespeech";
              platforms = supportedSystems;
            };
          };

          default = self.packages.${system}.freespeech;
        }
      );

      # NixOS module for system-level integration (udev, input group)
      nixosModules.default =
        { lib, pkgs, ... }:
        {
          imports = [ ./nix/module.nix ];
          programs.freespeech.package = lib.mkDefault self.packages.${pkgs.stdenv.hostPlatform.system}.freespeech;
        };

      # Home-manager module for per-user service
      homeManagerModules.default =
        { lib, pkgs, ... }:
        {
          imports = [ ./nix/hm-module.nix ];
          services.freespeech.package = lib.mkDefault self.packages.${pkgs.stdenv.hostPlatform.system}.freespeech;
        };

      # Development shell for building from source
      devShells = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
        in
        {
          default = pkgs.mkShell {
            nativeBuildInputs =
              buildTools pkgs
              ++ (with pkgs; [
                rustc
                cargo
                rustfmt
                clippy
                rust-analyzer
              ]);
            buildInputs = buildLibs pkgs;

            LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath (runtimeLibs pkgs);
            # The same posture as the package: no CUDA toolkit needed.
            TRANSCRIBE_CMAKE_ARGS = "-DTRANSCRIBE_CUDA=OFF";

            shellHook = ''
              echo "FreeSpeech development environment"
              echo "Run 'cargo xtask dev --cpu' to start"
            '';
          };
        }
      );
    };
}
