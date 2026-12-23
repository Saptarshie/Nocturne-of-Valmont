# Nocturne of Valmont v112 — Standalone Tauri v2 Desktop Project

This project packages the optimized **Nocturne of Valmont v112** engine with a native **Rust backend** (Tauri v2 + Axum + ONNX Runtime `ort` + Hugging Face `tokenizers`) so players get a single Windows `.exe` installer with **zero Python setup** and **bundled offline FLAN-T5 ONNX weights**.

## What Is Included
- `dist/index.html` — The verified, optimized **v112** game build (embedded directly into the `.exe` binary at compile time).
- `src-tauri/src/subconscious.rs` — Native Rust FLAN-T5 ONNX impulse classifier (`encoder_model_quantized.onnx` + `decoder_model_quantized.onnx` + `tokenizer.json`) with in-memory prompt caching.
- `src-tauri/src/server.rs` — Native Rust localhost bridge (`127.0.0.1` ephemeral port + per-launch `X-Valmont` session nonce) supporting:
  - Bundled offline FLAN-T5 (`/api/subconscious`, `/api/subconscious/batch`)
  - Any Custom OpenAI-Compatible API (`/api-config`, `/turn`)
  - Local Codex CLI (`/status`, `/login`, `/logout`, `/turn`) when installed
- `scripts/fetch_t5_model.ps1` — Automatically downloads quantized FLAN-T5 ONNX files from `Xenova/flan-t5-small` into `src-tauri/resources/fast/`.
- `Build_Windows_Exe.cmd` — One-click local Windows `.exe` installer builder.
- `.github/workflows/build-windows.yml` — Zero-setup GitHub Actions cloud build that produces the `.exe` installer on Microsoft's `windows-latest` runner.

---

## Option A: Build with Zero Local Setup (GitHub Actions — Recommended)
1. Create a new GitHub repository (public or private) and upload the extracted contents of this folder (including the hidden `.github/` folder).
2. Open the **Actions** tab on GitHub and click **Build Nocturne of Valmont v112 Windows Installer** → **Run workflow**.
3. Wait ~5–8 minutes for the cloud Windows runner to download FLAN-T5, compile Rust, and package the LZMA-compressed NSIS installer.
4. Download **`Nocturne-of-Valmont-v112-Windows-Installer`** from the completed workflow run's **Artifacts** section.

---

## Option B: Build Locally on Windows (One-Click)
**Prerequisites (one-time on the build PC only — end users need none of these):**
1. [Node.js LTS](https://nodejs.org/)
2. [Rustup](https://rustup.rs/) (`x86_64-pc-windows-msvc` default)
3. [Visual Studio C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) (*Desktop development with C++* workload)

**Build:**
1. Extract this ZIP to a short path (e.g. `C:\ValmontTauri`).
2. Double-click **`Build_Windows_Exe.cmd`**.
3. When finished, the standalone installer opens automatically in:
   `src-tauri\target\release\bundle\nsis\Nocturne of Valmont_1.12.0_x64-setup.exe`

End users simply run that single `.exe` installer — WebView2, the Rust server, ONNX Runtime, and FLAN-T5 weights are all handled automatically.
