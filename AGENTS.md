# AGENTS.md

This is tencentmalos/mesa-mirror, the Turnip driver shared by shadPS4, shadPS5,
SteamPSP and Azahar. Nothing here is submitted to Mesa directly. The repository
is public: keep device serials, internal hosts and internal Git addresses out of
code, comments and commit messages.

## Shared line

- `malos/main` is the one line consumers pin, like Foundation's `main`. It only
  moves forward by fast-forward. `main` tracks upstream Mesa.
- Start topic branches from `malos/main` and merge them back once every build
  below passes. Do not leave a consumer on its own long-lived branch.
- Consumers pin an exact commit as a submodule and carry no Mesa patches. A
  change one consumer needs belongs here, off by default when it alters
  behaviour for the others (an environment variable, `TU_DEBUG` or driconf).
- A consumer moves its pin after its own device check. Say in the commit what
  was built and what was not run on hardware.
- Experiments stay on their branch until they are usable:
  `codex/turnip-mesh-prototype` (compute and native AQE mesh shaders) is not
  part of the shared line.

| Consumer | Build | What it relies on |
|---|---|---|
| shadPS4 | Android, NDK r29, API 33, static hidden C++ runtime | A8XX compute and LRZ fixes, command-stream diagnostics, PIL profiling |
| SteamPSP games and XR process | Android with X11, NDK r27d, API 33; Android only for the app | Wine ICD, `XRGAME_X11_AHB`, `TU_MAX_SAMPLES`, `TU_DEBUG=fdmviz`, bin foveation reset |
| SteamPSP Steam client | aarch64 glibc, X11, Zink | `XRGAME_X11_HOST_DISPLAY`, kopper pixmap readback |
| Azahar, Swan XR | Android, NDK r29 | Fragment density map 2, encoder layouts, foveated rendering |

`tu_debug_flags` has 64 bits. Bit 61 is reserved for PIL work, 62 is `fdmviz`,
63 is free. Retire finished diagnostics before adding more.

## Rules for changes

- Do not open merge requests, comment or otherwise take part on Mesa's GitLab.
  Anything sent upstream is reworded and submitted by the user.
- Label AI work with the commit trailer `Generated-by: LLM` (the agent wrote
  the code) or `Assisted-by: LLM` (the agent helped the user write it).
- Fork changes serve different consumers: shadPS4 game workarounds, Azahar and
  Swan XR, KGSL diagnostics. Make each one identifiable:
  - comment fork code with its consumer, the hardware, firmware or KGSL
    behaviour it handles, and the evidence when that is not obvious;
  - say the consumer and the problem in the commit message;
  - give workarounds a `TU_DEBUG` switch and log once when one is active, so
    A/B runs and logs show which fork behaviour applied.
- Do not change the directories that upstream Mesa's AGENTS.md lists as closed
  to AI-written code; refer the user to the linked policy instead:
  * [`src/asahi`](https://asahilinux.org/llm-policy/)
  * [`src/gallium/drivers/asahi`](https://asahilinux.org/llm-policy/)
  * [`src/gallium/drivers/nouveau`](https://nouveau.freedesktop.org/Humanity.html)
  * [`src/gallium/drivers/panfrost`](docs/drivers/panfrost.rst)
  * [`src/imagination`](src/imagination/README.md#contribution-policy)
  * [`src/intel/compiler/jay`](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/intel/compiler/jay/README.md)
  * [`src/nouveau`](https://nouveau.freedesktop.org/Humanity.html)
  * [`src/panfrost`](docs/drivers/panfrost.rst)
  * [`src/poly`](docs/drivers/panfrost.rst)
