# AGENTS.md

This is tencentmalos/mesa-mirror, a private Turnip fork used by shadPS4 and
Azahar. Nothing here is submitted to Mesa directly.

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
