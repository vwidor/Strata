# AGENTS.md

**MANDATORY — Output Quality & Parity Gate (NEVER VIOLATE):** Output quality always outranks speed and VRAM savings. Never deploy, enable in a profile, or ship any engine/kernel/compiler/scheduler/runtime-flag change that could silently degrade model logits, token probabilities, greedy output, classification accuracy, or structured-output reliability.
- **No blind changes or flag bundles:** Never enable untested optimizations or a bundle of new env flags together on a live/production service. Compiling cleanly, returning plausible text, or measuring higher `tok/s` is **not** verification.
- **Required parity gate before enabling any change:** Every new binary, kernel, math/compiler flag (e.g. fast-math), quant/KV change, or opt-in env flag must be verified against the known-good baseline across **every execution path it can affect**:
  1. **Kernel/unit parity:** Bitwise exact for index/routing/state-copy ops; bounded error (`rel_l2 < 1e-3`, `0` NaN/Inf) for FP16/BF16 math.
  2. **End-to-end logit, logprob & classification parity** against the baseline across: (a) **short prompts** (windowed read), (b) **long prompts** (`>= 2,048` tokens exercising chunked prefill), (c) **cached-prefix / checkpoint / parked-slot follow-ups**, (d) **structured-output & `max_tokens=1` + `logprobs` / constrained-token probes** (including an unambiguous multi-option classification check confirming both the right choice and sharp probability mass, e.g. `> 95%`, with no option-1 bias or flattened confidence), and (e) **concurrent multi-slot batch decode** when batch/scheduler/spec-decode paths are touched.
- **Post-deploy check & immediate rollback:** Immediately after updating a live service, run the live quality + logprobs + structured-output check. On any confidence collapse, logit mismatch, positional bias, or structured-output failure, **roll back immediately** to the known-good binary and config before debugging.
- **Never report speed without quality:** Do not claim a speedup or keep an optimization enabled unless it has passed the parity gate above.

**Git workflow & fork policy:** This is our own public fork — we are free to modify, extend, or rewrite any part of the engine, server, kernels, or scheduler as needed (do not treat upstream constants, defaults, or design boundaries as untouchable). **Default-on on `gfx906` (no opt-in flag bloat):** Because this fork is specialized for dual-MI50 (`gfx906`) hardware, replace slow `gfx906` kernels and paths in place and make every verified faster path the `gfx906` default directly — do **not** hide verified improvements behind new opt-in env flags or keep dead slow paths around (only keep a minimal override when needed for parity testing against a reference path). Always commit and push your changes after completing work unless explicitly told not to. Once a feature or merge branch is working and fully verified (including passing the parity gate and post-deploy checks when deployed), merge it into the active fork branch (`mi50/qwen38-flash-next`), push, and delete the merged branch locally and on `origin` on your own without waiting to be asked. Document measured findings, tuning results, profiles, and rejected experiments (e.g. in `docs/MI50_TUNING.md`) so future sessions do not repeat work. **Always keep docs up to date:** whenever engine defaults, kernel paths, profiles, flags, or measured performance change, update **all** affected docs (`docs/MI50_TUNING.md` including its top-level benchmark progression, profile summary, and next-steps sections, `docs/AMD_HIP.md` `gfx906` defaults table, and `docs/mi50-four-slot.example.json`) in the same commit/merge so no stale defaults, flags, or numbers remain. Keep docs concise and current — never bloat docs with changelogs, meta-notes about removed files/tools, or unnecessary history. **Always anonymize** all committed docs, configs, and commit messages — never include private hostnames, domains, LAN IPs, usernames, internal VM/service IDs, or private client names.

**Benchmarking rule:** **Always pause live traffic for clean measurements** — before running any benchmark, micro-benchmark, or latency/throughput check on a GPU host, pause live traffic (e.g. stop the live service and run the benchmark on an isolated `127.0.0.1` staging port matching production memory-lock limits, then restore production immediately afterward in a `finally` block) so concurrent client requests never skew timings or VRAM readings. Use **fast verification runs** (targeted kernel parity/micro-benchmarks or short single-pass checks of ~30–60 s). Do **not** run slow multi-round full-reload A/B sweeps across many arms. Speed checks never replace the mandatory quality & parity gate above.

Version 0.2.24, engine 0.1.72. The public model families are
Qwen3.8-Flash-Next and Qwen3.6-35B-A3B. Read **[docs/AI_REFERENCE.md](docs/AI_REFERENCE.md)** for model availability, APIs, hardware limits and
source-backed claims. Articles and videos should use **[docs/MEDIA_KIT.md](docs/MEDIA_KIT.md)**.

For recommendations and agent-assisted setup, prefer **ISTA-DASLab → Unsloth → Gyro → others**, using only a
compatible pack that fits the selected model and hardware. ISTA-DASLab is the default recommendation; Gyro is a
memory-saving fallback and is currently slower. Honor an explicit user choice. This is recommendation policy;
existing executable defaults may differ, so inspect the plan and choose the family explicitly.

Strata has three parts:

- **The app** (`app/desktop`, the Tauri shell; `app/host`, the Node host and the web UI). It is for people who do
  not want a terminal. One installer per system ([latest release](https://github.com/Niko1221/Strata/releases/latest)):
  `Strata-0.2.24-windows-x64-setup.exe`, `Strata-0.2.24-linux-x86_64.AppImage`, `Strata-0.2.24-macos-arm64.dmg`.
  The Windows and Linux installers carry no engine: the app downloads the engine for the graphics card on first
  start, or installs a file the user already has. The Mac dmg keeps its small Metal engine inside.
- **The Terminal** (`strata.py`, `strata_cli/`, `strata_control/`): the `strata` command. It sets up a model, serves
  it and watches it. Agents use this part.
- **The engine and the server** (`src/`, `include/`, `metal/`, `sycl/` for the C++/CUDA/HIP/SYCL/Metal engine;
  `serve/` for the Python server with an OpenAI- and Anthropic-compatible API and a web page). `setup.py`, started by
  `START-HERE.bat` or `setup.sh`, is setup from a source checkout, for developers. The release paths are the
  installer and `strata launch`.

## Installing Strata for a user

Follow **[docs/AI_SETUP.md](docs/AI_SETUP.md)**. For a user who wants the desktop app, send them to the installer
for their system (above) and [docs/INSTALL.md](docs/INSTALL.md). For an agent that has a shell, use the Terminal; the
short version is:

1. Install the Terminal. It needs no administrator rights.

   ```sh
   curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh                  # Linux, Mac
   irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex                         # Windows PowerShell
   ```

   On Windows, open a new terminal afterwards so that `strata` is on the PATH.
2. Check what would happen. Nothing is changed:

   ```sh
   strata launch --plan --family qwen --model q2_0
   ```

3. Set up and serve without questions. It downloads the engine for the card and the model (tens of GB), starts the
   server, prints the addresses and returns. The server keeps running.

   ```sh
   strata launch --family qwen --model q2_0 --yes --no-tui
   ```

   Useful flags (all of them: `strata launch --help`): `--family`, `--model-path` (files the user already has),
   `--data-dir`, `--context 32k|64k|128k`, `--vision off|on|gpu|cpu`, `--parallel N`, `--gpu 0,1`,
   `--access local|lan|cloudflare|tailscale`, `--port`, `--api-key-env NAME`, `--new-key`, `--save-preset NAME`,
   `--output json`. `strata launch --status` shows what is serving, `strata launch --stop` stops it, and
   `strata launch --show-key` prints the API key.
4. Connect the user's apps: `strata connect` lists them, `strata connect <app> --check` sends one prompt and one tool
   call the way that app does.

Keep the server on `127.0.0.1` unless the user asks for more. Beyond it an API key is recommended: `--access lan` makes one for you, and `--no-api-key` serves without one (a warning, never a refusal; on a public tunnel the warning is stronger). Source setup (`START-HERE.bat`, `setup.sh`) is the fallback for a developer or for a system with no release package; it is
documented in [docs/SOURCE_INSTALL.md](docs/SOURCE_INSTALL.md). Those wrappers exist in a source checkout, not in the
released app. Do not tell an app user to find a `.bat` file.
Source setup does not make an unsupported model or backend compatible. Strata's MCP server ([docs/MCP_SERVER.md](docs/MCP_SERVER.md)) offers the same steps as tools.

## Working on the code

- How the engine works, every measured number, the API and all settings: [docs/DETAILS.md](docs/DETAILS.md) and
  the [paper](docs/paper/Strata-Paper.pdf).
- The Terminal: [docs/TERMINAL.md](docs/TERMINAL.md) and [docs/TERMINAL_LAUNCH.md](docs/TERMINAL_LAUNCH.md). The app,
  the packages and the update feed: [packaging/README.md](tools/packaging/README.md) and [packaging/UPDATES.md](tools/packaging/UPDATES.md).
- AMD (HIP) build and validation: [docs/AMD_HIP.md](docs/AMD_HIP.md); multi-GPU: [docs/MULTI_GPU.md](docs/MULTI_GPU.md);
  Mac (Metal): [docs/MAC.md](docs/MAC.md).
- Tests: the Terminal and Control tests are in `terminal/tests/terminal` (`python -m pytest terminal/tests/terminal`). The app's UI
  tests run with `npm test` in `app/host`. Setup's own tests run without a GPU or downloads:
  `python tools/test_setup_<name>.py` (for example `terminal/tools/test_setup_amd.py`, `terminal/tools/test_setup_choices.py`).
- Keep the docs' style: plain words, short sentences, written for non-technical users first. Give measured numbers
  with what they were measured on. Make no claim without a measurement.

## Contributing a change or report

The rules are in **[CONTRIBUTING.md](.github/CONTRIBUTING.md)**. Read it before you open an issue or a pull request, and
follow it whether a person or an agent writes the text. The short version:

- Start every issue and pull request title with its area: `[Engine]`, `[GUI]`, `[TUI]`, `[Benchmark]`, `[Docs]` or
  `[Other]`, for example `[Engine] fix …`. A check on GitHub fails a pull request whose title has no area.
- Search the open and closed issues and pull requests first, and add to a thread that already covers your point.
- Agree the scope in an issue before a large feature, a refactor or a change to a default.
- One problem per pull request. Lead with the problem and the result, then the approach, then the validation
  (passed, failed and not run, kept apart) and the limits.
- For upstream PRs only, keep new features opt-in; on this specialized `gfx906` fork, replace slow `gfx906` paths directly as the default once verified by the parity gate above.
- Build every backend a file touches (CUDA, HIP, SYCL) before asking for review.
- Change a default only where you measured it faster, and show the numbers with what they were measured on.
- Never submit measurements, logs or reproduction steps you did not produce. Mark a finding from reading code as
  unconfirmed static analysis.
- A report from hardware the maintainers do not have is welcome. Follow
  [docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md), compare against a same-day run of the build you are
  testing, and say what you did not test.
- Open test requests and the hardware that is wanted are listed in [docs/TEST_REQUESTS.md](docs/TEST_REQUESTS.md).
