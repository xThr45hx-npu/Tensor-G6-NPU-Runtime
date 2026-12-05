# agentc — a native C agent harness for the G6 phone (design, 2026-11-01)

> **Status 2026-11-02: M1 built** (README.md): http_openai backend, agent loop, run_shell/read/write/edit/remember/recall,
> readline REPL, sessions, compaction (untested), on-demand local NPU model with a root watchdog. Owner: the GGUF NPU path is the
> main one; gemma4 litertlm (kodiak-cli --agent) is for testing.

Working name; rename freely. Goal: an always-on personal agent that is native C, has a small prompt, uses
almost no idle RAM, and can run the model **inside its own process on the G6 NPU** (no server) or talk to any
OpenAI-compatible endpoint (PC model manager, llama-server, the C litertlm server). Design reference:
[HKUDS/OpenHarness](https://github.com/HKUDS/OpenHarness) (MIT). We keep its architecture and rewrite the
essential part in C; we do not port it line by line.

## 1. What OpenHarness is (measured on a shallow clone, 2026-11-01)

Python, MIT, ★16k, last push 2026-06-04. **42,129 non-blank, non-comment Python lines** (src + ohmo, tests
excluded). 19 runtime deps: anthropic, openai, rich, prompt-toolkit, textual, typer, pydantic, httpx,
websockets, mcp, pyperclip, pyyaml, questionary, watchfiles, croniter, slack-sdk, python-telegram-bot,
discord.py, lark-oapi. It is a Python re-implementation of the Claude Code design (same tool names:
TaskCreate, EnterPlanMode, ToolSearch, …) plus a personal-agent layer ("ohmo") with a chat gateway.

System prompt: base prompt 3,977 chars (≈1.0k tokens) + 41 tool schemas (≈3.2k tokens, estimated from
description and field strings) + environment, CLAUDE.md-style files and memory.

| module | Py lines | verdict | C lines (estimate) |
|---|---:|---|---:|
| `engine/` (query loop, messages, stream events) | 1,514 | **rewrite** — the agent loop | 600 |
| `api/` (provider clients) | 1,783 | **rewrite, OpenAI-compatible only** + in-process backends (§3) | 800 + 900 |
| `tools/` (41 tools) | 3,012 | **keep 9**: bash, read, write, edit, grep, glob, web_fetch, cron (create/list/delete), send_message | 1,200 |
| `services/cron.py` + `cron_scheduler.py` | 491+ | **rewrite** (5-field cron parser, JSON job store) + heartbeat file | 400 |
| `channels/impl/telegram.py` + `bus/` | 402+ | **rewrite Telegram only** (long-poll via libcurl) | 400 |
| `ohmo/gateway` (runtime 1,155, service 407, bridge 377) | 3,892 (all ohmo) | **rewrite small**: event queue, one model worker, session routing | 600 |
| `services/compact` | 1,504 | **rewrite simple**: summarize oldest turns with the model when over budget | 300 |
| `services/session_storage` | 191 | **rewrite**: JSONL per session | 200 |
| `prompts/` | 405 | **rewrite** with a hard token budget (§4) | 150 |
| `memory/` (memdir, relevance) | 1,266 | **replace**: markdown files + search through the :8101 knowledge-base service | 300 |
| `config/` | 1,152 | **replace** with one JSON file (cJSON) | 150 |
| `mcp/` | 405 | **keep, optional**: stdio JSON-RPC client (android + g6rag MCP servers) | 500 |
| `ui/` (TUI) + `cli.py` (2,223) + `commands/` (2,602) | 7,924 | **keep the terminal interface, rewritten** (§5) | 700 |
| `skills/` | 417 | later: SKILL.md files appended on demand | — |
| swarm 3,600, autopilot 2,181 (+ dashboard, frontend), auth/OAuth 1,293, coordinator 1,100, plugins 790, sandbox 491, tasks 489, hooks 427, personalization 213, bridge 198, themes 183, permissions 173, keybindings 58, state 56, voice 49, output_styles 35, vim 8 | ≈12,900 | **cut** | 0 |
| other 10 chat adapters (feishu, matrix, mochat, dingtalk, email, discord, slack, whatsapp, qq, …) | ≈4,000 | **cut** (add later one at a time if wanted) | 0 |
| tools: plan mode, worktree, team, notebook, LSP, image gen/to-text, task_*, todo, tool_search, sleep, … | — | **cut** | 0 |

**Total C ≈ 7–8k lines** (core ≈ 5k + terminal interface ≈ 0.7k + in-process backends ≈ 0.9k + MCP ≈ 0.5k).
All C line counts are estimates.

## 2. Architecture

```
 front-ends:  terminal (readline)   Telegram    OpenAI server (optional)   Android app (later)
                     \                 |               |                     /
                      +------------ event queue (one model worker) ---------+
                                           |
                          agent loop: prompt -> model -> tool calls -> results -> repeat
                           |            |             |                |
                        prompt       sessions      tools (9)        scheduler
                        builder      (JSONL)       + MCP client     (cron + heartbeat)
                                           |
                                 lm_backend interface (§3)
            http_openai (libcurl)   llama_inproc (libllama + g6npu)   litertlm_inproc   dgc0 (later)
```

One process. Requests (terminal input, Telegram message, cron job, heartbeat) go into one queue and are served
in order by one model worker. Tools run in-process (bash via fork/exec with a timeout).

## 3. Model backends — run the model directly, or over HTTP

```c
typedef struct lm_backend {
  const char *name;
  int  (*load)(struct lm_backend *, const cJSON *cfg);   /* no-op for http */
  int  (*chat)(struct lm_backend *, const lm_request *req,
               void (*on_token)(void *ud, const char *piece), void *ud,
               lm_reply *out);                        /* out: text + parsed tool calls */
  int  (*save_prefix)(struct lm_backend *, const char *path);   /* system-prompt state cache */
  int  (*load_prefix)(struct lm_backend *, const char *path);
  void (*unload)(struct lm_backend *);
  void *impl;
} lm_backend;
```

| backend | links / talks to | use |
|---|---|---|
| `http_openai` | libcurl; optional `CURLOPT_PROXY` per model | remote OpenAI-compatible servers, llama-server, C litertlm server :9379, any cloud endpoint |
| `llama_inproc` | `llama-turbo/build-g6npu/src/libllama.a` + `ggml/src/ggml-g6npu/libggml-g6npu.a` (same NPU path as `llama-server-g6npu`, i.e. libnpu_g6) | LFM2.5-8B-A1B and other GGUFs on the G6 NPU, no server |
| `litertlm_inproc` | `liblitert-lm.so` C functions (share `litertlm_c/engine.c` / `lm_api.h`) | `.litertlm` models: gemma4-e2b NPU, later LFM3-Omni |
| `dgc0` (later) | libnpu_g6 directly | a pure-C LLM runner on DGC0 programs once Tensor_G6_runtime has one |

Config picks a backend per model name, e.g. `"local": llama_inproc`, `"pc": http_openai`. Switching is a
slash command or a config edit.

**Why in-process helps:**
- **Load on demand, unload when idle.** The model loads when a message or cron job arrives and unloads after
  an idle timeout, so the ~4.9 GB of NPU memory is held only while the agent is working.
- **System-prompt state cache.** After the fixed system prompt has been processed once, save the model state
  (`llama_state_seq_save_file`, which includes LFM's conv/recurrent state) and restore it on every load. The
  system prompt is then never re-read, even after an unload.
- No ports, no second process, no HTTP overhead.

**Costs:**
- Chat templating and tool-call parsing move into the harness. `libllama`'s C API only covers simple
  templates; jinja templates and tool-call parsing live in llama.cpp's C++ `common`. Either write the LFM2.5
  format in C (tool calls arrive as a `<|tool_call_start|>[…]<|tool_call_end|>` block) or add a thin C++ shim
  over `libllama-common.a` (allowed by the house rule: the host framework is C++).
- NPU access may need root: `openclaw-llm` ran `llama-server-g6npu` as root. `edgetpu_perms.sh` makes
  `/dev/edgetpu-soc` mode 0666 at boot, so the Termux uid may be enough. **Unverified.**
- The first reply after an unload pays the cold load. **NPU LFM2.5 cold-load time not yet measured.**
- One request at a time (queue).

**Optional server mode:** while a model is loaded, expose it as an OpenAI endpoint by reusing the HTTP/1.1
server in `litertlm_c/serve.c`, so other agents share the one loaded model instead of loading another copy.

## 4. Prompt budget (the deciding number)

Local LFM2.5 on the NPU reads prompts at about 100 tok/s (≈104 tok/s measured on :8100 at ~1k context), so
every 1k tokens of fixed prompt costs about 10 s per turn without the state cache. Targets:
- base instructions ≤ 500 tokens
- tool schemas for the 9 tools ≤ 900 tokens (short descriptions, minimal JSON schema)
- persona/user file ≤ 200 tokens; memory hits injected per turn, top-k from :8101, ≤ 300 tokens
- **fixed prefix ≤ 1.5k tokens**, cached via §3 for the in-process backends

Verify by sending the assembled prompt to llama-server `/tokenize` (or `llama_tokenize` in-process) in a test.

## 5. Terminal interface (kept)

The interactive CLI stays. It's rewritten in C, not cloned from OpenHarness's Textual full-screen UI:
- readline line editing + history (`libreadline.so` present), streamed tokens, a status line (model,
  context used, tok/s), Ctrl-C cancels the current generation.
- slash commands: `/help /model /backend /clear /compact /think on|off /tools /cron /sessions /memory /exit`.
- one-shot mode `agentc -p "prompt"` for scripts; `--json` event output for other front-ends.
- later, if wanted: an ncurses full-screen layout (`libncursesw.so` present) with transcript, input and a
  side panel. Same core, different front-end.

## 6. Dependencies (all already on the phone)

cJSON (vendored in `litertlm_c`), libcurl, libreadline, libncursesw (optional), `libllama.a` + `libggml-*.a`
from `llama-turbo/build-g6npu`, `liblitert-lm.so` from the pip litert_lm package. No Python, Node, proot or
TLS library of our own (libcurl does HTTPS). Build: one Makefile, clang -O2.

## 7. Milestones

1. **M1 — core loop:** `http_openai` backend + agent loop + bash/read/write/edit + terminal REPL, against
   llama-server or the PC manager. Measure prompt tokens.
2. **M2 — in-process NPU:** `llama_inproc` with LFM2.5 on g6npu, LFM2.5 tool-call parser, prefix state cache,
   idle unload. Measure cold load, first-token time and RSS.
3. **M3 — always-on:** scheduler (cron + heartbeat), Telegram channel, sessions + compaction, runit service.
4. **M4 — memory + MCP:** :8101 memory search, MCP client (android, g6rag), skills on demand.
5. **M5 — litertlm backend** (gemma4-e2b NPU, LFM3-Omni) and optional OpenAI server mode.

## 8. Polishing it into an app

Yes. The plan above already separates the core from its front-ends, which is what an app needs:
- Build the core as a library (`libagentc`) with a small JSON-lines event protocol (user message in; token,
  tool-call, tool-result and done events out). The terminal, Telegram and the OpenAI server are all clients of it.
- **Android app = Kotlin UI + the C daemon over a Unix socket.** The daemon keeps running as root (or as the
  Termux uid, if NPU permissions allow) and owns the model and NPU. The app is a chat screen, a model picker, a
  cron/heartbeat panel and notifications. This matches the planned phone-agent app (root C daemon + Kotlin app).
- Why not load the model inside the app process: earlier NPU work hit app-context gates (Tachyon
  `waitForService` and foreground rules). A root daemon avoids all of that and keeps the app small.
- Until the app exists, a home-screen icon can launch the terminal interface through a Termux:Widget shortcut
  (`~/.shortcuts/agentc`). Whether Termux:Widget is installed was not checked.

## 9. Versus adopting an existing native harness

| option | for | against |
|---|---|---|
| **agentc (this)** | C rule; prompt ≤ 1.5k tokens with a state cache; in-process NPU; exactly the tools we need | ≈7–8k lines to write and maintain |
| NullClaw (Zig, official Android aarch64 build, 4.5 MB, ~1 MB RAM self-reported) | ready today: heartbeat, cron, 19 channels, MCP, OpenAI-compatible | default workspace files ≈4.2k tokens + 35+ tool schemas (not measured); pre-1.0 churn; server-only |
| ZeroClaw (Rust, Android build 22 MB) | very active; sandboxing | bigger; prompt size not measured |
| PicoClaw (Go, ~20 MB) | most channels | Go static binary needs the `/etc/resolv.conf` → `/sdcard/res.conf` patch (no proot) |
| Pi (TypeScript binary, glibc) | smallest prompt (< 1k tokens, 4 tools) | no gateway/cron; Node-class runtime |

Recommendation: build agentc. If something is needed before M3, run NullClaw's Android binary with its
workspace files trimmed as a stopgap.

## 10. Open items (not solved yet)

- NPU access as the Termux uid vs root for `llama_inproc` — test with `/dev/edgetpu-soc` 0666.
- NPU LFM2.5 cold-load time and whether the prefix state cache restores correctly with the g6npu backend.
- LFM2.5 tool-call reliability with a ≤ 1.5k-token prompt and 9 tools.
- Actual prompt sizes of NullClaw/ZeroClaw/PicoClaw, for the comparison (`/tokenize`).
