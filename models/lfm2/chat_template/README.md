# LFM2.5-8B-A1B chat template + thinking control

`LFM2.5-8B-A1B.chat_template.jinja` = LiquidAI's official HF template plus a no-think mode. LFM2.5 has **no trained off
switch** (LiquidAI docs: LFM2/LFM2.5 use the template "without the `<think>` prefill"; `enable_thinking` is documented for
LFM3 only). Measured on the G6 build: soft switches do nothing (`/no_think`, `/nothink`, `<no_think>`, system `/no_think`,
"detailed thinking off", "Reasoning: off/low", plain "don't think" instructions: 0 of 12+ skipped `<think>`).

## Off (`enable_thinking=false`)
Scheme from tuandunghcmut/LFM2.5-8B-A1B (same weights, template-only):
- every assistant turn (generation prompt AND history) opens with
  `<think>\nNo unnecessary reasoning. Close thinking and answer immediately.\n</think>\n`
- a `NO-THINK MODE IS ACTIVE ...` rule is appended to the system prompt (tool-call wording only when tools are given)
- earlier `<think>` text in history is stripped

| no-think variant (measured) | multi-turn re-greet ("Hi" -> "Hello! How can I help?" -> "Name three prime numbers.") |
|---|---|
| empty `<think>\n</think>\n` prefill (previous version) | 6/6 |
| this scheme | 0/6 ("2, 3, 5.") |
| `<think></think>` (LFM3 style) | re-opens thinking 5/5 |

Backstops in the server patch (`llama/patches/server-reasoning-levels.patch`): with thinking off the `<think>` token
(id 124901) is banned, so the model cannot re-open reasoning (it did once on a policy-sensitive web-search prompt with the
template alone); `common/chat` (`chat-lfm2-nothink-parser.patch`) matches the prefilled block as a fixed prefix so the
filler is neither reasoning nor content.

## Levels
`reasoning_effort` (OpenAI field): `none` = off; `minimal` / `low` / `medium` = thinking on with a reasoning budget of
64 / 256 / 1024 tokens (llama.cpp's budget sampler forces `</think>` when it runs out); `high` = unlimited.
Bat-and-ball test: minimal 227 chars of thinking, low 786, medium 1249, high 1405 (finished on its own).
`chat_template_kwargs: {"enable_thinking": true}` = unlimited thinking. Server default: off (`-rea off`).
llama-cli: `/think off|minimal|low|medium|high|on`.

## On = forced open (2026-11-06)
With `enable_thinking=true` (any `reasoning_effort` level, or llama-cli `/think on|minimal..high`) the generation prompt now ends
with `<think>\n`, so the model always reasons; the level's budget still caps it. Before, "on" only allowed thinking and the model
skipped it on prompts like "output only the requested JSON" after a no-think turn (agentc `/think high`: no reasoning, wrong
average 15.0; forced open: 1133 chars of reasoning, 10018.3, clean JSON content). Off and undefined render byte-identical to v2.
This copy = the deployed template (`~/agents/llama_turbo/models/`, backups `*.v1.jinja`, `*.v2.jinja`).
