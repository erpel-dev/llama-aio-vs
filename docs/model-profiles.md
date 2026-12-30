# Model request profiles

Profiles select sampling parameters and chat-template controls in Copilot Chat
and Copilot CLI. They do not install a model runtime or change its served context
size. Your server must already support the model, its GGUF architecture, its
chat template, and its reasoning/tool-call format.

Recent llama.cpp servers advertise `chat_template_caps.reasoning_effort_levels`
through `/props`. Llama AIO uses these levels for unknown templates without
overriding the user's sampling settings. The highest advertised level is the
initial selection. Radiance reports its levels on the model card
(`capabilities.reasoning_efforts`) and Strata reports Hy4's as
`reasoning_efforts` in `/props` or `/api/native`; both are read the same way, so
a renamed or fine-tuned model without a profile still gets its effort picker.
Radiance also lists `none` and `minimal` for every model, so those two add no
level. For curated effort profiles it keeps the sampling recipe,
filters out unsupported levels, and adds newly advertised ones. A curated
default that the server probe omits as a fallback alias (such as GLM Max) keeps
its verified recipe. A binary profile can gain
the template's reported effort ladder using its default sampling recipe;
numeric reasoning budgets and `reasoning_strength` profiles retain their own
controls. Servers without this metadata continue to use curated name matching.

The picker exposes only the controls supported by each verified model version.
CLI effort values select the same presets as VS Code labels; saved labels from
older extension versions remain accepted where that mode is still supported. A missing or unsupported selection
uses that profile's default. General/Coding are sampling recipes, not claims
that the model has different reasoning effort levels. Nanbeige's Agent/Chat
presets are likewise scenario recipes, not an effort ladder.

| Checkpoint family | Available modes (default in bold) | Sampling / distinctions |
| --- | --- | --- |
| Spark X2.5 | **Think**, No Think | Temperature 1, top-p .95, no top-k filtering |
| Spark X2.6 1.7B / 4B | **High**, Low, No Think | Same sampler; only high/low reasoning efforts are valid |
| GPT-OSS 20B / 120B | High, **Medium**, Low | Temperature 1, unfiltered top-p/k; requires Harmony support |
| Inkling 2 Mini | Max, **High**, Medium, Low, Minimal | Temperature 1, top-p 1, no top-k or min-p filtering; preserve reasoning across tool turns |
| GLM-5.3-Flash | **Max**, High, Low | Temperature 1, top-p .95; clear old thinking on each turn |
| GLM-5.3 full | **Max**, High, Low | Same controls and sampler as Flash; requires a compatible large-model server |
| DeepSeek V4.1 Flash / 1017 | Max, **High**, Low, No Think | Temperature 1, top-p 1; numeric budgets 100/75/50 |
| Groot 19B-A3B 261023 | **General**, Coding, No Think | General 1/.95/20, presence 1.5; Coding .6/.95/20, presence 0; off .7/.8/20, presence 1.5 |
| Groot 65B-A6B 261023 | **XHigh**, Medium, Low, No Think | Think 1/.95/20, presence 0; off .7/.8/20, presence 1.5 |
| Groot 238B-A18B 261023 | **Max**, High, Low | 1/.95; clear earlier thinking |
| Groot 280B-A16B 261023 | Max, **High**, Low, No Think | 1/1, numeric budgets 100/75/50 |
| Tiel-Coder 35B-A3B | **Think**, No Think | Coding recipe .6/.95/20; off follows the Qwen base's .7/.8/20, presence 1.5 |
| MiniCPM5 2B | **Think**, No Think | 1/.95, min-p 0; no top-k filtering |
| FrogNano 4B 2609 | **Think**, No Think | Author temperature .6, repeat penalty 1; other sampler filters neutralized |
| Nanbeige4.3 33B | **Agent**, Chat, No Think | Agent: 1/.95, preserve thinking. Chat/off: .6/.95, clear earlier thinking. XML tools; no top-k filtering |
| Nanbeige4.3 3B | **Agent**, Chat, No Think | Same recipes as 33B with the 3B card's top-k 20: Agent 1/.95/20, Chat/off .6/.95/20. XML tools |
| Mellum2.1 12B-A2.5B Thinking | **Think** only | Author's quickstart recipe .6/.95/20 |
| MiMo V2.6 Distill Qwen 9B | **Think** only | .6/.95/20; no invented effort ladder |
| Underdog Saluki 27B 1.0 | **Think**, No Think | Think .6/.95/20; direct tool calls use temperature 0 |
| Flint | **Think** only | 1/.95/20; preserve returned reasoning across tool turns |
| Sage A1.5 | **Think** only | 1/.95/20, presence 1.5, min-p 0; standard agent recipe |
| Ornith 1.5 9B / 35B-A3B / 122B | General, **Coding**, No Think | Verified Qwen-based variants; same recipes as Qwen3.5/3.6 |
| Nemotron 3 Nano 4B / 30B-A3B | General, **Coding**, No Think | General: temperature 1, top-p .95 (4B) or 1 (30B). Coding/off: .6/.95 |
| Nemotron 3.5 Bolt E4B | **Think**, No Think | Gemma-based, temperature 1, top-p .95, top-k 64 |
| LFM2 350M / 700M / 1.2B / 2.6B | **No Think** only | Temperature .3, min-p .15, repeat penalty 1.05 |
| SmolLM3 3B | **Think**, No Think | Temperature .6, top-p .95; separate reasoning when thinking. Tool support depends on the GGUF's embedded template; the tested Unsloth and ggml-org GGUFs do not expose tools to llama.cpp. |
| LFM2.5 230M / 1.2B Instruct | **No Think** only | Temperature .1, top-k 50, repeat penalty 1.05 |
| LFM2.5 2.6B | **Think** only | Temperature .1, top-k 50, repeat penalty 1.1 |
| LFM2.5 24B-A2B | **Think** only | Temperature .1, top-k 50, repeat penalty 1.05 |
| LFM3 1.7B | **General**, Math / STEM, No Think | General/off: .1/1/50; STEM: 1/.95/20. Repeat penalty 1.1; clear reasoning from earlier turns |
| LFM3 VL 2B | **Think**, No Think | Temperature .1, top-k 50, repeat penalty 1.1; separate reasoning |
| LFM3 Audio 2B | **Default** only | Greedy text sampling; the template does not expose a thinking toggle |
| LFM3 Omni 2B | **No Think** only | Greedy text sampling; the author does not support thinking mode |
| Ternary Bonsai 2 27B | **XHigh**, Medium, No Think | Thinking min-p .05; no Low mode; requires Prism's llama.cpp fork |
| Qwen3 original | **Think**, No Think | Think: .6/.95/20; off: .7/.8/20; presence penalty 0 |
| Qwen2.5 0.5B Instruct (legacy Strata starter) | **No Think** only | .7/.8/20, repeat penalty 1.1 |
| Qwen2.5 3B Instruct | **No Think** only | .7/.8/20, repeat penalty 1.05 |
| Qwen2.5 Coder 0.5B / 1.5B Instruct | **No Think** only | .7/.8/20; repeat penalty 1.05 / 1.1 respectively |
| Qwen3 Instruct 2507 | **No Think** only | .7/.8/20 |
| Qwen3 Thinking 2507 | **Think** only | .6/.95/20 |
| Empero Qwen3.8 35B-A3B Distill | **Think** only | .6/.95/20; Qwen3.6-based template, no effort ladder |
| Qwen3-Coder 30B-A3B / 480B-A35B Instruct | **No Think** only | .7/.8/20, repeat penalty 1.05 |
| Qwen3-Coder-Next | **No Think** only | 1/.95/40 |
| Qwen3.5 / 3.6 | General, **Coding**, No Think | General 1/.95/20, presence 1.5; Coding .6/.95/20, presence 0; off .7/.8/20, presence 1.5 |
| Qwen3.8 / Flash-Next / Swift 1.5 | **XHigh**, Medium, Low, No Think | Think 1/.95/20, presence 0; off .7/.8/20, presence 1.5 |
| Qwen4 35B-A3B | XHigh, **High**, Low, No Think | Think 1/.95/20, presence 0; off .7/.8/20, presence 1.5; preserves earlier thinking. Same `qwen4exp` GGUF architecture as Flash-Next, but the template rejects Medium |
| Amazon Ergo | **Think** only | 1/.99; the card states a fixed reasoning effort ("always reasons"), so the template's default is kept |
| MiniCPM5 15B-A2.5B | **Think**, No Think | Think 1/.95, min-p 0; off .7/.8/20, presence 1.5 (the card's general-task set) |
| Raon-1 mini | **Think**, No Think | 1/.95/20, presence 1.5 in both modes. The card's effort levels are steering vectors only Raon's forks apply |
| Hy4-flash / Hy4.1-flash | **Think (High)**, No Think | .9/1; `reasoning_effort` `high` or `no_think`, the only values the template accepts. AngelSlim's Hy4.1 IQ2_CH / IQ2_AH also take Max and Low |
| Gemma 4 | **Think**, No Think | 1/.95/64 |
| Muse Glimmer | XHigh, **High**, Medium, Low | 1/.95/64; uses reasoning_strength; always thinks |
| Muse Glimmer 1.5 | **XHigh**, High, Medium, Low | 1/.95/64; uses reasoning_effort (ignores reasoning_strength); always thinks |
| Llama 3.1 8B / 3.2 1B, 3B / 3.3 70B Instruct | **No Think** only | .6/.9 from Meta's generation config (3.1 70B's copy was not readable, so it stays generic) |
| Llama 4 Scout / Maverick Instruct | **No Think** only | .6/.9 |
| Gemma 3 1B / 4B / 12B / 27B IT (incl. QAT) | **No Think** only | 1/.95/64. The template has no tool role |
| Gemma 3n E2B / E4B IT | **No Think** only | 1/.95/64. The template has no tool role |
| Qwen3-VL Instruct (2B–235B) | **No Think** only | .7/.8/20, presence 1.5 (the card's VL set) |
| Qwen3-VL Thinking 2B / 4B / 8B | **Think** only | 1/.95/20 |
| Qwen3-VL Thinking 32B / 30B-A3B / 235B-A22B | **Think** only | .8/.95/20 |
| Qwen3-Next 80B-A3B Instruct / Thinking | **No Think** / **Think** only | Instruct .7/.8/20; Thinking .6/.95/20 |
| Phi-4 Reasoning / Reasoning Plus | **Think** only | .8/.95/50. No tool role in the template |
| Phi-4 Mini Reasoning | **Think** only | .8/.95. No tool role in the template |
| Nemotron Super 49B v1.5 / Nano 9B v2 | **Think** only | .6/.95. These templates switch reasoning off only for a `/no_think` system prompt, so there is no No Think preset |
| Nemotron 3 Super 120B / Labs 3 Puzzle 75B | **Think**, Low, No Think | 1/.95; Low sets `low_effort` |
| Nemotron 3 Ultra 550B / 3.5 Bolt 74B | **Think**, Medium, No Think | 1/.95; Medium sets `medium_effort` |
| Nemotron 3.5 Lightning 30B | **Think**, No Think | 1/.95 |
| Falcon-H1R 7B | **Think** only | .6/.95 |
| North Mini Code 1.0 | **Think**, No Think | 1/.95; Cohere's `reasoning` flag |
| Olmo 3 / 3.1 Instruct | **No Think** only | .6/.95 |
| Olmo 3 / 3.1 Think | **Think** only | .6/.95. No tool role in the 7B Think template |
| DeepSeek V3.1 | **Think**, No Think | .6/.95; the template's `thinking` flag |
| DeepSeek R1 0528 | **Think** only | .6/.95 |
| Kimi K2 Thinking / Instruct 0905 | **Think** / **No Think** only | Thinking temperature 1; Instruct .6 |
| GLM-4.7 / GLM-4.7-Flash / GLM-5.1 | **Think**, No Think | 1/.95 |
| GLM-4.6 | **Think**, No Think | 1/.95/40 |
| GLM-Z1 9B / 32B 0414 | **Think** only | .6/.95/40 |
| GLM-5.4 | **Max**, High, Low | 1/.95; no off setting. The template keeps earlier reasoning (`clear_thinking` false) |
| GLM-5.2 | **Max**, High, No Think | 1/.95; the template accepts only `high`, else Max |
| BitNet b1.58 2B4T | **No Think** only | .6/.9 |
| EXAONE 4.5 33B | **Think**, No Think | 1/.95, presence 1.5 |
| K-EXAONE 236B / 2.0 750B | **Think**, No Think | 1/.95 |
| Ling 3.0-flash / 3.1-flash | **Think**, No Think | 3.0: .6/.95/20; 3.1: 1/.95/20 |
| Ling 3.2-air / 3.0-flash-VL | **Think**, No Think | 1/.95/20 |
| Ling 3.0-tiny | **Think**, No Think | 1/.95/20 in both modes |
| dots.llm1.inst | **No Think** only | .7/.8 |
| AFM-4.5B | **No Think** only | .5/.95/50, repeat penalty 1.1 |
| Trinity Mini | **No Think** only | .15/.75/50, min-p .06 |
| Trinity Large Preview | **No Think** only | .8/.8 from the generation config |
| Trinity Large Thinking | **Think** only | .6/.95/50 (the card recommends .45–.6 and uses .6 in its example) |
| Laguna XS.2 / XS 2.1 / S 2.1 / M.1 | **Think**, No Think | 1/1; the 2.1 models add top-k 20. The template defaults thinking off, so Think sets it explicitly |
| ERNIE 4.5 21B-A3B Thinking | **Think** only | .6/.95 |
| ERNIE 4.5 PT (0.3B / 21B-A3B / 300B-A47B) | **No Think** only | .8/.8 |
| ERNIE-5.5-Flash-Preview | **High**, Medium, Low, No Think | 1/.95 from the generation config; `reasoning_effort` with `enable_thinking`, which turns thinking off when false |
| Hy3 | High, Low, **No Think** | .9/1; `reasoning_effort` (template default `no_think`) |
| Hy4 | **Think (High)**, No Think | .9/1; same controls as Hy4-flash |
| Hy-Memory 30B-A3B | High, Low, **No Think** | Switches `reasoning_effort` only (template default `no_think`) and keeps your Sampling settings: the card and repo publish no sampler |
| LFM2.5 8B-A1B | **Think** only | .2, top-k 80, repeat penalty 1.05 |
| ZAYA1 8B | **General**, Coding, No Think | General/off 1/.95; Coding .6/.95 |
| Seed-OSS 36B Instruct | **Think**, No Think | 1.1/.95; `thinking_budget` -1 (unlimited) or 0 |
| Apertus 8B 2509 / v1.1 4B Instruct | **No Think** only | .8/.9. The cards describe no reasoning mode, so the template's deliberation switch stays off |
| Apertus v1.5 8B / 70B | Think, **No Think** | Switches `enable_thinking` only and keeps your Sampling settings: the card publishes no sampler. No Think is the default because the card says tool calls are unsupported in thinking mode |
| MiniMax M2 / M2.1 / M2.5 / M2.7 | **Think** only | 1/.95/40 |
| MiniMax M3 | Think, **Adaptive**, No Think | 1/.95; `thinking_mode` enabled / adaptive / disabled |
| MiniMax M3.1 Flash | Max, XHigh, **High**, Medium, Low | 1/.95; `reasoning_effort`, no off setting. The author names no default level; High is this extension's choice |
| Mistral Small 3.2 / Devstral Small 2 | **No Think** only | Temperature .15 |
| Ministral 3 Reasoning 3B / 8B / 14B | **Think** only | 3B / 8B .7/.95; 14B 1/.95 |
| Leanstral 1.5 | **High**, No Think | Temperature 1; `reasoning_effort` high / none |
| Mistral Small 4 | High, **No Think** | Temperature .7 (the card allows 0–.7 without reasoning); the template defaults to none |
| Mistral Large 4 | **High**, Medium, Low | 1/.95; no off setting |
| Mistral 5 Nano / Flash Preview (NemoChonk) | Max, **High**, Low | 1/1, min-p .005; no off setting. Earlier reasoning stays in the history |
| MiMo V2.5 / V2.6 Flash / Pro (RL, MOPD) | **Think**, No Think | 1/.95 |
| Step-3.5-Flash | **Agent**, Chat | Agent 1/.95; Chat .6/.95; always reasons |
| Nanbeige4.2 3B | **Think**, No Think | .6/.95/20; preserves earlier thinking |
| K2-Horizon 7B / 32B / MoVA 36B-A4B | **High**, Medium, Low | 1/.95 |
| Beam 1.0 501B-A23B | **Max**, XHigh, High, Medium, Low, Minimal | .7/.99 |
| Kolibri-1 / Bienenelfe-1 | **High**, Medium, Low, No Think | 1/.97/128 |
| Bienenelfe 1.1 / Mini | **High**, Medium, Low, No Think | 1/.99/128; also matches the 1.1 GGUF's "Kolibri 1.1" name |
| Ripple 65B Preview | **Think** only | 1/.95 |
| Limite 1B Violetto | **No Think** only | .6/.95; text-only template without tools |
| Xing4.0 29B-A4B | **Think**, No Think | 1/.95, repeat penalty 1.05 |
| Metis-1.6 Logos | **Think**, No Think | Think .8/.95/20, repeat penalty 1.05; off .3/.95/20 |
| MiniCPM5 1B | **Think**, No Think | Think .9/.95; off .7/.95 |
| MiniCPM-o 5.5 | Think, **No Think** | .6/.95/20; the generation config turns thinking off |
| Nemotron Labs Cascade 3 30B-A3B | **Think**, No Think | 1/.95; earlier reasoning is kept |
| Swift Qwen4 35B-A3B (UkisAI) | **XHigh**, High, Low, No Think | Qwen4's template and sampler; its card recommends XHigh |
| Agent-Venus 35B-A3B | **XHigh**, High, Low, No Think | 1/.95/20 in every mode; Qwen4's template with XHigh as default |
| Agent-Venus 125B-A6B / Matilda Quokka 1 40B / Hemmingway 1.5 | **XHigh**, Medium, Low, No Think | 1/.95/20 in every mode; Qwen3.8's template |
| Terminus 1 | **High**, Low, No Think | Greedy (temperature 0) |
| Quark 150M 1M RL | Think, **No Think** | 1/1; the GGUF card runs it without thinking |
| Mage-VL Cowork | **Think**, No Think | .7/.8, the card's computer-use recipe |

Slash-separated numeric recipes above mean temperature / top-p / top-k.
Profiles reset frequency penalty to 0 and repeat penalty to 1 unless specified.
They disable min-p unless specified, and disable top-k when no cutoff is given.
Unspecified presence penalties are 0. This prevents unrelated request settings
or server sampler defaults from silently changing a selected recipe. A disabled
top-k is sent as -1, except to Radiance (model cards `owned_by: "radiance"`),
which refuses -1 and reads 0 as its full candidate width. GPT-OSS
has no numeric sampler prescribed in its generation config: its unfiltered
recipe is an extension choice. Nemotron's No Think preset uses the tool-calling
sampler; Ornith's No Think sampler follows its Qwen base recipe.

The [Inkling 2 Mini GGUF template](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)
defaults to High. Max and XHigh both map to 0.99, so the picker shows Max.
The [model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini) says
the model still reasons at its lowest setting, so the picker offers Minimal
as its lowest preset. Llama AIO applies the profile to named Inkling 2 Mini
checkpoints on local and remote connections. The root GGUFs require an
[Unsloth build](https://unsloth.ai/docs/models/inkling-2-mini#run-inkling-2-mini-in-llama-cpp).
For stock llama.cpp, use the [Mainline Support GGUFs](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main/Mainline_Support)
and a build containing [the looped-layer scale fix](https://github.com/ggml-org/llama.cpp/pull/32704).
The `UD-IQ1_S` GGUF was smoke-tested on CPU with Unsloth `b12588-mix-c0c3de8`.
The server rendered all five modes and a tool history, and streamed a text
completion in Minimal mode with reasoning in a separate field.

Groot profiles target the 261023 releases: [19B](https://huggingface.co/GrootTeam/Groot-19B-A3B-261023),
[65B](https://huggingface.co/GrootTeam/Groot-65B-A6B-261023),
[238B](https://huggingface.co/GrootTeam/Groot-238B-A18B-261023), and
[280B](https://huggingface.co/GrootTeam/Groot-280B-A16B-261023). The 19B
General and Coding modes are sampler recipes, not reasoning levels. The 65B
effort levels follow the released GGUF template. The 238B's template accepts
max/high/low, while the 280B's supports numeric budgets. Its publisher uses
100 for benchmarks; High (75) is the embedded template's default. Groot models
need a llama.cpp build that supports their respective GGUF architectures;
profile selection alone does not establish runtime, vision, or tool compatibility.
The 19B profile was smoke-tested with the bartowski IQ2_S GGUF and F16 projector
using llama.cpp b11938 on CPU: thinking, non-thinking, tool round trip, and an
image question worked. This does not validate Q4 quality, GPU performance, or
long-context behavior. The three larger profiles have not been run here.

Tiel uses the coding sampler without overriding its embedded template's default
reasoning effort. The MTP checkpoint contains a custom template; it is checked
directly from the GGUF header rather than assumed identical to the base.
Saluki likewise uses its own embedded template. Mellum's published quickstart
uses temperature .6 although its agent benchmark description uses 1; the
profile deliberately follows the quickstart. Sage's specialized verification
protocol is not enabled by a normal chat preset.

Nanbeige4.3 matches only the verified 33B and 3B chat checkpoints through the
strict checkpoint parser: the name may be followed only by publishing suffixes,
so `Nanbeige_Nanbeige4.3-33B-Q4_K_M.gguf`, the official
`Nanbeige4.3-3B-Q6_K.gguf` and Hugging Face's quant-tagged
`Nanbeige/Nanbeige4.3-3B-GGUF:Q4_K_M` match, while `Nanbeige4.3-3B-Q4_K_M-SFT`
does not. The official 3B GGUF reports `general.name = Nanbeige4.3 3B AA`,
which is accepted as an exact metadata alias. Base, 4.2, 4.4, and prediction
sidecars (such as `Nanbeige4.3-3B-Dflash2`) do not inherit these profiles. The 3B ships
the same chat template as the 33B, so both use identical presets and template
kwargs; only sampling differs: the 3B's `generation_config.json` and official
GGUF card set top-k 20 for both recipes, while the 33B publishes none. Agent is
the default recipe for coding/tool use and preserves prior reasoning. Chat
clears reasoning from earlier user turns while retaining the current tool
turn. No Think uses the chat sampler with `enable_thinking: false`; the author
does not prescribe a separate off-mode sampler. `tool_call_format: xml` follows
the publisher's recommendation. Undocumented top-k/min-p filters and penalties
are neutralized. The profile keeps the user's context and output-token limits.

Copilot SDK/CLI effort values `high`, `medium`, and `none` select Nanbeige Agent,
Chat, and No Think respectively; these values select presets rather than setting
an unsupported `reasoning_effort` template parameter.

LFM3's `high`, `medium`, and `none` likewise select General, Math / STEM, and
No Think recipes. They do not set a reasoning-depth parameter. General follows
the author's low-temperature chat/tool recipe; Math / STEM changes temperature,
top-p, and top-k while retaining the generation config's repeat penalty 1.1.
No Think uses General sampling with `enable_thinking: false`; the author warns
that thinking-off behavior can be inconsistent on reasoning-heavy tasks.
Earlier-turn reasoning is cleared while the current tool-turn reasoning is
kept. Only the verified text `LFM3-1.7B` checkpoint and its GGUF/QAD quants match;
Base, VL, Audio, Omni, and unknown sizes do not inherit the text profile. VL,
Audio, and Omni have their own narrowly matched profiles. VL has a binary
thinking toggle; Audio's Default keeps the template's native behavior and
separates reasoning when emitted, without promising a thinking switch. Omni is
non-thinking. Audio and Omni use their published greedy text sampler. The Audio
Default picker value maps to SDK effort `high` for compatibility; it does not
set a reasoning effort in the model template. Audio's template reads thinking
from assistant content rather than `reasoning_content`, so current-turn thinking
is sent inline in `<think>` tags when continuing a tool call.

LFM3 needs a llama.cpp build containing [the LFM3 support commit](https://github.com/ggml-org/llama.cpp/commit/19cce6919992fdffd92e0ac152caaf1e2b8f254e).
Official b11936 predates that commit and fails with `unknown model architecture:
lfm3`; official b11938 contains it and supports text and VL image inference.
Audio and Omni projector support requires [the later audio/omni commit](https://github.com/ggml-org/llama.cpp/commit/19ff817fb25e9a1b838b1d7f9f4325f7bf9779c4),
first included in official b11941. Installing a profile does not upgrade the
engine. The extension's Language Model provider forwards images, but does not
currently expose audio or video input or speech output. Native llama.cpp audio
and TTS are separate capabilities. Spark X2.6 1.7B uses the existing
Spark X2.6 recipe; its pinned template accepts High, Low, and No Think.
Its published Q4_K_M GGUF has the generic metadata name `Dense F32`, so keep a
versioned filename or configure a canonical served alias such as
`Spark-X2.6-1.7B`. The shared `spark2_5` architecture cannot distinguish X2.5
from X2.6 and no longer silently assigns the X2.5 profile to renamed files.

DeepSeek requires a V4.1-compatible engine that forwards `enable_thinking` and
numeric `reasoning_effort` from `chat_template_kwargs` into its template or
reference encoder and parses DSML tool calls into structured OpenAI tool calls.
The original checkpoint has a Jinja template; 1017 is checked with the pinned
author reference encoder. Hosted APIs with different parameter conventions may
need a server-side adapter. Flint requires a llama.cpp build including its
October 21 architecture support (or another compatible engine).

Model names, GGUF filenames, and server-provided canonical aliases/labels select
profiles. Opaque Strata IDs work when their metadata identifies the checkpoint;
the original served ID is retained in requests. Parent directory names do not
identify a checkpoint. Draft models, MTP sidecars, explicit Base checkpoints,
and unverified named variants are excluded. Architecture fallback is used only
where it identifies an established profile; Spark's shared architecture cannot
distinguish X2.5 from X2.6, so a versioned name takes precedence.

Publisher prefixes such as `unsloth_` are accepted without changing numeric
versions written with underscores. MiniCPM5's `MiniCPM5 2.6B` GGUF metadata name
selects the published MiniCPM5 2B recipe. FrogNano matches only the verified
`FrogNano-4B-2609` checkpoint; it uses its inherited Qwen3.5 thinking switch.
An explicit Base/draft identity prevents a generic remote alias from assigning
the main chat model's profile.

Remote connections use the same alias → filename → model label → served ID
lookup in chat and the sidebar, including Windows paths when the extension runs
on another OS. Local GGUF selections do not determine a remote model's profile.
Selecting another local model also keeps the running model's recipe advertised
in the chat picker and sidebar until the server is reloaded. The existing
reload-required guard blocks chat requests while load changes are pending.
The sidebar shows the default preset; each chat request uses the choice made
in its model picker. Profile-owned sampling controls are hidden because the
preset overrides them. Main models advertising embedded MTP heads remain valid;
prediction sidecars are excluded. Explicit dense Swift checkpoint names take
precedence over Strata's shortened Swift alias for Flash-Next.
The published Swift 1.5 Qwen3.8-27B GSQ-RCO IQ2_XS, IQ2_S, IQ3_XXS and
IQ3_S `-mtp.gguf` packages contain the full chat model plus its prediction
head, so they retain the Qwen3.8 reasoning picker. This exception does not
apply to standalone `mtp-` sidecars or other unverified `-mtp.gguf` files.

Qwen4-35B-A3B GGUFs report the `qwen4exp` architecture used by Flash-Next, so
the profile is matched by name before the architecture fallback. Each identity
(GGUF `general.name`, file name, served or repo ID) is checked on its own. It
matches when it is the base checkpoint (`Qwen4-35B-A3B`, including GGUF names
with spaces) followed only by publishing suffixes: a quant type such as
`UD-Q4_K_XL` or `IQ2_XXS`, `GGUF`, split numbering or a `:quant` tag. Any other
word, such as `-Thinking`, `-Instruct`, `-QAT` or a fine-tune prefix, names a
variant that may publish other samplers. A variant is reported as unverified and
gets no curated profile: neither the base recipe, nor the `qwen4exp`
architecture fallback, nor a bare `qwen4exp` server tag, whose Flash-Next
ladder includes a Medium mode that the Qwen4 template rejects. The template accepts only `xhigh`,
`high`, `low` and `off`, and raises if `enable_thinking` conflicts with the
effort. No Think therefore sends `reasoning_effort: "off"` explicitly, which
also overrides a server started with `--reasoning-effort`. A renamed Qwen4 GGUF
that matches only by architecture still gets the Flash-Next ladder; a server
that advertises `reasoning_effort_levels` in `/props` drops Medium and adds High.

Ergo, MiniCPM5 15B-A2.5B, Raon-1 mini and Hy4-flash use the same per-identity
checkpoint rule as Qwen4: a name followed only by publishing suffixes (quant
type, `UD`, `GGUF`, `MXFP4`, a bundled `MTP` head, split numbering) is the
checkpoint; any other word (`-Abliterated`, `-preview`, `-SFT`, a fine-tune
prefix) makes it an unverified variant with no curated profile. A publisher's
`author_` prefix (`Qwen_Qwen4-35B-A3B-Q4_K_M.gguf`) or DevQuasar's `author.`
prefix (`mistralai.NemoChonk-Nano-95B-A7B-Preview.f16.gguf.Q4_K_M.gguf`) is not
a fine-tune. llama.cpp's `MXFP4_MOE` file type counts as a quant suffix. The file
name or ID decides before GGUF `general.name`, since official GGUFs carry names
such as `MiniCPM5-15B-A2.5B-job1616654-iter000164` (MiniCPM5) or `Huggingface`
(Hy4-flash). A renamed GGUF falls back to its architecture (`ergo`,
`minicpm5_moe`, `raon1`, `hy_v4_flash`), each of which has one published
checkpoint so far. Hy4-flash's `no_think` and Qwen4's `off` are kept when a
server advertises `reasoning_effort_levels`, which only lists standard levels.

The publishing suffixes also cover other servers' packaging, all naming how
the same weights are stored:

- **Radiance `.rad` containers:** the `.rad` extension and the tags of its
  `data/recipes` and published repos. These are IQR formats (`iq4r`, `iqr-v4`,
  `iq4r-l-v4`), `exl3`, weight / activation widths (`w4a8`, `w4nl64`, `u4`),
  int8 forms (`i8`, `i8a8`, `i8g`, `i8e`, `i8vision`), BF16 PLE tables,
  quantisers (`rtn`, `gptq`), bundled drafters (`df2`, `dflash`, `dspark`),
  `-radiance` and the recipe options `protected`, `native`, `yarnN`, `keepN`
  and `hc8m`. A `v1`–`v4` version or an `s` / `m` / `l` size counts only after
  another suffix, so `qwen4-35b-a3b-v2` stays a variant.
- **Lemonade backends:** Lemonade names a model after the recipe that serves
  it: `-NPU`, `-ONNX`, `-Loom`, `-HRX`, `-Strata`, `-vLLM`, `-DS4`, `-Gufo`,
  `-Halogen` and `-TheNoise`.
- **Bracketed quants:** a display name may bracket its quant, as in llama-swap's
  `Qwen4 35B-A3B (Q4_K_M)`.

A `.rad` container packs its drafter, so its `dflash`, `dspark` or `mtp` tag
does not exclude it the way a standalone drafter GGUF is excluded. Radiance
serves the container under a name without `.rad`; there a Radiance format before
the tag (`…-IQ4R-V4-DFlash2`) marks it as a container.

Embedding, reranker, speech-recognition and aligner models are excluded even
where their name starts like a chat model (`Qwen3-Embedding-8B`). A served id
such as `retrieval` does not exclude a chat checkpoint the server names.

GLM-5.3 (Flash and full) and Spark X2.5 / X2.6 use the strict parser too, in
Radiance's spellings as well (`glm53-flash`, `spark-x26-4b`). So
`glm-5.3-flash-uncensored` and `spark-x26-4b-dpo` are unverified variants.
Muse Glimmer still matches loosely, because its published GGUFs carry
free-form suffixes such as `KQuant-17GB`. A Glimmer fine-tune is therefore not
told apart from the checkpoint. Glimmer 1.5 shares 1.0's architecture and
tokenizer, so only the name separates them: a name with `1.5` (or Radiance's
`museglimmer15`) gets the 1.5 profile, and an unversioned Glimmer name is 1.0,
because every published 1.5 name carries its version. The `muse-glimmer`
architecture alone selects neither, and a bare `muse-glimmer` id, alias or
`general.name` is dropped before the remaining names are matched. Meta's
`-assistant` checkpoints (`Muse-Glimmer-1.5-30B-INT4-assistant`,
`Muse-Glimmer-30B-assistant`) are standalone DFlash drafters and are excluded.

On a remote connection, each specific identity (alias, `/props` model path,
served checkpoint, name, id) is checked on its own. The served checkpoint is
what a model card names besides llama-server's model path: vLLM's and
Radiance's `root`, or Lemonade's `checkpoint`. The first one that matches gives
the profile, unless another names a variant of that same checkpoint
(`modelName: Qwen4-35B-A3B-Uncensored` beside `Qwen/Qwen4-35B-A3B`), or of a
release related to it (`Swift-Qwen4-35B-A3B-Uncensored`). Then
none is trusted, as for a contradicting alias list. This applies in any order,
so a llama-server `--alias` that extends the full checkpoint name with a word
(`my-qwen4-35b-a3b-test`) also withholds the recipe from the official file.
Short aliases such as `qwen4-35b` or `coder` identify nothing and do not.
A name that is merely unrecognised, such as Strata's legacy
`qwen3-coder-30b-iq1m`, vetoes nothing.

Mistral 5 Nano Preview ([NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview))
and Mistral 5 Flash Preview ([NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview))
share one recipe. Both cards give temperature 1, top-p 1 and min-p .005, and
`reasoning_effort` low / high / max with high as the default. Every template in
use rejects any other effort and has no off switch: llama.cpp's merged
`mistralai-NemoChonk.jinja`, the v15 template of the open
[llama.cpp PR #35025](https://github.com/ggml-org/llama.cpp/pull/35025) and
Radiance's `mistrallarge5.jinja`. So the picker offers Max, High and Low, and
Copilot's `none` selects the default. The checkpoints ship only `tekken.json`,
with no Jinja template, because vLLM renders through `mistral_common`. The
llama.cpp and Radiance templates write each earlier `[THINK]` block back into
the history, so the profiles preserve reasoning across tool turns. PR #35025's
template drops `reasoning_content`. It also refuses a user turn straight after
tool results (its role-alternation check), which the merged template accepts.

They match strictly, because fine-tunes (`-Uncensored`, `-abliterated`,
`-DankAttn`) were published on release day. The name may be spelled
`NemoChonk-Nano-95B-A7B-Preview`, `Nemochonk Nano` (a GGUF `general.name`) or
`mistral-5-nano`, followed only by publishing suffixes. These include
llama.cpp's `MXFP4_MOE` file type and Radiance's `nemochonk-nano-native.rad`.
llama.cpp's converter writes the MTP head into the main GGUF, so a
`NemoChonk-…-MTP.gguf` is the full model. The standalone drafter is published
as `mtp-NemoChonk-…` and stays excluded, as do `mmproj-` projectors. A GGUF
whose `general.name` names neither model (one published GGUF reports the
snapshot hash `9cd610c3`) falls back to the `nemochonk` architecture, which
both models use. A remote server can also advertise `nemochonk` as a bare tag.

Runtime support:

- **llama.cpp:** support comes from [#35028](https://github.com/ggml-org/llama.cpp/pull/35028),
  merged on December 17 at `80ca635e`. The first release with it is b13445
  (b13443 and b13444 were never tagged). The launcher's version guard asks for b13445 or
  newer for the `nemochonk` architecture. It covers text, vision, DSA sparse
  attention and the MTP head for both sizes. #35025 (draft, branch `mistral5`) adds
  long-context DSA work, the MTP recurrent replay and a faster conversion.
- **Radiance:** support is the open WIP [pull request #1394](https://codeberg.org/StillDeadcode/radiance/pulls/1394)
  (`mistrallarge5`), which serves Nano only. It parses Flash's
  `gdp.decay.lower_bound` and `moe.router_bias_space` and refuses them by name
  until they are verified. Radiance maps `enable_thinking: false` to low. These
  profiles always send an explicit effort, so that mapping is never used.
- **vLLM, including Mistral's fork:** the card serves the model with
  `--tokenizer-mode mistral`. In that mode vLLM answers HTTP 400 to any
  `chat_template_kwargs` and reads `reasoning_effort` as a top-level request
  field. llama.cpp and Radiance expect it inside `chat_template_kwargs`. The
  extension sends the top-level field when the model card says
  `owned_by: "vllm"`, also for Mistral Small 4, Mistral Large 4 and Leanstral 1.5.
  A proxy that hides `owned_by` gets the `chat_template_kwargs` form.

Clef-Omni (`clef-omni`) is a decision model that scores typed options rather
than generating chat text, and Kyutai Hibiki (`moshi`) is realtime speech
translation. They get no chat profile; the launcher still checks their minimum
llama.cpp build (see
[performance settings](performance-settings.md#llamacpp-version-guard)).

Apertus v1.5 gets a **mode-only** profile. Its template and
`generation_config.json` are gated behind the author's terms, and the public
card names no sampler, so the profile is the first `samplingFree` one: the
Think / No Think modes set only `enable_thinking`, requests keep your
**Chat Requests → Sampling** values, and the sidebar keeps those controls
editable (its mode strip shows "your sampling"). It matches only the final
`Apertus-v1.5-8B` / `-70B` checkpoints and their GGUF quants; `-base`, `-SFT`,
`-DPO` and `-RL` stay unverified. The published text-only conversions
(`apertus-v1.5-8b-text-q4_k_m.gguf`, `general.name = Apertus v1.5 8b Text`, and
the served id `katya228/Apertus-v1.5-70B-text-GGUF:Q4_K_M`) match too: they
embed llama.cpp's public `swiss-ai-Apertus-v1.5.jinja` byte for byte. Those two
GGUFs are pinned in `model-profile-sources.json`, so the template check renders
`Deliberation: enabled` / `disabled` for Think / No Think without the gated
author repository. The thinking-mode tool restriction comes from the public
card. Apertus v1.5 shares the `apertus` GGUF architecture with 1.0, so a file
whose name and `general.name` both omit v1.5 (the 70B's `apertus-70b-Q4_K_M.gguf`
/ `Apertus 70B Text`) gets no profile unless the served id names it.

Published `alias_of`, `aliases`, and `meta.aliases` can identify an opaque model
too; conflicting alias families leave sampling free. A bare GGUF architecture
tag (`qwen4exp`, `gemma4`, `gemma4_unified`) is shared by several
checkpoints, so remote resolution consults it last: first the specific alias,
path, name and ID, then specific entries of the advertised alias list, then any
bare tag. A bare tag therefore never overrides a specific identity that names
another family, and contradicting specific aliases stay unverified rather than
falling back to the tag's family. A specific identity that names an
unverified variant also blocks the bare-tag fallback. This applies equally to Gemma 4
servers, which previously took the tag's family in both cases. A bare `muse-glimmer`
tag selects no profile, since Glimmer 1.0 and 1.5 use different controls. Human-readable `meta.label`
is accepted from compatible forks as well as Strata. Alias changes invalidate
picker probes so a reused served ID cannot keep another model's profile.
See the [Strata/Maya catalog audit](remote-catalog-audit.md) for the complete
pinned variant matrix and request-parser verification.

Strata and Maya publish an undated DeepSeek ID for the 1017 checkpoint. Top-p 1
is supported by both cards and matches both native servers. They ignore the
incoming `thinking_mode` field, so No Think uses `enable_thinking: false` instead.
GLM's old-reasoning cleanup is also applied on the client, since these adapters
can discard `clear_thinking`. The client likewise clears earlier reasoning when
a profile sends `preserve_thinking: false`, including Nanbeige Chat and No Think;
reasoning within the current tool turn is retained.

## Copilot SDK harness

When the VS Code Copilot SDK harness uses the registered Llama AIO model, its
Responses proxy and renderer bridge forward `reasoning.effort` as the Language
Model API's model configuration. The same standard effort values and curated
presets therefore apply to local and remote servers, including No Think (`none`).
The backend still receives Chat Completions with template controls nested in
`chat_template_kwargs`; it does not need a Responses endpoint. Missing effort
selections use the advertised profile default.

Public Language Model API calls may pass `modelOptions.reasoningEffort`.
That explicit request choice takes precedence over the editor-injected
`modelConfiguration` default. SDK/schema selections remain the fallback.

Gemma 4, Qwen3, Qwen3.5/3.6, LFM2.5 2.6B, LFM3, MiniCPM5, SmolLM3, Spark X2.6, Nanbeige4.3, Flint, and DeepSeek reasoning is streamed as separate thinking parts on newer
hosts and sent back as assistant `reasoning_content` on later tool turns.
It is counted in context estimates and kept out of the final answer text.
Older hosts without thinking-part support keep the existing text fallback;
use a recent VS Code host for reasoning-preserving agent sessions.
Consecutive streamed tool turns use fresh HTTP connections to avoid reusing
SSE sockets that llama-server is closing; chat POSTs are not retried.
The SSE `[DONE]` marker completes a reply even if the HTTP connection stays
open. Inline `<think>` blocks stream into the thinking channel as they arrive.
A completed thinking-only reply reports a useful error instead of succeeding
without an answer; an output-limit error points to Chat Requests → Max tokens.
View last response includes partial output while a request is running and after
cancellation or failure, along with the finish reason and thinking character count.

This applies through VS Code's Llama AIO provider. A standalone SDK configured
to contact a server directly bypasses the extension: configure that client's
sampling and template parameters separately. Remote servers also need to accept
the template controls; an OpenAI-compatible API alone does not guarantee that.

After compiling core, run the optional upstream bridge contract check:

```sh
NODE_USE_ENV_PROXY=1 node scripts/verify-copilot-sdk-bridge.cjs
```

It executes pinned VS Code Responses translation and renderer bridge code,
checking profile enumeration, context limits, effort/default forwarding, and
tool history/results across all profiles. VS Code services are stubbed; this
does not launch a signed-in SDK harness session. Extension HTTP tests separately
check authenticated remote connections through a URL prefix, served model IDs,
tool conversion, and the selected sampler/template parameters.

## Sources and verification

The pinned author revisions for recipes and templates are recorded in
[model-profile-sources.json](../scripts/model-profile-sources.json). This includes
the official Qwen, XHToken, OpenAI, Z.ai, Ornith, NVIDIA, LiquidAI, Google,
Microsoft, Mistral, DeepSeek, Moonshot, MiniMax, LG, Baidu, Tencent and other
author repositories surveyed below. Each entry can be inspected at
`https://huggingface.co/<id>/tree/<revision>`.

Additional author cards:

- [Amazon Ergo, pinned](https://huggingface.co/Amazon-FMR/Ergo/blob/6c3135eb42c8ef2ae46eb693e1a503f57432ff26/README.md): recommended sampling 1/.99 and fixed reasoning effort.
- [MiniCPM5 15B-A2.5B, pinned](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B/blob/7fb38b9e63b56bf2bf9558a961bccca65fc2d2b6/README.md): general-task thinking and non-thinking recipes.
- [Raon-1 mini, pinned](https://huggingface.co/KRAFTON/Raon-1-mini/blob/0e4f53b9a81dd0fac2da1cf0967a8a960b9f7e25/README.md): sampling and reasoning-effort notes.
- [ERNIE-5.5-Flash-Preview, pinned](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview/blob/32b76b6af10728554292bfc0f53e5dbb827109b4/README.md) and its [generation config](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview/blob/32b76b6af10728554292bfc0f53e5dbb827109b4/generation_config.json): sampling 1/.95; thinking on by default, `reasoning_effort` low / medium / high (default high), off with `enable_thinking: false`. The repository ships no chat template, so it is not in the template check; the modes were rendered against Radiance's `deploy/chat-templates/ernie55-chat-template.jinja`.
- [Hy4-flash, pinned](https://huggingface.co/tencent/Hy4-flash/blob/1e3e4005da28b6ef7f53c1298b09c8e00bfc659e/README.md): `reasoning_effort` `high` / `no_think`, sampling .9/1.
- [Mistral 5 Nano Preview, pinned](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/README.md) and [Flash Preview, pinned](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/418b84aa0a1f4c912fe220f544f515a44b259389/README.md): sampling 1/1, min-p .005; `reasoning_effort` low / high / max (default high). The repositories ship no Jinja template. The check renders the merged llama.cpp template embedded in ggml-org's [Nano](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/48991d10ec5bf9742ac5f36964b3109b393728db) and [Flash](https://huggingface.co/ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF/tree/7587a0b85c5fb146d069588cb2a7aa6912eb3af9) MXFP4 GGUFs and PR #35025's template embedded in [Nu0p's MXFP4-MTP GGUF](https://huggingface.co/Nu0p/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/0d525ba91cf51a674ae7ee58d756006839d42fbb). Nu0p's needs `assistantAfterTools`, because that template refuses a user turn straight after tool results. Radiance's [`mistrallarge5.jinja`](https://codeberg.org/hazyumps/radiance/src/commit/7b32124646ebf77201f35560fb063849a089e635/deploy/chat-templates/mistrallarge5.jinja) (PR #1394, Codeberg) was rendered separately with the same fixtures: all three presets, reasoning kept, and none / medium / xhigh rejected.

- [Qwen4 35B-A3B, pinned](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/generation_config.json): thinking sampler 1/.95/20. The non-thinking recipe and effort levels come from the [original ggml-org GGUF card](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF-old/blob/139730111990ae9f6dee8c4660d15a3b7a127c95/README.md); ggml-org later moved that upload to `-old` and republished split GGUFs under the original name. The check below renders the templates embedded in the pinned current ggml-org Q4_K, original ggml-org Q4_K_M and Unsloth UD-Q4_K_XL GGUFs.

- [Apertus v1.5 8B, pinned](https://huggingface.co/swiss-ai/Apertus-v1.5-8B/blob/1519de0ae7f3d114879291810a58259966f64c99/README.md) (the 70B card at [b212ebf8](https://huggingface.co/swiss-ai/Apertus-v1.5-70B/blob/b212ebf8758bcd8200cc26b83a3f14759a94aa56/README.md) is identical): thinking mode via `enable_thinking` (off by default) and no tool calling in thinking mode. The author template and generation config are gated and no sampler is applied; the template is checked through the pinned public text GGUFs ([8B](https://huggingface.co/Colby/apertus-v1.5-8b-text-Q4_K_M-GGUF/tree/248ec68a63e219e3f061e4c946fc8a20d63b9975), [70B](https://huggingface.co/katya228/Apertus-v1.5-70B-text-GGUF/tree/602f2f01c1e3ed4f8e3da4c56fb52c7b593f43ab)), which embed [llama.cpp's upstream template](https://github.com/ggml-org/llama.cpp/blob/a3f7cb2b9af09a001c9be9c9bc04b7de87162f9c/models/templates/swiss-ai-Apertus-v1.5.jinja).
- [LFM3 1.7B, pinned](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/40ebe0aa6662c9d40389c2f5d565b6a2c6aebacd/README.md): General/STEM samplers, binary thinking, reasoning-history policy, and XML tools.
- [LFM3 VL 2B, pinned](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/f83d2b0a2296aaa277f394990a9b8b949ddf9691/README.md): sampler, thinking controls, and projector.
- [LFM3 Audio 2B, pinned](https://huggingface.co/LiquidAI/LFM3-Audio-2B/blob/9d49701c372d6011d900f6abb40c6b296fb706dd/README.md) and [Omni 2B, pinned](https://huggingface.co/LiquidAI/LFM3-Omni-2B/blob/ce2458cbce4ad970f92032ed94e3d18d30b04f9c/README.md): text generation and modality limitations.
- [Spark X2.6 1.7B, pinned](https://huggingface.co/XHToken/Spark-X2.6-1.7B/blob/f18c032c7675f807c0fdffe281dbe124edba2605/README.md): sampler and runtime instructions; the pinned template verifies its High/Low reasoning controls.
- [FrogNano 4B 2609, pinned](https://huggingface.co/microsoft/FrogNano-4B-2609/blob/b90468c11a913c1916b4542b4b7a530ec42024a4/README.md): evaluation temperature .6 and repeat penalty 1; inherited Qwen3.5 template verified in both thinking modes.
- [Nanbeige4.3 33B, pinned](https://huggingface.co/Nanbeige/Nanbeige4.3-33B/blob/c1093c501cc6460427c0ac634db7223d0450c0ee/README.md): agent/chat samplers, binary thinking control, reasoning-history policy, XML tools, and 512K model context.
- [Nanbeige4.3 3B, pinned](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/blob/e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de/README.md) and [official GGUF card, pinned](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/blob/fe50591c889c2beeb957f0bc39a9bec23783846f/README.md): agent/chat samplers with top-k 20, binary thinking control, reasoning-history policy, XML tools, and 512K model context; architecture is the upstream `nanbeige` looped layout shared with 4.2 3B.
- [Bonsai 2 27B, pinned](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/blob/b072e1d3b35a0a630cece372c2127528e0994386/README.md): sampler and supported efforts; the repository publishes GGUFs, so template verification uses its Qwen3.8 base rather than claiming a direct Bonsai template render.
- [Muse Glimmer, pinned](https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF/blob/b44f1072cf75e918a1b82a3a17b45c4389b076e7/README.md): reasoning_strength controls and sampler; the [author template](https://huggingface.co/meta-models/Muse-Glimmer-30B/blob/1b461a261934254dc8f8a1cdce71687c72498b50/chat_template.jinja) verifies all four efforts.
- [Muse Glimmer 1.5, pinned](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/README.md): reasoning_effort (low / medium / high / xhigh, default xhigh) and the unchanged 1.0 sampler from `generation_config.json`; the author template and the [official GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) render each effort's reasoning budget (8 / 32 / 256 / 512).

### Architecture coverage

The December 2026 survey went through all 186 text-generation architectures in
llama.cpp master (`a105b192`). For each one it took the author's flagship instruct
checkpoints and added a profile where the author publishes a sampler (in the
model card or `generation_config.json`) and the template rendered for every mode.
For gated Meta and Google repos, the sampler and template come from
Unsloth's verbatim copies. Matching is by checkpoint name. An architecture
fallback is used only where every published checkpoint shares one recipe:
`minimax-m2`, `minimax-m3`, `exaone-moe`, `zaya1`, `k2-horizon`,
`beam`, `xing4_0`, `limite`, `mistral-large4`, `ricursive` and `nemochonk`. Architectures
such as `llama`, `gemma3`, `mistral3`, `seed_oss`, `hy_v3`, `olmo2`,
`laguna`, `step35` and `deepseek2` carry many unrelated fine-tunes, so they
stay generic unless a named checkpoint matches. `kolibri1` and `bienenelfe1`
also stay generic: official GGUFs of Bienenelfe 1.0 (top-p .97) and 1.1
(top-p .99) both say `kolibri1`, so only the name tells them apart. On remote connections the
eleven tags above count as bare architecture identities, like `qwen4exp`. Some
also spell a checkpoint name (`minimax-m2`), so they are resolved only after
every specific alias, path, served checkpoint, name and id. An unverified specific identity
still blocks them.

Each surveyed source with more than one mode lists the prompt markers its
modes must produce (`expect` in the sources file), written per pinned
template rather than derived from the profile. Examples are the generation
prompt's opening or closing think tag, MiniMax M3's adaptive prompt with
neither tag, Seed-OSS's zero-budget reflection, and the effort line in GLM-5.2,
Beam, Kolibri, Hy3 and Mistral's `[MODEL_SETTINGS]`. A swapped or inert preset
fails the check. The check also renders every mode under each other mode's
controls as server defaults (llama-server merges `--chat-template-kwargs`
under the request). That is why Nemotron's Think sets `low_effort` /
`medium_effort` to false and Seed-OSS's Think sets `thinking_budget` to -1.

Some templates (Gemma 3 / 3n, Phi-4 Reasoning, Olmo 3 Think, GLM-Z1, BitNet,
dots.llm1, AFM, ERNIE PT, Apertus and Limite) have no tool role or reject
OpenAI-style tool definitions. Their sources set `noTools`, which limits the
template check to plain chat. With tools, llama.cpp falls back to its generic
tool format or rejects the request. DeepSeek V3.1 / R1 concatenate tool-call
arguments, so their check passes arguments as JSON strings, as llama.cpp does
(`stringArguments`).

Not profiled:

- **Not chat models:** embedding, reranker, TTS, OCR, decision, diffusion
  (including Clover), draft/MTP and encoder architectures, as well as legacy
  architectures that only publish base weights.
- **Gated with no verbatim mirror:** Cohere Command A and tiny-aya, Muse Spark.
- **Sampling given only in code examples or as a range:** Jamba, Ling 2.0,
  Maincoder, talkie, Phi-4 / Phi-4 mini instruct and Phi tiny MoE
  (temperature-0 examples), Phi-4 mini flash reasoning, Trinity Nano Preview,
  EXAONE 4.0 ("below 0.6"), Ministral 3 Instruct ("below 0.1").
- **No published recipe:** Granite 4.x, Kimi Linear, Inkling 2 Small, Maple,
  DFM Mimir, SenseNova U1.6, Step-3.7-Flash, OLMoE.
- **Not verifiable:** Hunyuan 7B / A13B (the card's thinking switch is missing
  from the repository template), Qwen2.5-VL (greedy generation config), MiniMax M1 (its
  template needs typed content parts that the check cannot render).
- **No template in the repository:** DeepSeek V3.2 / V4, Kimi K3 / K3.1. Their
  templates exist only inside multi-hundred-GB GGUFs.

`npm test` checks identity boundaries, advertised modes, CLI selections, numeric
samplers, and complete extension HTTP requests through opaque remote IDs.
The optional check below renders every advertised mode against pinned author
templates/reference encoders with both plain chat and tool-call/result history. It also verifies
that different template controls actually change the rendered prompt.

```sh
npm run compile -w @llama-aio/core
python3 -m venv /tmp/llama-aio-template-check
/tmp/llama-aio-template-check/bin/pip install 'jinja2==3.1.6'
/tmp/llama-aio-template-check/bin/python scripts/verify-model-templates.py
```

Validation also includes real CPU inference with Spark X2.6 4B Q4_K_M on
llama.cpp b11729: High, Low, and No Think, with plain chat and tool history.
These are short output-budget smoke checks, not quality or throughput benchmarks.
Spark X2.6 1.7B Q4_K_M also passes all three modes, Chinese output, structured
tools, tool-result history, and cancellation/recovery through the real VS Code
Language Model API on b11936. LFM3 1.7B Q4_K_M passes General, Math / STEM,
No Think, structured tools, and thinking/tool-result history using a source
build at `19cce6919` (reported b11938), including managed-local and remote
connections. One No Think arithmetic prompt (`What is 2+2? Answer with one
number.`) returned `2`; it reproduced directly against the native server with
prompt caching disabled, while thinking returned `4`. A Chinese exact-output
instruction also elicited extra text. These are observed model/runtime quality
limits, not a claim of comprehensive answer accuracy. In a subsequent CPU check
with official b11951, the VL, Audio, and Omni Q4_K_M models and Q8 projectors
answered text prompts and completed a structured tool-call/result exchange via
the extension. VL and Omni also identified a simple red image through that API.
Native llama.cpp transcribed a known audio clip with Audio and Omni, and both
produced non-silent WAV files; speech intelligibility was not evaluated. Those
audio tests did not use the extension. GPU throughput, video, and a signed-in
Copilot harness were not tested.
MiniCPM5 2B Q4_K_M also passes CPU inference on b11729 with thinking on/off and
a native structured tool call. A further VS Code Language Model API check on
b11938 switched between LFM2.5 230M Q8_0, MiniCPM5 2B Q4_K_M, and Spark X2.6
4B Q4_K_M, confirmed their displayed profiles and short replies, and exercised
MiniCPM5 thinking and a complete structured tool-result turn. Model reloads
took roughly 3–5 seconds on the two-core CPU test host; those figures are not
GPU benchmarks. Nanbeige4.3's pinned template passes native b11729
`/apply-template` checks for all three presets, XML tool history, and reasoning
retention (an existing MiniCPM model supplies server startup; no Nanbeige weight
inference is claimed). Other profiles have contract/request/template coverage, not a claim that every
checkpoint was loaded on every backend. Use a recent compatible server; Bonsai's
ternary weights specifically require Prism's fork, which the standard installer
does not supply. DeepSeek's 1017 encoder check executes pinned, reviewed author
Python code; it is optional and outside the default test suite. GGUF-only
template checks read a bounded 32 MiB prefix of the pinned model file instead
of downloading the full checkpoint. For hard Flint tasks, the author recommends
an output budget of at least 32K tokens; adjust Max tokens and the served
context accordingly.
