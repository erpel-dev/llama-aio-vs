# Strata and Project Maya remote profile audit

Checked October 24, 2026 against:

- [Strata 7dd5cf18e68c](https://github.com/Niko1221/Strata/tree/7dd5cf18e68c639a8773e096c5c79f971ea2a9f5): setup/model tables, Desktop labels and API routes, standalone API, and request normalization.
- [Project Maya f26d8bab43f9](https://github.com/mw00/project-maya/tree/f26d8bab43f9b10f0475986b541dc46ada45285e): installer catalogs, served names, API routes, and request normalization.

All **25 native Strata variants** and **14 Maya variants** select compatible
profiles using their normal published identities/metadata. The five entries in
Strata's legacy display catalog are covered too. The exact IDs, labels, expected
profiles, and source revisions are in the [test snapshot](../packages/core/test/fixtures/remote-model-catalogs.json).

| Source | Variants | Published identity / Desktop ID pattern | Profile |
| --- | ---: | --- | --- |
| Strata original | 4 | `qwen3.8-flash-next-*`; Desktop `q2_0`, `iq2_xs`, `iq3_xxs`, `iq3_s` | Qwen3.8 Flash-Next |
| Strata Swift | 3 | `swift-1.5-*`; Desktop `swift-*` | Qwen3.8 Flash-Next |
| Strata Coder | 1 | `qwen3.8-flash-next-coder-*`; Desktop `coder-iq1_m` | Qwen3.8 Flash-Next, not original Qwen3-Coder |
| Strata Unsloth | 5 | `qwen3.8-flash-next-unsloth-*`; Desktop `unsloth-*` | Qwen3.8 Flash-Next |
| Strata Gyro | 2 | `qwen3.8-flash-next-gyro-*`; Desktop `gyro-gyro-s`, `gyro-gyro-m` | Qwen3.8 Flash-Next |
| Strata NVFP4 | 3 | `qwen3.8-flash-next-nvfp4-*`; Desktop `nvfp4-*` | Qwen3.8 Flash-Next |
| Strata Qwen3.6 | 3 | `qwen3.6-35b-a3b-*`; Desktop `qwen36-*` | Qwen3.5 / 3.6 |
| Strata DeepSeek | 4 | `deepseek-v4.1-flash`; Desktop `deepseek-v4.1-flash-ist-das-{1.75,2.00,2.25}bpw` / `*-ud-q8_k_xl` | DeepSeek V4.1 Flash / 1017 |
| Maya GLM | 7 | `glm-5.3-flash` for all Maya-S/S24/M/L/Derisked/EXL3 installer choices | GLM-5.3-Flash |
| Maya DeepSeek | 7 | `deepseek-v4.1-flash` for all GGUF/Maya/EXL3 installer choices | DeepSeek V4.1 Flash / 1017 |
| Legacy Strata display list | 5 | Full family in `meta.label`; short IDs in the snapshot | Qwen2.5 0.5B Instruct, Qwen3-Coder Instruct, original Qwen3 |

Desktop adds instance suffixes such as `--2`; the family label still identifies
the model and the original suffixed ID is retained in chat requests. Mac and
Intel installer choices are subsets of the Strata catalog above. Preview/design
entries are not additional downloadable checkpoints. Image-generation and
draft-only models are not chat-profile candidates.

## Gaps found and fixed

1. **DeepSeek Off was ignored.** Both native request parsers discard incoming
   `thinking_mode`. They accept `enable_thinking: false`. The profile now uses
   that field, with numeric budgets 50/75/100 for Low/High/Max.
2. **Undated DeepSeek IDs selected a different sampler.** Both projects use
   `deepseek-v4.1-flash` for 1017. Top-p 1 now covers both versions; it is also a
   published option for the original checkpoint. Official IST-DAS tags resolve
   directly as well.
3. **Published aliases and fork labels were missed.** Monitor and chat now share
   parsing for `alias_of`, top-level `aliases`, `meta.aliases`, and `meta.label`.
   Actual canonical identities take precedence over alias guesses. Conflicting
   alias families produce no curated profile.
4. **A reused ID could retain stale modes.** Identity changes invalidate picker
   probes. Fresh aliases beat remembered labels, and an identified unknown or
   ambiguous model clears the old cached profile.
5. **GLM history cleanup could be discarded by the adapter.** The client applies
   `clear_thinking` to earlier assistant turns itself, retaining reasoning and
   tool calls after the latest user prompt.
6. **The legacy Qwen2.5 0.5B starter lacked a profile.** It now has the pinned
   generation recipe: temperature .7, top-p .8, top-k 20, repeat penalty 1.1,
   with no fictitious thinking modes.

## Other local engines

Checked December 14, 2026 against each engine's source. These model-card fields
now feed profile matching; inline tests in `remoteServer.test.ts` and
`modelProfiles.test.ts` cover them:

| Engine | Field | Use |
| --- | --- | --- |
| vLLM, Radiance | `root` on each `/v1/models` card | Served checkpoint (vLLM's `--model`, Radiance's `.rad` path, one per fleet model) |
| Lemonade | `checkpoint`, else `checkpoints.main` | Served checkpoint (`unsloth/Qwen3-8B-GGUF:Q4_1`) |
| llama-swap | top-level `name`; `meta.llamaswap.aliases` | Model name; aliases (filled whether or not alias records are listed) |
| llama-swap | `/props?model=<id>&autoload=false` | The loaded model's backend `model_path` |
| GPT4All | `root` | Ignored: it repeats the display name `id` |

The served checkpoint is kept in its own `modelCheckpoint` field, apart from
`modelPath`. The sidebar treats `modelPath` as a file that may be loaded or
deleted, and a remote repository id is neither. llama-swap's `/props` is asked
only for a model whose status is `loaded`. Any `autoload` value other than
`true` / `1` makes llama-swap answer 409 rather than start a model
(`internal/server/props.go`). The request has a 2-second timeout, is skipped
after an API-key refusal, and shows as `/props?model` in the sidebar's probe
list. Its `model_path` also becomes the TUI's remote model label, which
therefore shows the backend GGUF instead of the llama-swap alias.

LocalAI (`id` only), Jan (llama-server's own ids) and GPT4All (display names
such as `Llama 3.2 1B Instruct`) expose no checkpoint. Their names match when
they spell a profiled checkpoint. QEngine's `dsv4_app` serves DeepSeek V4.1 Flash
as `deepseek-v4.1-flash-qengine` (its `--served-name` default) whatever model
folder it loads, so a fine-tune served under that default gets DeepSeek's profile.

## Recheck, December 30, 2026

Checked against Strata 0.2.47 (03bfd7f, plus the live catalog of 0.2.46),
Radiance 2.14.0 (9de96b5), the 377 `.rad` files published on Hugging Face, and
llama.cpp master 627e27c65 (b13842). The author templates of all newly profiled
models are pinned in `scripts/model-profile-sources.json`, and every mode was
rendered with `scripts/verify-model-templates.py`.

- **Strata:** Ling-3.2-Air had no profile, the UkisAI (Swift-Qwen4) builds were
  refused, and Hy4.1-Flash and DeepSeek 1214 were shown as their predecessors.
  What stays refused is modified: `-abliterated` and `CHiPS` builds.
- **Radiance names:** containers with a bundled `DFlash2` / `DSpark` drafter were
  excluded as drafters when served without `.rad`, and storage tags such as
  `df2-1215`, `ktq-v1-m365`, `mxfp4-iq8r-trunk`, `iq3r-xs`, `mx28` and `4.71bpw`
  made official weights look like fine-tunes. Short names (`swift-qwen4-*`,
  `cascade3-*`, `glm54-*`, `hy41-flash-*`, `deepseek41-*`, `muse15-*`) are known.
- **Radiance effort levels:** read from the model card, so fine-tunes without a
  profile get a picker with the levels their template accepts.
- **llama.cpp since b13172:** GLM-5.4, Quark, MiniMax-M3.1-Flash (which lost M3's
  `thinking_mode`), Terminus-1, MiniCPM-o 5.5 and Mage-VL-Cowork have profiles.
  Aion Instruct and Relic-Y2K-20B-Chat publish neither a sampler nor a thinking
  switch, so they keep your Sampling settings. Clef-2 is a decision model.
- **False matches:** Qwen3 embedding, reranker, ASR and aligner models no longer
  get the Qwen3 chat profile.

Not recognised on purpose: tags whose effect on the weights is unclear
(`mlfix`, `s125`, `keystones`, `pruned`, `long`, `self`), and `ling3-*`, which
several models share.

## Limits and verification

An opaque ID without identifying metadata cannot be recognized reliably.
`q2_0`, `Maya-M`, `pack/full`, and generic bpw filenames are not global model
names. In particular, Maya's installer uses related Maya-M names across GLM and
DeepSeek choices. They must not be mapped by string alone. Custom imports and
future catalog additions need a recognizable canonical name, filename, label,
or an unambiguous published alias. Native engine sampler limits still apply.

`npm test` checks the complete pinned matrix and extension HTTP requests,
including Desktop instance suffixes, aliases, unchanged request IDs, selected
modes, profile switches, and cache invalidation. This is identity/protocol
coverage; the full GPU checkpoints are not loaded by this audit.

After compiling core, the optional check below executes the two pinned upstream
frontend modules and renders their DeepSeek prompts without starting an engine:

```sh
npm run compile -w @llama-aio/core
python3 -m venv /tmp/llama-aio-remote-check
/tmp/llama-aio-remote-check/bin/pip install 'jinja2==3.1.6'
/tmp/llama-aio-remote-check/bin/python scripts/verify-remote-catalogs.py
```

It verifies **146 mode requests across all 39 native variants**, including the
actual thinking/Off prompt markers and numeric DeepSeek budgets. It also
reproduces the old ignored-field behavior. The revisions are pinned for
repeatability; this is not a promise about future upstream catalogs.
