# Optional llama.cpp performance settings

Available in both VS Code and the terminal UI. Changes take effect on the next local server start/reload. They do not configure a remote Strata, Project Maya, or llama.cpp server; those must be configured on the server machine. Copilot Chat and Copilot SDK/CLI requests use the same local server and benefit from its configuration.

| Saved setting (`state.loadSettings`) | UI / upstream flag | Default |
| --- | --- | --- |
| `moeCacheMiB` | GPU expert cache (MiB), `--moe-cache-mib` | `0` (off) |
| `draftSampling` | Draft sampling, `--spec-draft-sampling` | `auto` |
| `draftProbability` | MTP draft probability, `--spec-draft-p-min` | `0` |
| `dflashProbability` | DFlash draft probability, `--spec-draft-p-min` | `0` |
| `draftBatchSize` | Draft batch size, `--spec-draft-n-ubatch` | `0` (inherit main physical batch) |
| `plePath` | External PLE-only GGUF, `--shard` / `--ple` | Empty (built-in table) |

## External PLE tables

In the VS Code sidebar, select the main model, then use **PLE table → Choose…**
to attach a local PLE-only GGUF. The Command Palette also has **Llama AIO: Choose
PLE Table…**. Choose **Reload** to apply a change; **Clear** restores the built-in
table. A backbone exported without PLE requires an attachment before starting.
The terminal UI shares `state.loadSettings.plePath` in `config.json`; it does not
have a separate PLE picker yet. Switching main models clears the attachment.

Support is detected from the active executable's help (`--shard` or `--ple`),
including compatible forks/backports. Upstream first shipped it in **b12233**.
An unsupported binary refuses to start with an attachment. Remote servers manage
their own tables.

Use a table from the **same checkpoint** as the backbone. Different quantization
precisions are supported. The file must contain only `per_layer_token_embd.weight`;
Llama AIO checks its dimensions (including hashed PLE head ranges when present).
Matching dimensions cannot establish checkpoint provenance. See
[upstream conversion and loading instructions](https://github.com/ggml-org/llama.cpp/blob/master/docs/models.md#exporting-per-layer-embeddings-separately).

Memory estimates replace the original table, count the external table once,
and recalculate MoE/FFN proportions and lazy-loading placement. A dedicated PLE
backbone shard may be absent only when the remaining declared tensor count
confirms that one tensor is missing. External PLE files are not automatically
deleted with a model, since several quants may share them.

### Download estimates

The library's Hugging Face file list estimates fit before download. For
repositories whose GGUF architecture keeps a host-side PLE table (`qwen4exp`,
`gemma3n`), it leaves the table out of the requirement. Against free VRAM the
table never counts, because llama.cpp keeps it as a host-side lookup. Against
system RAM it counts unless mmap is enabled and `--lazy-mode` would read it from
disk, the same rule the Memory card uses. Each row names the table it left out.

The table size is measured from the headers of split shards 2…N, which are only
a few kilobytes: Unsloth stores the table alone in the last shard, while ggml-org
mixes it into a shard with experts. The first shard is not read, since its
header carries the tokenizer. If the table is not in a later shard (single-file
GGUFs), or Hugging Face refuses a request such as with HTTP 429, a `qwen4exp`
row falls back to the typical 40% share and shows the size with `≈`. The list
appears immediately and updates once the measurement finishes.

## llama.cpp version guard

A model newer than the installed llama.cpp fails while loading, with an error
deep in the server log, for example `unknown pre-tokenizer type: 'qwen4'`. Two
checks turn that into a prompt to update:

- **Before a local start or reload**, the selected GGUF is compared with a table
  of minimum upstream builds (`packages/core/src/llamaBuildRequirements.ts`).
  A model is identified by its architecture, its `tokenizer.ggml.pre`, or a
  metadata key: Qwen4-35B-A3B keeps the older `qwen4exp` architecture and only
  its `qwen4` pre-tokenizer is new; Apertus v1.5 keeps `apertus` and adds
  `apertus.vocab_size_out`. When the installed build is older, a dialog offers
  **Update llama.cpp** (then starts) or **Start anyway**. A System (PATH) binary
  is updated by its package manager, so only **Start anyway** is offered there.
- **After a failed start**, the error and the last log lines are matched
  against llama.cpp's loader errors: unknown architecture, pre-tokenizer or
  projector type (the build is too old), or a wrong tensor count, missing tensor
  or tensor shape (usually too old, possibly a damaged or mismatched file). The
  error toast explains this and offers **Update llama.cpp & retry**, unless the
  installed build is already the newest release known, in which case it says
  that a later release or a fork is needed. This also covers models the table
  does not list yet.

The installed build number comes from the release tag. Without one (a PATH or
source build), `llama-server --version` is used; a source build from a shallow
clone counts only its fetched commits and reports a much lower number, so the
dialog says the number is what the binary reports and still offers to start.

| Model | GGUF identity | First build | Support |
| --- | --- | ---: | --- |
| Mistral 5 (NemoChonk) | `nemochonk` | b13445 | [#35028](https://github.com/ggml-org/llama.cpp/pull/35028) |
| Aleph Alpha Bienenelfe (e.g. Bienenelfe-Mini) | `bienenelfe1` | b13172 | [#34301](https://github.com/ggml-org/llama.cpp/pull/34301) |
| Qwen4-35B-A3B | `tokenizer.ggml.pre` = `qwen4` | b12969 | [#33626](https://github.com/ggml-org/llama.cpp/pull/33626) |
| Amazon Ergo | `ergo` | b12938 | [#33485](https://github.com/ggml-org/llama.cpp/pull/33485) |
| Cloudflare Clef-Omni | `clef-omni` | b12920 | [#33354](https://github.com/ggml-org/llama.cpp/pull/33354) |
| Apertus v1.5 | `apertus.vocab_size_out` | b12898 | [#32880](https://github.com/ggml-org/llama.cpp/pull/32880) |
| MiniCPM5 MoE | `minicpm5_moe` | b12847 | [#32644](https://github.com/ggml-org/llama.cpp/pull/32644) |
| Raon-1 mini | `raon1`, pre-tokenizer `raon` | b12758 | [#32176](https://github.com/ggml-org/llama.cpp/pull/32176) |
| Tencent Hy4-flash | `hy_v4_flash` | b12755 | [#32960](https://github.com/ggml-org/llama.cpp/pull/32960) |
| Kyutai Hibiki | `moshi` | b12619 | [#32491](https://github.com/ggml-org/llama.cpp/pull/32491) |
| Inkling 2 Mini | `inkling2_loop` | b12600 | [#32694](https://github.com/ggml-org/llama.cpp/pull/32694) |
| Domyn Edge 4B | `domynedge`, pre-tokenizers `domyn-edge`, `f2llmv2` | b12568 | [#32559](https://github.com/ggml-org/llama.cpp/pull/32559) |
| Muse Glimmer 1.5 (Meta's GGUF) / Inkling 2 | `tokenizer.ggml.pre` = `inkling2` | b12406 | [#32217](https://github.com/ggml-org/llama.cpp/pull/32217) |
| Aleph Alpha Kolibri-1 / Bienenelfe 1.1 | `kolibri1` | b11709 | [#30673](https://github.com/ggml-org/llama.cpp/pull/30673) |
| Muse Glimmer | `muse-glimmer` | b10353 | [#26841](https://github.com/ggml-org/llama.cpp/pull/26841) |

llama.cpp renamed `kolibri1` to `bienenelfe1` in #34301 and still loads both.
Bienenelfe-Mini's official GGUF says `bienenelfe1`, so it needs b13172. The
official Bienenelfe 1.1 GGUF still says `kolibri1` and loads from b11709.

Muse Glimmer 1.5 keeps 1.0's `muse-glimmer` architecture. Meta's own 1.5 GGUF
switched its pre-tokenizer to `inkling2`, so it needs b12406; third-party 1.5
GGUFs keep `llama4` and load from b10353 like 1.0. Images and video with the
1.5 `mmproj` need b13489 (#35153). Projector files are not checked before
launch, but an unknown projector type after launch offers the same update.

Each build is the first release tag that contains the support commit. To add a
model, find that commit's tag with `git ls-remote --tags origin` and the new
architecture, pre-tokenizer or key in its diff of `src/llama-arch.cpp` and
`src/llama-vocab.cpp`.

### Automatic updates

**Update llama.cpp automatically**, under llama.cpp → Backends & install options,
is off by default. When on, Llama AIO installs the newest release for the active
backend right before a local start or reload, about 90 seconds after VS Code
opens, and every 6 hours, but only while no local server is running, so a chat
in progress is never interrupted. It uses the cached release check (45 minutes)
and does nothing for System (PATH) or a backend that is not installed yet.
Installing a specific release tag or an archive turns it off, so a pinned build
is not replaced; a notice says so.

## Compatibility

The launcher probes the exact executable's `--help` using the same environment and runtime wrapper as server start. Each flag is checked independently; probabilistic drafting also requires that the help lists the `probabilistic` choice. This supports intermediate versions and forks/backports without assuming release numbers have the same meaning everywhere.

If the executable is missing or the help probe fails/times out, these optional flags are omitted. Expert caching also requires the same binary to expose a GPU through `--list-devices`: CPU-only PATH binaries advertise the flag but would fail if it were used. Results are cached briefly by executable identity and invalidated when it is replaced. A failed help probe is retried after a short delay. The VS Code controls explain when support is unavailable; saved values survive a downgrade so they can apply again after upgrading. Copy command uses the same guard, and the server log records requested optimizations that could not be applied.

The guard applies to these new optional features. It does not make every existing Llama AIO setting compatible with arbitrarily old llama.cpp releases.

Upstream sources checked against [344be0a60074e6395da3c4a4f300f7361df5a67d](https://github.com/ggml-org/llama.cpp/blob/344be0a60074e6395da3c4a4f300f7361df5a67d/common/arg.cpp) (October 25, 2026).

## GPU expert cache

[Added October 7, 2026](https://github.com/ggml-org/llama.cpp/pull/29887), with subsequent multi-GPU and cache-policy improvements. This caches frequently used host-resident MoE experts on the GPU. It can help generation when a large MoE model cannot fit entirely in VRAM.

Set CPU MoE layers first. Only host experts in layers assigned to the GPU qualify: for partial GPU offload, the first N CPU-MoE layers must overlap the last GPU-offloaded layers. The feature is inactive for dense models, CPU-only execution, or when no such overlap exists. Upstream rejects Tensor split mode, so Llama AIO suppresses the cache in that mode as well. The saved budget remains available if the configuration becomes eligible again.

The cache duplicates weights. Original experts still occupy RAM. The memory estimate adds the full requested budget to VRAM, including warm-context totals, fit checks, and the Weights bars. For multiple GPUs, the budget is distributed only among GPUs with eligible experts. Actual allocations are layout-dependent and may be smaller; automatic splitting is approximate because upstream uses free memory at model-load time.

Leave this off until you have spare VRAM. Choose a modest explicit budget, then compare generation speed and actual VRAM use. Automatically reserving a fixed amount could force a shorter context, reduce resident model layers, or cause an allocation failure. There is no universal safe budget.

## Draft sampling

[Probabilistic MTP added October 2, 2026](https://github.com/ggml-org/llama.cpp/pull/27694). `auto` enables it for MTP, including N-gram + MTP, only when advertised by the binary. Older binaries keep their existing drafting behavior. `greedy` explicitly selects the previous strategy.

Probabilistic drafting can improve acceptance at nonzero temperature. The target verifies drafts with rejection sampling, preserving its sampling distribution. Gains vary by model, temperature, hardware, and draft length; Auto does not enable speculation for a model that does not already use MTP.

For DFlash, `auto` also passes the flag when the binary advertises it. Only DFlash2 drafts use it, starting with b11834 ([#30663](https://github.com/ggml-org/llama.cpp/pull/30663)), along with some DSpark drafts. Plain DFlash drafts and older builds ignore it and stay greedy. At temperature 0, drafting is greedy in every case.

## Draft probability

`--spec-draft-p-min` stops a draft at the first token below this probability. MTP and DFlash have separate values.

DFlash defaults to 0, the llama.cpp default. A DFlash draft is computed as one block, so stopping early saves only verification work. In the [Glimmer 1.5 benchmark](../benchmarks/glimmer-1.5/Glimmer-1.5-benchmark.html), 0 decoded faster than 0.75 at every prompt length: 128 vs 113 tok/s at 4k and 80 vs 62 tok/s at 64k.

MTP also defaults to 0. llama.cpp itself changed its default from 0.75 to 0 [three days after adding MTP](https://github.com/ggml-org/llama.cpp/pull/23269) and warns that a threshold cuts probabilistic drafts short. With the short drafts Llama AIO uses, a published [35B MoE test](https://huggingface.co/peculiar-ragdoll/Tiel-Coder-35B-A3B-GGUF-MTP) measured 94 tok/s at 0 vs 85 at 0.8 with one draft token, and 90 vs 86 with three. A threshold helped with eight. Try one if you raise **Max draft tokens**.

Earlier versions used 0.75 for both methods. That value changes to 0 on update; any other value you set is kept.

## MTP draft length

Llama AIO drafts 2 tokens for an MTP head that is part of the model's own architecture, whether it is built in or in a separate `mtp-*.gguf`, and 4 for a separately trained Gemma 4 assistant. Unsloth [recommends starting at 2](https://unsloth.ai/docs/models/mtp) and found 3 and 4 slower for Qwen4. The best value depends on the hardware, so compare 1 to 4 on yours.

## Draft batch size

[Added October 14, 2026](https://github.com/ggml-org/llama.cpp/pull/30459). This sets the draft context's physical batch size separately from the main model. It applies to neural drafting (MTP or DFlash), including stacked N-gram modes, and is omitted when no neural drafter is active.

`0` inherits the main physical batch size. A smaller explicit value can reduce draft scratch-memory use, with a possible speed tradeoff. The main batch size is unchanged. The memory estimate does not assume an exact reduction in draft compute buffers from this knob; benchmark the model/backend before relying on the saving.

## Prompt-cache RAM and separate devices

Advanced settings expose three capability-checked controls:

- **Prompt cache RAM (MiB)** (`--cache-ram`): blank inherits llama.cpp's default;
  `0` disables the RAM prompt cache; `-1` allows unlimited growth. The cache grows
  on demand, separately from the live model/KV estimate; the limit is not a RAM
  reservation. This setting does not change the model's context window.
- **Projector device** (`--mmproj-device`): Auto follows the target device
  selection. Choose a detected llama.cpp GPU ID to keep the projector on a
  different GPU. The existing Projector RAM mode takes precedence.
- **Draft device** (`--spec-draft-device`): Auto follows the main model's devices;
  select one GPU or CPU for a separate MTP/DFlash draft. Embedded MTP heads
  remain attached to the target model and cannot be moved by this selector.

The **Projector** and **Drafting** rows of the Model card set the same options.
**Auto** is marked together with the GPUs it currently uses, so a draft that
follows a split model marks every card. With three or more GPUs, the cards fold
into a menu. **RAM** sets `--no-mmproj-offload` for the projector and the CPU
device for a draft. **Off** keeps the drafting method, draft model and placement
for the next time you turn it on. Embedded MTP and n-gram drafting only have
**Off** and **On**. Builds that do not advertise a device flag offer **GPU** and
**RAM**; there, a draft goes to RAM with 0 draft GPU layers.

The active executable's help must advertise each flag. Older binaries keep
saved choices but omit unsupported overrides. CPU builds ignore saved GPU
placement, and remote servers manage their own load settings. Saved GPU IDs
that are no longer present cause a useful launch error rather than silently
placing the model on another GPU. Device selection changes the corresponding
memory bars and requires a server reload.
