#!/usr/bin/env python3
"""Optional network check: pip install jinja2; compile core, then run this script.

Renders every advertised mode against pinned author templates, including tool
history. This checks prompt construction, not inference quality or GPU support.
Use --cache DIR to reuse downloaded HF files (ID directories use __ for /).
"""
import argparse
import copy
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import struct
import urllib.request

from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment


class Generation(Extension):
    """HF's generation tag marks assistant spans; rendering is unchanged."""
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return nodes.Scope(parser.parse_statements(["name:endgeneration"], drop_needle=True))


def reject(message):
    raise ValueError(message)


def gguf_template(url):
    """Read metadata only; close after 32 MiB even if Range is ignored."""
    request = urllib.request.Request(url, headers={"Range": "bytes=0-33554431"})
    with urllib.request.urlopen(request, timeout=45) as response:
        data = response.read(33554432)
    offset = 0

    def take(fmt):
        nonlocal offset
        value = struct.unpack_from("<" + fmt, data, offset)[0]
        offset += struct.calcsize("<" + fmt)
        return value

    def string():
        nonlocal offset
        size = take("Q")
        if offset + size > len(data):
            raise ValueError("GGUF metadata exceeds the bounded prefix")
        value = data[offset:offset + size]
        offset += size
        return value.decode()

    def value(kind):
        if kind == 8:
            return string()
        if kind == 9:
            item, count = take("I"), take("Q")
            for _ in range(count):
                value(item)
            return None
        return take({0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
                     7: "?", 10: "Q", 11: "q", 12: "d"}[kind])

    assert take("I") == 0x46554747
    assert take("I") in [2, 3]
    take("Q")  # tensor count
    for _ in range(take("Q")):
        key = string()
        result = value(take("I"))
        if key == "tokenizer.chat_template":
            return result
    raise ValueError("No tokenizer.chat_template in GGUF metadata")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("/tmp/llama-aio-model-templates"))
    parser.add_argument("--only", default="", help="check only sources whose ID contains this text")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    sources = json.loads((root / "scripts/model-profile-sources.json").read_text())
    sources = [source for source in sources if args.only.lower() in source["id"].lower()]
    assert sources, f"no source matches {args.only}"
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                       extensions=[Generation, "jinja2.ext.loopcontrols"])
    env.globals.update(raise_exception=reject, strftime_now=lambda fmt: datetime.datetime(2026, 10, 24).strftime(fmt))
    env.filters["tojson"] = lambda value, **kw: json.dumps(value, **{"ensure_ascii": False, **kw})
    tool = {"type": "function", "function": {"name": "read_file", "description": "Read a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
    plain = [{"role": "user", "content": "Read README.md."}]
    history = plain + [{"role": "assistant", "content": "", "reasoning_content": "I need the file.",
        "tool_calls": [{"id": "call00001", "type": "function", "function": {
            "name": "read_file", "arguments": {"path": "README.md"}}}]},
        {"role": "tool", "name": "read_file", "tool_call_id": "call00001", "content": "Example project."},
        {"role": "user", "content": "Summarize it."}]
    count = 0
    for source in sources:
        folder = args.cache / source["id"].replace("/", "__") / source["revision"]
        folder.mkdir(parents=True, exist_ok=True)

        def fetch(name, optional=False):
            target = folder / name
            if target.exists():
                return target.read_text()
            url = f'https://huggingface.co/{source["id"]}/raw/{source["revision"]}/{name}'
            try:
                with urllib.request.urlopen(url, timeout=45) as response:
                    value = response.read().decode()
            except urllib.error.HTTPError as error:
                if optional and error.code == 404:
                    return None
                raise
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(value)
            return value

        tokenizer = {}
        encoder = None
        if "gguf" in source:
            cached = folder / "extracted-chat-template.jinja"
            if not cached.exists():
                url = f'https://huggingface.co/{source["id"]}/resolve/{source["revision"]}/{source["gguf"]}'
                cached.write_text(gguf_template(url))
            template = cached.read_text()
        elif "encoder" in source:
            # Optional, pinned author reference encoder (reviewed stdlib-only
            # source); this check is intentionally outside the default test run.
            template = fetch(source["encoder"])
            namespace = {"__name__": "author_reference_encoder"}
            exec(compile(template, source["encoder"], "exec"), namespace)
            encoder = namespace["encode_messages"]
        else:
            tokenizer = json.loads(fetch("tokenizer_config.json"))
            # `template`: a repository that keeps its Jinja template in a subfolder.
            template = fetch(source["template"]) if "template" in source else (
                fetch("chat_template.jinja", optional=True) or tokenizer["chat_template"])
            if isinstance(template, list):
                template = next(item["template"] for item in template if item["name"] == "default")
        compiled = env.from_string(template) if encoder is None else None
        code = "console.log(JSON.stringify(require('./packages/core/out/modelModes.js').resolveModelModes(undefined, process.argv[1])))"
        profile = json.loads(subprocess.check_output(["node", "-e", code, source["id"]], cwd=root))
        outputs = {}
        for mode, params in profile["modes"].items():
            # `noTools`: the author template has no tool role (Gemma 3); llama.cpp
            # falls back to its generic tool format, so only the plain prompt is ours.
            fixtures = [("plain", plain)] + ([] if source.get("noTools") else [("tools", history)])
            for fixture, messages in fixtures:
                if fixture == "tools" and source.get("assistantAfterTools"):
                    # Strict user/assistant alternation (llama.cpp PR #35025's
                    # NemoChonk v15 template): a user turn may not follow tool
                    # results directly, so the assistant answers in between.
                    messages = messages[:-1] + [{"role": "assistant", "content": "It is an example."}] + messages[-1:]
                if source.get("stringArguments"):
                    # OpenAI wire format: llama.cpp passes JSON-string arguments
                    # to templates that concatenate them (DeepSeek V3.1 / R1).
                    messages = copy.deepcopy(messages)
                    for message in messages:
                        for call in message.get("tool_calls", []):
                            call["function"]["arguments"] = json.dumps(call["function"]["arguments"])
                context = {key: (value.get("content", "") if isinstance(value, dict) else value)
                           for key, value in tokenizer.items() if key.endswith("_token")}
                context.update(messages=messages, add_generation_prompt=True)
                if not source.get("noTools"):
                    context.update(tools=[tool])
                context.update(params.get("chat_template_kwargs", {}))
                if encoder:
                    conversation = copy.deepcopy(messages)
                    conversation.insert(0, {"role": "system", "content": "", "tools": [tool]})
                    for message in conversation:
                        for call in message.get("tool_calls", []):
                            call["function"]["arguments"] = json.dumps(call["function"]["arguments"])
                    kwargs = dict(params.get("chat_template_kwargs", {}))
                    if "enable_thinking" in kwargs:
                        kwargs["thinking_mode"] = "thinking" if kwargs.pop("enable_thinking") else "chat"
                    rendered = encoder(conversation, **kwargs)
                else:
                    rendered = compiled.render(**context)
                assert rendered.strip(), (source["id"], mode, fixture)
                if fixture == "tools":
                    assert "read_file" in rendered and "Example project." in rendered
                outputs[mode, fixture] = rendered
                count += 1
        # Sampler-only presets can share a prompt. Distinct template controls
        # must actually change the prompt, otherwise the picker has no effect.
        modes = list(profile["modes"].items())
        for index, (left, lp) in enumerate(modes):
            for right, rp in modes[index + 1:]:
                if lp.get("chat_template_kwargs") != rp.get("chat_template_kwargs"):
                    assert any(outputs[left, fixture] != outputs[right, fixture] for fixture, _ in fixtures), (source["id"], left, right)
        # llama-server merges --chat-template-kwargs (and --reasoning-effort)
        # defaults under each request's kwargs. A mode must set every control
        # another mode sets, or a server default for that control changes it.
        if not encoder:
            for mode, params in modes:
                own = params.get("chat_template_kwargs", {})
                for other, other_params in modes:
                    default = other_params.get("chat_template_kwargs", {})
                    if other == mode or not set(default) - set(own):
                        continue
                    merged = {key: (value.get("content", "") if isinstance(value, dict) else value)
                              for key, value in tokenizer.items() if key.endswith("_token")}
                    merged.update(messages=plain, add_generation_prompt=True, **{**default, **own})
                    if not source.get("noTools"):
                        merged["tools"] = [tool]
                    assert compiled.render(**merged) == outputs[mode, "plain"], (
                        source["id"], mode, f"changes under a server default of {other}'s {sorted(set(default) - set(own))}")
        # Semantic markers per mode (plain chat, generation prompt included):
        # the prompt must say what the preset claims, not merely differ.
        # Expectations are written per pinned source, independently of the
        # profile: they must name exactly the modes the profile advertises.
        if "expect" in source:
            assert set(source["expect"]) == set(profile["modes"]), (source["id"], sorted(source["expect"]), sorted(profile["modes"]))
        for mode, expected in source.get("expect", {}).items():
            rendered = outputs[mode, "plain"]
            if "endsWith" in expected:
                assert rendered.rstrip().endswith(expected["endsWith"]), (source["id"], mode, rendered[-160:])
            for marker in expected.get("contains", []):
                assert marker in rendered, (source["id"], mode, marker, rendered[-160:])
            for marker in expected.get("excludes", []):
                assert marker not in rendered, (source["id"], mode, marker, rendered[-160:])
        if source["id"] in ("Nanbeige/Nanbeige4.3-33B", "Nanbeige/Nanbeige4.3-3B", "Nanbeige/Nanbeige4.3-3B-GGUF"):
            assert "I need the file." in outputs["Think (Agent)", "tools"]
            assert "I need the file." not in outputs["Think (Chat)", "tools"]
            assert "I need the file." not in outputs["No Think", "tools"]
            for mode in profile["modes"]:
                assert "<function=read_file>" in outputs[mode, "tools"]
                assert "<parameter=path>" in outputs[mode, "tools"]
                assert "<tool_response>" in outputs[mode, "tools"]
                assert outputs[mode, "plain"].rstrip().endswith("</think>" if mode == "No Think" else "<think>")
        if source["id"] in ("Colby/apertus-v1.5-8b-text-Q4_K_M-GGUF", "katya228/Apertus-v1.5-70B-text-GGUF"):
            # Public text-only GGUFs embed llama.cpp's swiss-ai-Apertus-v1.5 template;
            # the author's repository is gated.
            for fixture in ("plain", "tools"):
                assert "Deliberation: enabled" in outputs["Think", fixture]
                assert "Deliberation: disabled" in outputs["No Think", fixture]
        if source["id"] == "LiquidAI/LFM3-1.7B":
            for mode in profile["modes"]:
                assert "I need the file." not in outputs[mode, "tools"]
                assert "<function=read_file>" in outputs[mode, "tools"]
                assert "<parameter=path>" in outputs[mode, "tools"]
                assert outputs[mode, "plain"].rstrip().endswith("<think></think>" if mode == "No Think" else "<think>")
            context.update(messages=history[:-1], **profile["modes"]["Think (General)"]["chat_template_kwargs"])
            assert "I need the file." in compiled.render(**context), "current tool-turn reasoning must survive"
        if "Qwen4-35B-A3B" in source["id"]:
            # llama-server merges a --reasoning-effort default under the request's
            # kwargs. Request kwargs win, so one default proves No Think's `off`
            # overrides it; dropping `off` must fail, or this guard proves nothing.
            no_think = profile["modes"]["No Think"]["chat_template_kwargs"]
            assert no_think.get("reasoning_effort") == "off", (source["id"], no_think)
            context.update(messages=plain, **{"reasoning_effort": "high", **no_think})
            assert compiled.render(**context).rstrip().endswith("<think></think>"), source["id"]
            without_off = {key: value for key, value in no_think.items() if key != "reasoning_effort"}
            context.update(messages=plain, **{"reasoning_effort": "high", **without_off})
            try:
                compiled.render(**context)
            except ValueError as error:
                assert "Conflicting thinking settings" in str(error), (source["id"], error)
            else:
                raise AssertionError(f"{source['id']}: No Think without `off` rendered under a merged default")
            for level in ["XHigh", "High", "Low"]:
                assert outputs[f"Think ({level})", "plain"].rstrip().endswith("<think>")
        if source["id"] == "unsloth/Inkling-2-Mini-GGUF":
            efforts = {"Max": "0.99", "High": "0.9", "Medium": "0.7", "Low": "0.2", "Minimal": "0.1"}
            for level, effort in efforts.items():
                mode = f"Think ({level})"
                assert f"Thinking effort level: {effort}<|end_message|>" in outputs[mode, "plain"]
                assert "<|content_thinking|>I need the file." in outputs[mode, "tools"]
                assert '<|content_invoke_tool_json|>{"name":"read_file","args":{"path":"README.md"}}' in outputs[mode, "tools"]
        if "NemoChonk" in source["id"]:
            # Mistral 5 has no generation prompt: the model opens its own [THINK].
            for mode in profile["modes"]:
                assert outputs[mode, "plain"].endswith("[INST]Read README.md.[/INST]"), (source["id"], mode)
                assert '[TOOL_CALLS]read_file[ARGS]{"path": "README.md"}' in outputs[mode, "tools"], (source["id"], mode)
                assert "[TOOL_RESULTS]Example project.[/TOOL_RESULTS]" in outputs[mode, "tools"], (source["id"], mode)
            # No off switch: the llama.cpp templates reject every other effort,
            # so Copilot's none / medium / xhigh are not offered as presets.
            for effort in ["none", "minimal", "medium", "xhigh"]:
                context.update(messages=plain, reasoning_effort=effort)
                try:
                    compiled.render(**context)
                except ValueError:
                    continue
                raise AssertionError(f"{source['id']}: reasoning_effort {effort} rendered")
            # The merged llama.cpp template replays earlier reasoning; PR #35025's
            # v15 template drops reasoning_content.
            retained = "[THINK]I need the file.[/THINK]" in outputs["Think (High)", "tools"]
            assert retained == (source["id"] != "Nu0p/NemoChonk-Nano-95B-A7B-Preview-GGUF"), (source["id"], retained)
        digest = hashlib.sha256(template.encode()).hexdigest()[:12]
        print(f'{source["id"]}@{source["revision"][:12]} template={digest}: {len(modes)} modes OK', flush=True)
    print(f"PASS: {count} template renders across {len(sources)} checkpoints")


if __name__ == "__main__":
    main()
