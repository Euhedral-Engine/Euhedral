"""The text payload of NVIDIA's Qwen4 MoE ModelOpt NVFP4 export."""

from __future__ import annotations

import json
from pathlib import Path
import math
import re
import struct

from euhedral_artifacts.edrl import fail, sha256
from euhedral_artifacts.qwen4_source import (
    CONTIGUOUS_LAYOUT, BankPlan, Plan, SourceCheckpoint, TensorPlan, build_metadata, expert_record, map_stem,
)

SOURCE_REVISION = "00b1f612ea8c24739c2fc38d010d92ce54349e22"
ARCHITECTURE = "qwen4_moe"
PLE_LAYOUT = "fp8-shared-scale-v1"
TOKENIZER_FILES = {
    "tiktoken.model": "tiktoken.model",
    "tokenizer.json": "tokenizer-compat/tokenizer.json",
    "tokenizer_config.json": "tokenizer_config.json",
    "chat_template.jinja": "tokenizer-compat/chat_template.jinja",
    "generation_config.json": "generation_config.json",
}
_PREFIX = "model.language_model.layers."
_EXPERT = re.compile(
    r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\."
    r"(gate|up|down)_proj\.(weight|weight_scale|weight_scale_2|input_scale)"
)
_PLE = re.compile(r"model\.language_model\.layers\.(\d+)\.ple\.ple_embedding\.(.+)")
_SHARD = re.compile(r"ngram_embedding\.shard_(\d+)\.weight")
_NGRAM_FIELDS = ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")


def tokenizer_assets(directory: Path) -> dict:
    """The official tokenizer input contract for the runtime tokenizer importer."""
    config = json.loads((directory / "tokenizer_config.json").read_bytes())
    generation = json.loads((directory / "generation_config.json").read_bytes())
    controls = {248044: "<|endoftext|>", 248045: "<|im_start|>", 248046: "<|im_end|>",
                248058: "<tool_call>", 248059: "</tool_call>", 248068: "<think>", 248069: "</think>"}
    for token, text in controls.items():
        if config["added_tokens_decoder"].get(str(token), {}).get("content") != text:
            fail(f"Qwen4 tokenizer control ID {token} must be {text}")
    if generation.get("eos_token_id") != [248046, 248044]:
        fail("Qwen4 generation stops must be 248046 and 248044")
    fallback = json.loads((directory / TOKENIZER_FILES["tokenizer.json"]).read_bytes())
    if fallback.get("model", {}).get("type") != "BPE" or fallback.get("normalizer") is not None:
        fail("Qwen4 compatibility tokenizer must be BPE without Unicode normalization")
    return {"protocol": "qwen4-tiktoken", "files": {
        name: sha256(directory / source) for name, source in TOKENIZER_FILES.items()
    },
            "controls": controls, "stop_ids": generation["eos_token_id"]}


def tokenizer_texts(directory: Path) -> tuple[str, str, str, str]:
    """The existing EDRL footer entries carrying the Qwen4 tokenizer data."""
    tokenizer, config, template = (
        (directory / TOKENIZER_FILES[name]).read_text(encoding="utf-8")
        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
    )
    generation = json.loads((directory / TOKENIZER_FILES["generation_config.json"]).read_bytes())
    special = {name: generation[name] for name in ("bos_token_id", "eos_token_id", "pad_token_id") if name in generation}
    return tokenizer, config, template, json.dumps(special, separators=(",", ":"))


def scale_bits(source: SourceCheckpoint, name: str, shape: tuple[int, ...]) -> int:
    tensor = source.tensors[name]
    if (tensor.dtype, tensor.shape) != ("F32", shape):
        fail(f"{name} must be F32 with shape {shape}, got {tensor.dtype} {tensor.shape}")
    data = source.view(name)
    value, = struct.unpack("<f", data)
    if not math.isfinite(value) or value <= 0:
        fail(f"{name} scale must be finite and positive, got {value}")
    return int.from_bytes(data, "little")


def expert_bank(
    source: SourceCheckpoint, layer: int, expert_count: int, hidden: int, intermediate: int,
) -> tuple[BankPlan, tuple[int, int]]:
    shapes = {"gate": (intermediate, hidden), "up": (intermediate, hidden), "down": (hidden, intermediate)}
    projections, size = expert_record({"gate_up": (2 * intermediate, hidden), "down": shapes["down"]})
    bank_name = f"text/layers/{layer}/moe/experts"
    prefix = f"{_PREFIX}{layer}.mlp.experts"
    experts = []
    layer_input = None
    for expert in range(expert_count):
        items = {}
        globals_ = {}
        inputs = {}
        for projection, (rows, width) in shapes.items():
            name = f"{prefix}.{expert}.{projection}_proj"
            packed = f"{name}.weight"
            scales = f"{name}.weight_scale"
            global_ = f"{name}.weight_scale_2"
            input_ = f"{name}.input_scale"
            for part, dtype, shape in [(packed, "U8", (rows, width // 2)),
                                       (scales, "F8_E4M3", (rows, width // 16))]:
                tensor = source.tensors[part]
                if (tensor.dtype, tensor.shape) != (dtype, shape):
                    fail(f"{part} must be {dtype} {shape}, got {tensor.dtype} {tensor.shape}")
            globals_[projection] = scale_bits(source, global_, ())
            inputs[projection] = scale_bits(source, input_, ())
            items[projection] = {"packed": packed, "scale": scales, "scale_2": global_}
        for field, values in [("weight_scale_2", globals_), ("input_scale", inputs)]:
            if values["gate"] != values["up"]:
                fail(f"{prefix}.{expert}: gate/up {field} differs bitwise")
        pair = (inputs["gate"], inputs["down"])
        if layer_input is not None and layer_input != pair:
            fail(f"{prefix}.{expert}: gate/up or down input_scale differs from the first expert")
        layer_input = pair
        experts.append(items)
    if layer_input is None:
        fail(f"{bank_name} has no experts")
    return BankPlan(bank_name, "routed-expert", layer, expert_count, projections, size, {},
                    separate_experts=experts), layer_input


def _validate_recipe(source: SourceCheckpoint, layers: int, ple_layer: int) -> None:
    metadata = json.loads((source.directory / "hf_quant_config.json").read_bytes())
    recipe = metadata.get("quantization", {})
    expected = {
        f"{_PREFIX}{layer}.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16}
        for layer in range(layers)
    }
    expected[f"{_PREFIX}{ple_layer}.ple.ple_embedding.ngram_embedding"] = {"quant_algo": "FP8"}
    if (source.config["quantization_config"].get("quant_method") != "modelopt"
            or recipe.get("quant_algo") != "MIXED_PRECISION"
            or recipe.get("kv_cache_quant_algo") is not None
            or recipe.get("quantized_layers") != expected):
        fail("Qwen4 requires the ModelOpt NVFP4 expert and FP8 PLE export recipe")


def _fixed_shapes(text: dict, ple_layer: int) -> dict[str, tuple[int, ...]]:
    hidden = text["hidden_size"]
    width = hidden * text["hc_count"]
    rank = text["hc_lowrank"]
    shared = text["shared_expert_intermediate_size"]
    mix = {"hc_norm": (width,), "input_mix_down": (rank, width), "input_mix_up": (width, rank)}
    shapes = {"text/token_embedding": (text["vocab_size"], hidden),
              "text/output_head": (text["vocab_size"], hidden)}
    shapes.update({f"text/hyper_connection_mixer/{key}": shape for key, shape in mix.items()})
    for layer, kind in enumerate(text["layer_types"]):
        prefix = f"text/layers/{layer}"
        objects = {f"{site}/{name}": shape for site in ("attn_hc", "mlp_hc")
                   for name, shape in {**mix, "block_inject": (text["hc_count"], width)}.items()}
        objects.update({"moe/router": (text["num_experts"], hidden),
                        "moe/shared_expert/gate_proj": (shared, hidden), "moe/shared_expert/up_proj": (shared, hidden),
                        "moe/shared_expert/down_proj": (hidden, shared), "moe/shared_expert_gate": (1, hidden)})
        if kind == "linear_attention":
            heads = text["linear_num_value_heads"]
            dim = text["linear_value_head_dim"]
            values = heads * dim
            qkv = 2 * text["linear_num_key_heads"] * text["linear_key_head_dim"] + values
            gdn = {"a_log": (heads,), "dt_bias": (heads,), "norm": (dim,),
                   "conv1d": (qkv, 1, text["linear_conv_kernel_dim"]),
                   "in_proj_a": (heads, hidden), "in_proj_b": (heads, hidden),
                   "in_proj_qkv": (qkv, hidden), "in_proj_z": (values, hidden), "out_proj": (hidden, values)}
            objects.update({f"gdn/{name}": shape for name, shape in gdn.items()})
        elif kind == "full_attention":
            dim = text["head_dim"]
            index_dim = text["indexer_head_dim"]
            queries = text["num_attention_heads"] * dim
            keys = text["num_key_value_heads"] * dim
            index_rows = (text["indexer_n_heads"] + text["indexer_kv_heads"]) * index_dim
            attention = {"q_proj": (2 * queries, hidden), "k_proj": (keys, hidden), "v_proj": (keys, hidden),
                         "o_proj": (hidden, queries), "q_norm": (dim,), "k_norm": (dim,),
                         "indexer/index_qk_proj": (index_rows, hidden),
                         "indexer/q_layernorm": (index_dim,), "indexer/k_layernorm": (index_dim,)}
            objects.update({f"attention/{name}": shape for name, shape in attention.items()})
        else:
            fail(f"unsupported Qwen4 layer {layer} type {kind}")
        if layer == ple_layer:
            objects.update({"ple/key_proj": (width, hidden), "ple/value_proj": (hidden, hidden),
                            "ple/conv1d": (width, 1, text["ple_conv_kernel_size"]),
                            "ple/norm_conv": (width,), "ple/norm_key": (width,), "ple/norm_query": (width,)})
        shapes.update({f"{prefix}/{name}": shape for name, shape in objects.items()})
    return shapes


def build_moe_plan(source: SourceCheckpoint) -> Plan:
    config = source.config
    text = config["text_config"]
    if (config.get("model_type") != ARCHITECTURE or text.get("model_type") != "qwen4_moe_text"
            or config.get("architectures") != ["Qwen4MoeForConditionalGeneration"]):
        fail("source is not a Qwen4MoeForConditionalGeneration checkpoint")
    if len(text["ple_layer_ids"]) != 1:
        fail("Qwen4 text export requires one shared-scale PLE layer")
    layer_count, expert_count = text["num_hidden_layers"], text["num_experts"]
    ple_layer = text["ple_layer_ids"][0] - 1
    if not (0 <= ple_layer < layer_count and 0 < expert_count):
        fail(f"invalid PLE layer {ple_layer} or expert count {expert_count}")
    if len(text["layer_types"]) != layer_count:
        fail("Qwen4 layer types must describe every text layer")
    _validate_recipe(source, layer_count, ple_layer)
    expert_entries = set()
    tensors = {}
    ngram_tables = {}
    shard_shapes = {}
    ple_scale = None
    for name, tensor in source.tensors.items():
        if name.startswith(("mtp.", "model.visual.")):
            continue
        expert = _EXPERT.fullmatch(name)
        if expert:
            layer, slot, projection, part = expert.groups()
            expert_entries.add((int(layer), int(slot), projection, part))
            continue
        ple = _PLE.fullmatch(name)
        if ple:
            layer, local = ple.groups()
            if int(layer) != ple_layer:
                fail(f"{name} is outside the configured PLE layer {ple_layer}")
            if local in _NGRAM_FIELDS:
                if tensor.dtype != "I64" or len(tensor.shape) != 1:
                    fail(f"{name} must be rank-one I64")
                ngram_tables[local] = list(struct.unpack(f"<{tensor.shape[0]}q", source.view(name)))
                continue
            if local == "ngram_embedding.weight_scale":
                ple_scale = scale_bits(source, name, (1,))
                continue
            shard = _SHARD.fullmatch(local)
            if shard and tensor.dtype == "F8_E4M3" and len(tensor.shape) == 2:
                index = int(shard[1])
                if index in shard_shapes:
                    fail(f"duplicate numeric PLE shard {index}")
                shard_shapes[index] = tensor.shape
                target = f"text/layers/{ple_layer}/ple/ngram/shard_{index:03d}"
                tensors[target] = TensorPlan(target, "ngram", "direct", tensor.shape, "F8_E4M3", "FP8_E4M3",
                                             PLE_LAYOUT, tensor.size, {"raw": name})
                continue
            fail(f"unrecognized Qwen4 PLE tensor {name} ({tensor.dtype}, {tensor.shape})")
        item = map_stem(name, False) or map_stem(name.removesuffix(".weight"), False)
        if item is None or item.kind != "direct" or tensor.dtype != "BF16" or item.layer >= layer_count:
            fail(f"unrecognized Qwen4 fixed text tensor {name} ({tensor.dtype}, {tensor.shape})")
        if item.name in tensors:
            fail(f"duplicate Qwen4 fixed text object {item.name}")
        tensors[item.name] = TensorPlan(item.name, item.group, "direct", tensor.shape, "BF16", "BF16",
                                         CONTIGUOUS_LAYOUT, tensor.size, {"raw": name})
    fixed = {name: tensor.shape for name, tensor in tensors.items() if tensor.group != "ngram"}
    wanted = _fixed_shapes(text, ple_layer)
    if fixed.keys() != wanted.keys():
        fail(f"incomplete fixed inventory: missing {min(wanted.keys() - fixed.keys(), default=None)}, "
             f"unexpected {min(fixed.keys() - wanted.keys(), default=None)}")
    for name, shape in wanted.items():
        if fixed[name] != shape:
            fail(f"{name} must have shape {shape}, got {fixed[name]}")
    expected = {(layer, expert, projection, part)
                for layer in range(layer_count) for expert in range(expert_count)
                for projection in ("gate", "up", "down")
                for part in ("weight", "weight_scale", "weight_scale_2", "input_scale")}
    if expert_entries != expected:
        fail(f"incomplete expert inventory: missing {min(expected - expert_entries, default=None)}, "
             f"unexpected {min(expert_entries - expected, default=None)}")
    if ple_scale is None or set(ngram_tables) != set(_NGRAM_FIELDS):
        fail("Qwen4 PLE is missing its shared scale or n-gram metadata")
    if shard_shapes.keys() != set(range(text["split_ngram_parts"])) or len(set(shard_shapes.values())) != 1:
        fail("Qwen4 PLE shards must be consecutive and equally sized")
    rows, width = shard_shapes[0]
    heads = (text["ngram_size"] - 1) * text["heads_per_ngram"]
    if width * heads != text["hidden_size"]:
        fail(f"Qwen4 PLE shard width {width} does not match {heads} heads and text hidden size")
    offsets = ngram_tables["ngram_heads_offsets"]
    sizes = ngram_tables["ngram_heads_vocab_sizes"]
    if len(offsets) != heads or len(sizes) != heads or len(ngram_tables["layer_multipliers"]) != text["ngram_size"]:
        fail("Qwen4 n-gram metadata does not match the number of heads and n-gram sizes")
    end = 0
    for offset, size in zip(offsets, sizes, strict=True):
        if offset != end or size <= 0:
            fail(f"invalid Qwen4 n-gram head range {offset} + {size}, expected start {end}")
        end += size
    if end > rows * len(shard_shapes):
        fail(f"Qwen4 n-gram heads address {end} rows outside the {rows * len(shard_shapes)} stored rows")
    banks, activation = [], []
    for layer in range(layer_count):
        bank, pair = expert_bank(source, layer, expert_count, text["hidden_size"], text["moe_intermediate_size"])
        banks.append(bank)
        activation.extend(pair)
    metadata = build_metadata(config, ngram_tables, [ple_layer], rows)
    metadata.update(architecture=ARCHITECTURE)
    metadata.update({"source.revision": SOURCE_REVISION, "moe.activation_scale_bits": activation,
                     "ple.fp8_scale_bits": ple_scale})
    return Plan(metadata, sorted(tensors.values(), key=lambda tensor: tensor.name), banks)
