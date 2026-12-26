"""Tests for the Flash-Next converter on a miniature checkpoint with the real tensor names and layouts."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from euhedral_artifacts import qwen4_edrl as edrl  # noqa: E402
from euhedral_artifacts import tokenizer_section  # noqa: E402
from euhedral_artifacts.nvfp4 import nvfp4_offsets  # noqa: E402
from euhedral_artifacts.qwen4_source import SourceCheckpoint, build_plan  # noqa: E402

HIDDEN, HEADS, KV_HEADS, HEAD_DIM = 256, 4, 2, 64
GDN_KEY_HEADS, GDN_VALUE_HEADS, GDN_DIM = 2, 4, 64
EXPERTS, MOE, LAYERS, HC, LOWRANK = 8, 128, 4, 2, 32
NGRAM_K, NGRAM_SHARDS, NGRAM_ROWS = 32, 4, 11


def write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    header, offset = {}, 0
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        for _, _, data in tensors.values():
            handle.write(data)


class Maker:
    def __init__(self, seed: int = 7) -> None:
        self.rng = np.random.default_rng(seed)
        self.tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}

    def bf16(self, name: str, *shape: int) -> None:
        words = self.rng.integers(0x3C00, 0x4000, size=shape, dtype=np.uint16)
        self.tensors[name] = ("BF16", shape, words.astype("<u2").tobytes())

    def quant(self, stem: str, rows: int, k: int, experts: int | None = None, dotted: bool = True) -> None:
        lead = (experts,) if experts else ()
        packed = self.rng.integers(0, 256, size=lead + (rows, k // 2), dtype=np.uint8)
        scales = self.rng.integers(0, 0x7F, size=lead + (rows, k // 16), dtype=np.uint8)
        global_scale = self.rng.random(size=(experts or 1,)).astype("<f4") + 0.01
        sep = ".weight_" if dotted else "_"
        self.tensors[stem + sep + "packed"] = ("U8", packed.shape, packed.tobytes())
        self.tensors[stem + sep + "scale"] = ("F8_E4M3", scales.shape, scales.tobytes())
        self.tensors[stem + sep + "scale_2"] = ("F32", global_scale.shape, global_scale.tobytes())

    def i64(self, name: str, values: list[int]) -> None:
        self.tensors[name] = ("I64", (len(values),), struct.pack(f"<{len(values)}q", *values))


def config() -> dict:
    types = ["linear_attention", "linear_attention", "full_attention", "linear_attention"]
    return {
        "architectures": ["Qwen4ExpForConditionalGeneration"], "model_type": "qwen4_exp",
        "image_token_id": 9, "video_token_id": 10, "vision_start_token_id": 11, "vision_end_token_id": 12,
        "text_config": {
            "full_attention_interval": 4, "hc_count": HC, "hc_lowrank": LOWRANK, "head_dim": HEAD_DIM,
            "heads_per_ngram": 1, "hidden_act": "silu", "hidden_size": HIDDEN, "indexer_budget": 16,
            "indexer_compress_ratio": 4, "indexer_head_dim": 64, "indexer_kv_heads": 1, "indexer_n_heads": 2,
            "layer_types": types, "linear_conv_kernel_dim": 4, "linear_key_head_dim": GDN_DIM,
            "linear_num_key_heads": GDN_KEY_HEADS, "linear_num_value_heads": GDN_VALUE_HEADS,
            "linear_value_head_dim": GDN_DIM, "make_ngram_vocab_size_divisible_by": 4, "mamba_ssm_dtype": "float32",
            "max_position_embeddings": 4096, "moe_intermediate_size": MOE,
            "mtp": {"hybrid": True, "layer_types": ["full_attention"], "mtp_use_hidden_state_from_layer": None,
                    "num_hidden_layers": 1, "rope_theta": 10000000},
            "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": False, "ngram_size": 3,
            "ngram_vocab_size_base": 40, "num_attention_heads": HEADS, "num_experts": EXPERTS,
            "num_experts_per_tok": 2, "num_hidden_layers": LAYERS, "num_key_value_heads": KV_HEADS,
            "output_gate_type": "sigmoid", "partial_rotary_factor": 0.25, "ple_conv_kernel_size": 4,
            "ple_embed_dim": HIDDEN, "ple_layer_ids": [2],
            "rms_norm_eps": 1e-6, "rope_parameters": {"mrope_interleaved": True, "mrope_section": [3, 3, 2],
                                                      "partial_rotary_factor": 0.25, "rope_theta": 10000000,
                                                      "rope_type": "default"},
            "shared_expert_intermediate_size": MOE, "split_ngram_parts": NGRAM_SHARDS, "tie_word_embeddings": False,
            "vocab_size": 64, "bos_token_id": 1, "eos_token_id": 2,
        },
        "vision_config": {"deepstack_visual_indexes": [], "depth": 1, "hidden_act": "gelu_pytorch_tanh",
                          "hidden_size": 32, "in_channels": 3, "intermediate_size": 64, "num_heads": 2,
                          "num_position_embeddings": 16, "out_hidden_size": HIDDEN, "patch_size": 4,
                          "spatial_merge_size": 2, "temporal_patch_size": 2},
    }


def moe_layer(m: Maker, prefix: str, experts_name: str) -> None:
    m.bf16(f"{prefix}.mlp.gate.weight", EXPERTS, HIDDEN)
    m.quant(f"{prefix}.mlp.experts.gate_up_proj", 2 * MOE, HIDDEN, EXPERTS, dotted=False)
    m.quant(f"{prefix}.mlp.experts.down_proj", HIDDEN, MOE, EXPERTS, dotted=False)
    m.quant(f"{prefix}.mlp.shared_expert.gate_proj", MOE, HIDDEN)
    m.quant(f"{prefix}.mlp.shared_expert.up_proj", MOE, HIDDEN)
    m.quant(f"{prefix}.mlp.shared_expert.down_proj", HIDDEN, MOE)
    m.bf16(f"{prefix}.mlp.shared_expert_gate.weight", 1, HIDDEN)


def hyper(m: Maker, prefix: str, inject: bool = True) -> None:
    width = HC * HIDDEN
    m.bf16(f"{prefix}.hc_norm.weight", width)
    m.bf16(f"{prefix}.input_mix_weight_down.weight", LOWRANK, width)
    m.bf16(f"{prefix}.input_mix_weight_up.weight", width, LOWRANK)
    if inject:
        m.bf16(f"{prefix}.block_inject_weight.weight", HC, width)


def attention(m: Maker, prefix: str) -> None:
    m.quant(f"{prefix}.self_attn.q_proj", HEADS * HEAD_DIM * 2, HIDDEN)
    m.quant(f"{prefix}.self_attn.k_proj", KV_HEADS * HEAD_DIM, HIDDEN)
    m.quant(f"{prefix}.self_attn.v_proj", KV_HEADS * HEAD_DIM, HIDDEN)
    m.quant(f"{prefix}.self_attn.o_proj", HIDDEN, HEADS * HEAD_DIM)
    m.bf16(f"{prefix}.self_attn.q_norm.weight", HEAD_DIM)
    m.bf16(f"{prefix}.self_attn.k_norm.weight", HEAD_DIM)
    m.bf16(f"{prefix}.self_attn.indexer.index_qk_proj.weight", 3 * 64, HIDDEN)
    m.bf16(f"{prefix}.self_attn.indexer.q_layernorm.weight", 64)
    m.bf16(f"{prefix}.self_attn.indexer.k_layernorm.weight", 64)


def make_checkpoint(directory: Path, seed: int = 7) -> None:
    m = Maker(seed)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config()))
    (directory / "tokenizer.json").write_text("{}")
    (directory / "tokenizer_config.json").write_text("{}")
    (directory / "chat_template.jinja").write_text("template")
    (directory / "generation_config.json").write_text(json.dumps({"eos_token_id": [2], "top_k": 20}))
    m.bf16("lm_head.weight", 64, HIDDEN)
    m.bf16("model.language_model.embed_tokens.weight", 64, HIDDEN)
    hyper(m, "model.language_model.hyper_connection_mixer", inject=False)
    qkv = 2 * GDN_KEY_HEADS * GDN_DIM + GDN_VALUE_HEADS * GDN_DIM
    for layer in range(LAYERS):
        prefix = f"model.language_model.layers.{layer}"
        hyper(m, f"{prefix}.attn_hyper_connection")
        hyper(m, f"{prefix}.mlp_hyper_connection")
        if layer == 2:
            attention(m, prefix)
        else:
            m.bf16(f"{prefix}.linear_attn.A_log", GDN_VALUE_HEADS)
            m.bf16(f"{prefix}.linear_attn.dt_bias", GDN_VALUE_HEADS)
            m.bf16(f"{prefix}.linear_attn.conv1d.weight", qkv, 1, 4)
            m.bf16(f"{prefix}.linear_attn.in_proj_a.weight", GDN_VALUE_HEADS, HIDDEN)
            m.bf16(f"{prefix}.linear_attn.in_proj_b.weight", GDN_VALUE_HEADS, HIDDEN)
            m.quant(f"{prefix}.linear_attn.in_proj_qkv", qkv, HIDDEN)
            m.quant(f"{prefix}.linear_attn.in_proj_z", GDN_VALUE_HEADS * GDN_DIM, HIDDEN)
            m.quant(f"{prefix}.linear_attn.out_proj", HIDDEN, GDN_VALUE_HEADS * GDN_DIM)
            m.bf16(f"{prefix}.linear_attn.norm.weight", GDN_DIM)
        moe_layer(m, prefix, "experts")
    ple = "model.language_model.layers.1.ple"
    m.quant(f"{ple}.key_proj", HC * HIDDEN, HIDDEN)
    m.quant(f"{ple}.value_proj", HIDDEN, HIDDEN)
    m.bf16(f"{ple}.conv1d.weight", HC * HIDDEN, 1, 4)
    for norm in ("norm_conv", "norm_key", "norm_query"):
        m.bf16(f"{ple}.{norm}.weight", HC * HIDDEN)
    m.i64(f"{ple}.ple_embedding.layer_multipliers", [10**13 + 1, 10**13 + 2, 10**13 + 3])
    m.i64(f"{ple}.ple_embedding.ngram_heads_offsets", [0, 41])
    m.i64(f"{ple}.ple_embedding.ngram_heads_vocab_sizes", [41, 43])
    for shard in range(NGRAM_SHARDS):
        m.quant(f"{ple}.ple_embedding.ngram_embedding.shard_{shard}", NGRAM_ROWS, NGRAM_K, dotted=False)
        # n-gram shards use the dotted ".weight_*" suffix in the real checkpoint
        for part in ("packed", "scale", "scale_2"):
            m.tensors[f"{ple}.ple_embedding.ngram_embedding.shard_{shard}.weight_{part}"] = m.tensors.pop(
                f"{ple}.ple_embedding.ngram_embedding.shard_{shard}_{part}")
    m.quant("mtp.fc_embedding", HIDDEN, HIDDEN)
    m.quant("mtp.fc_hidden", HIDDEN, HIDDEN)
    m.bf16("mtp.pre_fc_norm_embedding.weight", HIDDEN)
    m.bf16("mtp.pre_fc_norm_hidden.weight", HC * HIDDEN)
    hyper(m, "mtp.hyper_connection_mixer", inject=False)
    hyper(m, "mtp.layers.0.attn_hyper_connection")
    hyper(m, "mtp.layers.0.mlp_hyper_connection")
    attention(m, "mtp.layers.0")
    moe_layer(m, "mtp.layers.0", "experts")
    m.bf16("model.visual.pos_embed.weight", 16, 32)
    m.bf16("model.visual.blocks.0.attn.qkv.bias", 96)
    names = sorted(m.tensors)
    half = len(names) // 2
    write_safetensors(directory / "model-00001-of-00002.safetensors", {n: m.tensors[n] for n in names[:half]})
    write_safetensors(directory / "model-00002-of-00002.safetensors", {n: m.tensors[n] for n in names[half:]})


class FlashNextConverterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.checkpoint = self.root / "checkpoint"
        make_checkpoint(self.checkpoint)
        self.quiet = lambda message: None

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def convert(self, name: str = "model.edrl", jobs: int = 1) -> Path:
        output = self.root / name
        edrl.convert(self.checkpoint, output, jobs=jobs, log=self.quiet)
        return output

    def test_plan_classifies_every_tensor(self) -> None:
        source = SourceCheckpoint(self.checkpoint)
        plan = build_plan(source)
        groups = {t.group for t in plan.tensors}
        self.assertTrue({"gdn", "qsa", "router", "hyper-connection", "ngram", "mtp", "vision", "token-embedding",
                         "output-head", "shared-expert", "norm-small-state", "fixed-text"} <= groups)
        self.assertEqual(len(plan.banks), LAYERS + 1)
        self.assertEqual(plan.metadata["ple.layers"], [1])
        self.assertEqual(plan.metadata["ngram.heads_offsets"], [0, 41])
        source.close()

    def test_conversion_is_valid_and_matches_the_checkpoint(self) -> None:
        artifact = self.convert(jobs=2)
        result = edrl.verify(artifact, self.checkpoint, jobs=2, log=self.quiet)
        self.assertGreater(result["compared_bytes"], 0)
        manifest = json.loads(Path(f"{artifact}.manifest.json").read_text())
        self.assertEqual(manifest["expert_bank_count"], LAYERS + 1)
        self.assertEqual(manifest["expert_record_count"], (LAYERS + 1) * EXPERTS)
        self.assertEqual(manifest["artifact_bytes"], artifact.stat().st_size)
        self.assertEqual(len(manifest["sha256"]), 64)
        self.assertFalse(Path(f"{artifact}.partial").exists())
        self.assertEqual(tokenizer_section.encode(tokenizer_section.from_checkpoint(self.checkpoint)),
                         tokenizer_section.read(artifact), "the artifact carries the checkpoint's tokenizer")

    def test_expert_record_decodes_like_the_checkpoint(self) -> None:
        artifact = self.convert()
        parsed = edrl.read_artifact(artifact)
        bank = next(b for b in parsed["banks"] if b["name"] == "text/layers/3/moe/experts")
        source = SourceCheckpoint(self.checkpoint)
        packed = np.frombuffer(source.view("model.language_model.layers.3.mlp.experts.down_proj_packed"), np.uint8)
        scales = np.frombuffer(source.view("model.language_model.layers.3.mlp.experts.down_proj_scale"), np.uint8)
        global_scale = np.frombuffer(source.view("model.language_model.layers.3.mlp.experts.down_proj_scale_2"),
                                     "<f4")
        down = next(p for p in bank["projections"] if p["name"] == "down")
        rows, k = down["shape"]
        scale_offset, global_offset, size = nvfp4_offsets((rows, k))
        self.assertEqual(size, down["bytes"])
        with artifact.open("rb") as handle:
            for expert in (0, 5, EXPERTS - 1):
                offset, record_bytes, _ = bank["index"][expert]
                handle.seek(offset + down["offset"])
                blob = handle.read(size)
                self.assertEqual(blob[:rows * k // 2],
                                 packed.reshape(EXPERTS, -1)[expert].tobytes())
                self.assertEqual(blob[scale_offset:scale_offset + rows * k // 16],
                                 scales.reshape(EXPERTS, -1)[expert].tobytes())
                self.assertEqual(struct.unpack("<f", blob[global_offset:global_offset + 4])[0],
                                 float(global_scale[expert]))
                self.assertEqual(record_bytes, edrl.read_artifact(artifact)["banks"][0]["index"][0][1])
        source.close()

    def test_ngram_rows_are_self_contained(self) -> None:
        artifact = self.convert()
        parsed = edrl.read_artifact(artifact)
        shard = next(t for t in parsed["tensors"] if t["name"] == "text/layers/1/ple/ngram/shard_002")
        source = SourceCheckpoint(self.checkpoint)
        base = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_2.weight_"
        packed = np.frombuffer(source.view(base + "packed"), np.uint8).reshape(NGRAM_ROWS, NGRAM_K // 2)
        scales = np.frombuffer(source.view(base + "scale"), np.uint8).reshape(NGRAM_ROWS, NGRAM_K // 16)
        row_bytes = NGRAM_K // 2 + NGRAM_K // 16
        with artifact.open("rb") as handle:
            handle.seek(shard["offset"])
            blob = handle.read(shard["bytes"])
        for row in range(NGRAM_ROWS):
            self.assertEqual(blob[row * row_bytes:row * row_bytes + NGRAM_K // 2], packed[row].tobytes())
            self.assertEqual(blob[row * row_bytes + NGRAM_K // 2:(row + 1) * row_bytes], scales[row].tobytes())
        source.close()

    def test_verify_detects_a_flipped_byte(self) -> None:
        artifact = self.convert()
        parsed = edrl.read_artifact(artifact)
        victim = parsed["banks"][1]["index"][3][0] + 100
        with artifact.open("r+b") as handle:
            handle.seek(victim)
            byte = handle.read(1)
            handle.seek(victim)
            handle.write(bytes([byte[0] ^ 0x10]))
        with self.assertRaises(ValueError):
            edrl.verify(artifact, None, jobs=1, log=self.quiet)

    def test_interrupted_conversion_resumes_to_identical_bytes(self) -> None:
        reference = self.convert("reference.edrl")
        output = self.root / "resumed.edrl"
        original = edrl._work
        calls = {"count": 0}

        def flaky(item):
            calls["count"] += 1
            if calls["count"] == 6:
                raise RuntimeError("simulated crash")
            return original(item)

        edrl._work = flaky
        try:
            with self.assertRaises(RuntimeError):
                edrl.convert(self.checkpoint, output, jobs=1, log=self.quiet)
        finally:
            edrl._work = original
        self.assertFalse(output.exists())
        self.assertTrue(Path(f"{output}.partial").exists())
        with Path(f"{output}.progress").open("ab") as journal:
            journal.write(b'{"kind":"bank"')
        edrl.convert(self.checkpoint, output, jobs=1, log=self.quiet)
        self.assertEqual(output.read_bytes(), reference.read_bytes())

    def test_a_conversion_stopped_after_its_tokenizer_resumes_without_rewriting(self) -> None:
        reference = self.convert("reference-section.edrl")
        output = self.root / "stopped.edrl"
        original_replace = edrl.os.replace

        def stopped(*_):
            raise RuntimeError("simulated crash before the rename")

        edrl.os.replace = stopped
        try:
            with self.assertRaises(RuntimeError):
                edrl.convert(self.checkpoint, output, jobs=1, log=self.quiet)
        finally:
            edrl.os.replace = original_replace
        partial = Path(f"{output}.partial")
        self.assertEqual(reference.stat().st_size, partial.stat().st_size, "the section is already appended")
        original_work = edrl._work
        calls = {"count": 0}

        def counted(item):
            calls["count"] += 1
            return original_work(item)

        edrl._work = counted
        try:
            edrl.convert(self.checkpoint, output, jobs=1, log=self.quiet)
        finally:
            edrl._work = original_work
        self.assertEqual(0, calls["count"])
        self.assertEqual(output.read_bytes(), reference.read_bytes())

    def test_rejects_a_checkpoint_with_an_unknown_tensor(self) -> None:
        source_file = self.checkpoint / "model-00002-of-00002.safetensors"
        extra = self.checkpoint / "model-00003-of-00003.safetensors"
        write_safetensors(extra, {"model.language_model.mystery.weight": ("BF16", (2,), b"\0\0\0\0")})
        with self.assertRaises(ValueError):
            edrl.convert(self.checkpoint, self.root / "bad.edrl", jobs=1, log=self.quiet)
        self.assertTrue(source_file.exists())

    def test_rejects_an_incomplete_quantized_triple(self) -> None:
        shard = self.checkpoint / "model-00003-of-00003.safetensors"
        write_safetensors(shard, {"model.language_model.layers.0.self_attn.q_proj.weight_packed":
                                  ("U8", (2, 2), b"\0\0\0\0")})
        with self.assertRaises(ValueError):
            edrl.convert(self.checkpoint, self.root / "bad.edrl", jobs=1, log=self.quiet)



def make_moe_checkpoint(directory: Path, *, draft_bf16: bool = False) -> None:
    from euhedral_artifacts.qwen4_moe_source import _PREFIX

    make_checkpoint(directory)
    source = SourceCheckpoint(directory)
    fixture = {}
    ple_prefix = f"{_PREFIX}1.ple.ple_embedding.ngram_embedding"
    for name, tensor in source.tensors.items():
        if name.startswith("mtp.") and draft_bf16 and tensor.dtype != "BF16":
            if name.endswith(("_packed", ".weight_packed")):
                is_expert = ".mlp.experts." in name
                target = name.removesuffix("_packed") if not is_expert else name.removesuffix("_packed").removesuffix(".weight")
                shape = (*tensor.shape[:-1], 2 * tensor.shape[-1])
                fixture[target] = ("BF16", shape, bytes([0x5A, 0x3F]) * math.prod(shape))
        elif name.startswith(("mtp.", "model.visual.")):
            fixture[name] = (tensor.dtype, tensor.shape, bytes(source.view(name)))
        elif ".mlp.experts." in name or name.startswith(ple_prefix):
            continue
        elif name.endswith(".weight_packed"):
            rows, half = tensor.shape
            fixture[name.removesuffix("_packed")] = ("BF16", (rows, 2 * half), bytes(rows * half * 4))
        elif tensor.dtype == "BF16" or tensor.dtype == "I64":
            fixture[name] = (tensor.dtype, tensor.shape, bytes(source.view(name)))
    source.close()
    for shard in directory.glob("*.safetensors"):
        shard.unlink()
    for layer in range(LAYERS):
        for expert in range(EXPERTS):
            for ordinal, projection in enumerate(("gate", "up", "down")):
                rows, width = (HIDDEN, MOE) if projection == "down" else (MOE, HIDDEN)
                prefix = f"{_PREFIX}{layer}.mlp.experts.{expert}.{projection}_proj"
                packed = bytes([0x1B + ordinal + expert]) * (rows * width // 2)
                scales = bytes([0x38 + ordinal]) * (rows * width // 16)
                fixture[f"{prefix}.weight"] = ("U8", (rows, width // 2), packed)
                fixture[f"{prefix}.weight_scale"] = ("F8_E4M3", (rows, width // 16), scales)
                fixture[f"{prefix}.weight_scale_2"] = ("F32", (), struct.pack("<f", 1 + expert / 8))
                fixture[f"{prefix}.input_scale"] = ("F32", (), struct.pack("<f", 4 + 2 * layer + (projection == "down")))
    for index in range(NGRAM_SHARDS):
        width = HIDDEN // 2
        codes = bytes((index + row) % 0x7F for row in range(NGRAM_ROWS * width))
        fixture[f"{ple_prefix}.shard_{index}.weight"] = ("F8_E4M3", (NGRAM_ROWS, width), codes)
    # 4 shards of 11 rows provide 44 positions for the two disjoint vocabulary ranges.
    for name, values in [("ngram_heads_offsets", (0, 20)), ("ngram_heads_vocab_sizes", (20, 21))]:
        fixture[f"{_PREFIX}1.ple.ple_embedding.{name}"] = ("I64", (2,), struct.pack("<2q", *values))
    fixture[f"{ple_prefix}.weight_scale"] = ("F32", (1,), struct.pack("<f", 0.25))
    write_safetensors(directory / "model.safetensors", fixture)
    (directory / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": dict.fromkeys(fixture, "model.safetensors"),
    }))
    model = config()
    model["architectures"] = ["Qwen4MoeForConditionalGeneration"]
    model["model_type"] = "qwen4_moe"
    model["text_config"]["model_type"] = "qwen4_moe_text"
    quantized = {f"{_PREFIX}{layer}.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16}
                 for layer in range(LAYERS)}
    quantized[ple_prefix] = {"quant_algo": "FP8"}
    expert_recipe = {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16}
    ple_recipe = {"dynamic": False, "num_bits": 8, "type": "float"}
    model["quantization_config"] = {
        "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": quantized,
        "config_groups": {
            "group_0": {"targets": [f"{_PREFIX}{layer}.mlp.experts" for layer in range(LAYERS)],
                        "weights": expert_recipe, "input_activations": expert_recipe},
            "group_1": {"targets": [ple_prefix], "weights": ple_recipe, "input_activations": ple_recipe},
        },
    }
    (directory / "config.json").write_text(json.dumps(model))
    (directory / "hf_quant_config.json").write_text(json.dumps({
        "quantization": {"quant_algo": "MIXED_PRECISION", "quantized_layers": quantized}
    }))
    (directory / "tiktoken.model").write_bytes(b"YQ== 0\n")
    (directory / "tokenizer-compat").mkdir()
    (directory / "tokenizer-compat" / "tokenizer.json").write_text(json.dumps({
        "normalizer": None, "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},
    }))
    (directory / "tokenizer-compat" / "chat_template.jinja").write_text("compatibility template")
    config_tokens = {248044: "<|endoftext|>", 248045: "<|im_start|>", 248046: "<|im_end|>",
                     248058: "<tool_call>", 248059: "</tool_call>", 248068: "<think>", 248069: "</think>"}
    (directory / "tokenizer_config.json").write_text(json.dumps({
        "added_tokens_decoder": {token: {"content": text} for token, text in config_tokens.items()}
    }))
    (directory / "generation_config.json").write_text(json.dumps({"eos_token_id": [248046, 248044]}))


class Qwen4MoeConverterTest(unittest.TestCase):
    def test_preserves_expert_planes_and_fp8_shards_and_excludes_other_groups(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            checkpoint = Path(root) / "source"
            make_moe_checkpoint(checkpoint)
            output = Path(root) / "model.edrl"
            quiet = lambda message: None
            manifest = edrl.convert(checkpoint, output, jobs=1, log=quiet, fixture=True)
            self.assertEqual(manifest["architecture"], "qwen4_moe")
            self.assertEqual(manifest["source_revision"], "synthetic-fixture")
            tokenizer = manifest["tokenizer_source"]
            self.assertEqual(tokenizer["stop_ids"], [248046, 248044])
            sidecar = Path(root) / tokenizer["directory"]
            self.assertEqual(set(path.name for path in sidecar.iterdir()), set(tokenizer["files"]))
            self.assertEqual((sidecar / "tokenizer.json").read_bytes(),
                             (checkpoint / "tokenizer-compat" / "tokenizer.json").read_bytes())
            self.assertGreater(manifest["excluded_source_entries"]["vision"], 0)
            self.assertGreater(manifest["excluded_source_entries"]["mtp"], 0)
            self.assertEqual(tokenizer_section.read(output), tokenizer_section.encode((
                (sidecar / "tokenizer.json").read_text(), (sidecar / "tokenizer_config.json").read_text(),
                (sidecar / "chat_template.jinja").read_text(), '{"eos_token_id":[248046,248044]}',
            )))
            artifact = edrl.read_artifact(output)
            self.assertEqual(artifact["header"]["architecture"], 2)
            self.assertEqual(artifact["metadata"]["ple.fp8_scale_bits"], 0x3E800000)
            self.assertEqual(artifact["metadata"]["moe.activation_scale_bits"][:2], [0x40800000, 0x40A00000])
            self.assertEqual(len(artifact["banks"]), LAYERS)
            self.assertEqual(len([tensor for tensor in artifact["tensors"] if tensor["layout"] == 6]), NGRAM_SHARDS)
            source = SourceCheckpoint(checkpoint)
            with output.open("rb") as file:
                bank = artifact["banks"][0]
                gate_up = bank["projections"][0]
                offset = bank["index"][0][0] + gate_up["offset"]
                plane, global_, _ = nvfp4_offsets((2 * MOE, HIDDEN))
                file.seek(offset)
                self.assertEqual(file.read(MOE * HIDDEN), bytes([0x1B]) * (MOE * HIDDEN // 2)
                                 + bytes([0x1C]) * (MOE * HIDDEN // 2))
                file.seek(offset + plane)
                self.assertEqual(file.read(MOE * HIDDEN // 8), bytes([0x38]) * (MOE * HIDDEN // 16)
                                 + bytes([0x39]) * (MOE * HIDDEN // 16))
                file.seek(offset + global_)
                self.assertEqual(file.read(4), struct.pack("<f", 1))
                for tensor in (tensor for tensor in artifact["tensors"] if tensor["layout"] == 6):
                    shard = int(tensor["name"].rsplit("_", 1)[-1])
                    source_name = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard}.weight"
                    file.seek(tensor["offset"])
                    self.assertEqual(file.read(tensor["bytes"]), bytes(source.view(source_name)))
            source.close()
            self.assertEqual(edrl.verify(output, checkpoint, jobs=1, log=quiet, fixture=True)["compared_bytes"],
                             edrl.verify(output, jobs=1, log=quiet)["crc_bytes"])

    def test_refuses_an_expert_scale_mismatch_before_creating_the_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            checkpoint = Path(root) / "source"
            make_moe_checkpoint(checkpoint)
            source = SourceCheckpoint(checkpoint)
            name = "model.language_model.layers.0.mlp.experts.0.up_proj.weight_scale_2"
            tensor = source.tensors[name]
            source.close()
            with tensor.path.open("r+b") as handle:
                handle.seek(tensor.offset)
                handle.write(struct.pack("<I", 0x3F800001))
            output = Path(root) / "model.edrl"
            with self.assertRaisesRegex(ValueError, r"experts\.0: gate/up weight_scale_2"):
                edrl.convert(checkpoint, output, jobs=1, log=lambda message: None, fixture=True)
            self.assertFalse(output.with_suffix(".edrl.partial").exists())


    def test_refuses_expert_local_activation_scale_even_if_gate_and_up_match(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            checkpoint = Path(root) / "source"
            make_moe_checkpoint(checkpoint)
            source = SourceCheckpoint(checkpoint)
            names = [f"model.language_model.layers.0.mlp.experts.1.{part}_proj.input_scale"
                     for part in ("gate", "up")]
            fields = [source.tensors[name] for name in names]
            source.close()
            for field in fields:
                with field.path.open("r+b") as handle:
                    handle.seek(field.offset)
                    handle.write(struct.pack("<f", 6))
            with self.assertRaisesRegex(ValueError, r"experts\.1: gate/up or down input_scale"):
                edrl.convert(checkpoint, Path(root) / "model.edrl", jobs=1, log=lambda message: None, fixture=True)


    def test_explicit_bf16_draft_preserves_every_target_range(self) -> None:
        from euhedral_artifacts.qwen4_moe_source import DRAFT_STORAGE

        with tempfile.TemporaryDirectory() as root:
            case = Path(root)
            checkpoint = case / "source"
            make_moe_checkpoint(checkpoint, draft_bf16=True)
            old, new = case / "text.edrl", case / "draft.edrl"
            arguments = {"jobs": 1, "log": lambda message: None, "fixture": True}
            edrl.convert(checkpoint, old, **arguments)
            manifest = edrl.convert(checkpoint, new, include_draft=True, **arguments)
            self.assertEqual(manifest["excluded_source_entries"]["mtp"], 0)
            self.assertGreater(manifest["mtp_bytes"], 0)
            self.assertEqual(edrl.verify(new, checkpoint, **arguments)["crc_bytes"],
                             sum(manifest["bytes_by_group"].values()))

            legacy, expanded = edrl.read_artifact(old), edrl.read_artifact(new)
            self.assertNotIn("mtp.storage", legacy["metadata"])
            self.assertEqual(expanded["metadata"].pop("mtp.storage"), DRAFT_STORAGE)
            self.assertEqual(legacy["metadata"], expanded["metadata"])
            added = [tensor for tensor in expanded["tensors"] if tensor["name"].startswith("mtp/")]
            self.assertEqual(len(added), 31)
            self.assertTrue(all(tensor["dtype"] == 0 and tensor["format"] == 0 and tensor["layout"] == 0
                                for tensor in added))

            def payload(handle, offset, size):
                handle.seek(offset)
                return handle.read(size)

            with old.open("rb") as plain, new.open("rb") as draft:
                by_name = {tensor["name"]: tensor for tensor in expanded["tensors"]}
                for left in legacy["tensors"]:
                    right = by_name[left["name"]]
                    self.assertEqual({k: v for k, v in left.items() if k != "offset"},
                                     {k: v for k, v in right.items() if k != "offset"})
                    self.assertEqual(payload(plain, left["offset"], left["bytes"]),
                                     payload(draft, right["offset"], right["bytes"]))
                self.assertEqual(len(legacy["banks"]), len(expanded["banks"]))
                for left, right in zip(legacy["banks"], expanded["banks"], strict=True):
                    self.assertEqual({k: v for k, v in left.items() if k != "index"},
                                     {k: v for k, v in right.items() if k != "index"})
                    for (lo, ln, lc), (ro, rn, rc) in zip(left["index"], right["index"], strict=True):
                        self.assertEqual((ln, lc), (rn, rc))
                        self.assertEqual(payload(plain, lo, ln), payload(draft, ro, rn))

    def test_verifier_refuses_the_wrong_draft_extent_without_the_source_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            checkpoint = Path(root) / "source"
            make_moe_checkpoint(checkpoint, draft_bf16=True)
            output = Path(root) / "draft.edrl"
            edrl.convert(checkpoint, output, jobs=1, log=lambda _: None, fixture=True, include_draft=True)
            header = edrl.read_artifact(output)["header"]
            key = b"mtp/fc_hidden"
            with output.open("r+b") as artifact:
                artifact.seek(header["tables_offset"])
                name_at = artifact.read(header["tables_size"]).index(key)
                # The extent follows rank, two dimensions, four storage fields, and the data offset.
                extent_at = header["tables_offset"] + name_at + len(key) + struct.calcsize(">i2q4iq")
                artifact.seek(extent_at)
                extent, = struct.unpack(">q", artifact.read(8))
                artifact.seek(extent_at)
                artifact.write(struct.pack(">q", extent - 2))
            with self.assertRaisesRegex(ValueError, "invalid Qwen4 BF16 draft tensor mtp/fc_hidden"):
                edrl.verify(output, jobs=1, log=lambda _: None)

    def test_incomplete_bf16_draft_source_is_refused_only_when_requested(self) -> None:
        from euhedral_artifacts.qwen4_moe_source import build_moe_plan

        with tempfile.TemporaryDirectory() as root:
            checkpoint = Path(root) / "source"
            make_moe_checkpoint(checkpoint, draft_bf16=True)
            source = SourceCheckpoint(checkpoint)
            source.tensors.pop("mtp.fc_hidden.weight")
            self.assertNotIn("mtp.storage", build_moe_plan(source, fixture=True).metadata)
            with self.assertRaisesRegex(ValueError, "missing mtp/fc_hidden"):
                build_moe_plan(source, fixture=True, include_draft=True)
            source.close()

    def test_refuses_a_tokenizer_rank_swap_against_pinned_digests(self) -> None:
        from euhedral_artifacts.edrl import sha256
        from euhedral_artifacts.qwen4_moe_source import SOURCE_SHA256, TOKENIZER_FILES, tokenizer_assets

        with tempfile.TemporaryDirectory() as root:
            checkpoint = Path(root) / "source"
            make_moe_checkpoint(checkpoint)
            ranks = checkpoint / "tiktoken.model"
            ranks.write_bytes(b"YQ== 0\nYg== 1\n")
            pinned = {name: sha256(checkpoint / name) for name in TOKENIZER_FILES.values()}
            with patch.dict(SOURCE_SHA256, pinned):
                tokenizer_assets(checkpoint)
                ranks.write_bytes(b"YQ== 1\nYg== 0\n")
                with self.assertRaisesRegex(ValueError, "tiktoken.model has SHA-256"):
                    tokenizer_assets(checkpoint)

    def test_refuses_a_typed_bank_layer_change_with_unchanged_crcs(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            checkpoint = Path(root) / "source"
            make_moe_checkpoint(checkpoint)
            output = Path(root) / "model.edrl"
            edrl.convert(checkpoint, output, jobs=1, log=lambda message: None, fixture=True)
            header = edrl.read_artifact(output)["header"]
            name = b"text/layers/0/moe/experts"
            with output.open("r+b") as handle:
                handle.seek(header["tables_offset"])
                offset = handle.read(header["tables_size"]).index(name)
                handle.seek(header["tables_offset"] + offset + len(name) + 4)
                handle.write(struct.pack(">i", 1))
            with self.assertRaisesRegex(ValueError, "typed tensor and bank tables"):
                edrl.verify(output, checkpoint, jobs=1, log=lambda message: None, fixture=True)

    def test_refuses_a_noncanonical_numeric_expert_name(self) -> None:
        from euhedral_artifacts.qwen4_moe_source import build_moe_plan

        with tempfile.TemporaryDirectory() as root:
            checkpoint = Path(root) / "source"
            make_moe_checkpoint(checkpoint)
            source = SourceCheckpoint(checkpoint)
            name = "model.language_model.layers.0.mlp.experts.0.up_proj.weight"
            source.tensors[name.replace(".experts.0.", ".experts.00.")] = source.tensors[name]
            with self.assertRaisesRegex(ValueError, "noncanonical numeric index 00"):
                build_moe_plan(source, fixture=True)
            source.close()

    def test_refuses_nonfinite_nvfp4_block_scales(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            checkpoint = Path(root) / "source"
            make_moe_checkpoint(checkpoint)
            source = SourceCheckpoint(checkpoint)
            tensor = source.tensors["model.language_model.layers.0.mlp.experts.0.up_proj.weight_scale"]
            source.close()
            with tensor.path.open("r+b") as handle:
                handle.seek(tensor.offset)
                handle.write(b"\x7f")
            with self.assertRaisesRegex(ValueError, "negative or nonfinite E4M3 block scale"):
                edrl.convert(checkpoint, Path(root) / "model.edrl", jobs=1, log=lambda message: None, fixture=True)


    def test_refuses_an_unrecognized_activation_recipe_or_routing_policy(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            checkpoint = Path(root) / "source"
            make_moe_checkpoint(checkpoint)
            config_path = checkpoint / "config.json"
            original = json.loads(config_path.read_bytes())
            for key, value, message in [
                ("input_activations", {"num_bits": 8}, "unsupported weights, input_activations"),
                ("norm_topk_prob", False, "normalized top-k expert weights"),
                ("hidden_act", "gelu", "requires SiLU"),
            ]:
                with self.subTest(key=key):
                    config = json.loads(json.dumps(original))
                    if key == "input_activations":
                        config["quantization_config"]["config_groups"]["group_0"][key] = value
                    else:
                        config["text_config"][key] = value
                    config_path.write_text(json.dumps(config))
                    with self.assertRaisesRegex(ValueError, message):
                        edrl.convert(checkpoint, Path(root) / "model.edrl", jobs=1, fixture=True)


if __name__ == "__main__":
    unittest.main()
