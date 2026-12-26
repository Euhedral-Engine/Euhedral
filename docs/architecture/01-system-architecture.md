# System architecture

The serving process exposes the OpenAI and Anthropic APIs over a common generation backend. The artifact selects the dense Qwen3.8 or Flash-Next runtime. Each has its own execution plan and residency hierarchy.

```mermaid
flowchart TB
    Clients[OpenAI and Anthropic clients] --> API[HTTP routing, planning, admission and answers]
    Settings[YAML settings and environment overrides] --> Server[Server startup and shutdown]
    Server --> API
    Server --> Backend[Engine backend]
    API --> Backend
    Artifact[EDRL artifact] --> Backend
    Backend --> Dense[Dense engine]
    Backend --> Flash[Flash-Next engine]
    Dense --> Host[RustEE lattice and asynchronous I/O]
    Flash --> Host
    Dense --> Device[CUDA streams, events and kernels]
    Flash --> Device
    Checkpoint[Source checkpoint] --> Quantize[Offline calibration and rounding]
    Checkpoint --> Convert[Checkpoint converter]
    Quantize -->|Rounded weights| Convert
    Convert --> Artifact
```

The server validates settings and binds the address, starts the engine, then begins serving HTTP when the backend is ready. Startup reads the artifact family and validates its embedded tokenizer and chat template. The engine starts its host runtime and loads the model through startup frames. The host runtime schedules frames and I/O. CUDA streams and events govern device work.

The server bundle supplies the CUDA binding, CUDA runtime, NVRTC, kernel sources, headers, and llguidance. The host supplies the NVIDIA driver. Artifact metadata defines model structure and weight formats. Settings control batching, memory limits, kernel thresholds, and sampling defaults. Requests can override the sampling defaults.

Offline quantization reuses the lattice and inference kernels for calibration. The converter packs the resulting weights with the configuration, tokenizer, and chat template into one serving artifact.

## Implementation anchors

- [Settings](../../rust/crates/settings/src/lib.rs) and [server startup](../../rust/crates/server/src/lib.rs).
- [Backend startup](../../rust/crates/api-server/src/engine_backend/start.rs) and [tokenizer section](../../rust/crates/edrl/src/tokenizer_section.rs).
- [Dense runtime](../../rust/crates/engine/src/runtime.rs), [Flash-Next runtime](../../rust/crates/engine/src/flash/serve.rs), and [host runtime](../../rust/crates/runtime/src/host.rs).
- [Quantization workflow](../../rust/crates/quantize/README.md) and [checkpoint converter](../../tools/convert_checkpoint.py).
