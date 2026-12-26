# Request lifecycle

HTTP routing and the answer lifecycle are shared by both model runtimes. The execution loop below is dense Qwen3.8 generation.

```mermaid
sequenceDiagram
    participant C as Client
    participant R as HTTP router
    participant P as Planner frames
    participant A as Admission owner
    participant B as Answer
    participant S as Sequence owner
    participant X as Execution and CUDA
    C->>R: Chat Completions, Responses, or Messages
    R->>P: Validate and plan
    alt Planning fails
        P-->>C: Protocol error response
    else Planning succeeds
        P->>A: Offer planned request
        alt Admission refuses
            A->>B: Refuse request
            B-->>C: Protocol error response
        else Admitted now or promoted from the queue
            A->>B: Grant generation slot
            B->>B: Open generation
            opt Streaming reply after generation opens
                B-->>C: Open SSE stream
            end
            B->>S: Submit encoded prompt
            opt Usable prefix cache hit
                S->>X: Restore prompt checkpoint
                X-->>S: Copy result in sequence order
            end
            loop Remaining prompt chunks
                S->>X: Admit prefill work
                X-->>S: Publish retired results in sequence order
            end
            loop Until EOS, output limit, cancellation, or failure
                opt Next output needs another pass
                    S->>X: Admit decode or draft and verification
                    X-->>S: Publish retired results in sequence order
                end
                S-->>B: Deliver committed tokens
                opt Streaming reply
                    B-->>C: Send settled text
                end
            end
            S-->>B: Deliver terminal outcome
            B-->>C: Send JSON reply or end stream
            B->>A: Return generation slot
        end
    end
```

Planning maps protocol fields, checks output grammars, renders the artifact's chat template, encodes the prompt, and validates its size. Each host step hands off to its successor from its finalizer. An asynchronous completion can also supply the next frame. Admission bounds the active and waiting counts. Waiting requests advance in queue order as slots become available. Capacity and forced-shutdown refusals are HTTP 503 on OpenAI routes and 529 on Anthropic routes.

The answer holds the admission slot while it launches and owns the generation. JSON replies collect output until the generation ends. Streaming replies write settled text as it arrives. A disconnect withdraws a queued request or cancels a running one. A timeout refuses a waiting request or interrupts a running one. Under forced shutdown, a generation that is still launching keeps its slot until its launch and cancellation settle.

The sequence owner advances on ordered results. Prompt logits can supply the first output. When speculation applies, the dense engine can admit MTP catch-up, recursive drafts, and verification together. Device edges carry draft tokens to verification. The generation continues after verification retires and its result can be published in sequence order.

## Implementation anchors

- [Router](../../rust/crates/api-server/src/router.rs), [planner](../../rust/crates/api-server/src/planning.rs), and [admission](../../rust/crates/api-server/src/admission.rs).
- [Answer](../../rust/crates/api-server/src/answer/mod.rs), [answer owner](../../rust/crates/api-server/src/answer/owner.rs), and [engine backend](../../rust/crates/api-server/src/engine_backend/mod.rs).
- [Sequence owner](../../rust/crates/engine/src/generation/source.rs), [execution engine](03-execution-engine.md), and [speculative decoding](05-speculative-decoding.md).
