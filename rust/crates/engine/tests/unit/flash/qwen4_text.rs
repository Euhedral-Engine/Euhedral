use super::*;
use euhedral_inference_cuda::DeviceBuffer;
use euhedral_inference_model::residency::flash::{ExpertStoreMode, NgramMode};

const QWEN4_PROMPT: [u32; 33] = [
    248_045, 8678, 198, 24_342, 286, 4879, 369, 716, 310, 974, 13, 248_046, 198, 248_045, 846, 198, 3710, 369, 220, 16,
    22, 2942, 220, 17, 18, 30, 248_046, 198, 248_045, 74_455, 198, 248_068, 248_069,
];

#[test]
#[ignore = "needs a GPU, the native library and the exported Qwen4 MoE artifact"]
fn qwen4_text_generates_twice_with_fp8_kv_and_honors_a_stop_token() {
    let library = test_support::require_property("euhedral.cuda.library").expect("the CUDA library path");
    let artifact = test_support::require_property("euhedral.qwen4-moe.artifact").expect("the Qwen4 artifact path");
    let context = test_support::test_setting("euhedral.qwen4.moe-context")
        .map_or(256, |value| value.parse().expect("the proof context is an integer"));
    let mut settings = Settings::with_model(ModelSettings {
        artifact: PathBuf::from(artifact),
        name: "qwen4-moe-proof".to_owned(),
    });
    settings.context.max_tokens = context;
    settings.context.kv_cache_format = Auto::Value(KvFormat::Fp8);
    settings.memory.gpu_limit = Auto::Value(ByteSize::gib(20));
    settings.memory.host_limit = Auto::Value(ByteSize::gib(12));
    let baseline = DeviceBuffer::live_bytes();
    let (owner, ready) = start(&settings, &PathBuf::from(library), None);
    let model = ready
        .wait(WAIT)
        .expect("the start never reported")
        .expect("the Qwen4 model starts");
    println!(
        "Qwen4 placement at {context} positions: {:?}, {:?}, {:?}",
        model.plan.device, model.plan.host, model.plan.kv_format
    );
    assert!(model.dimensions.calibrated_experts);
    assert_eq!(model.plan.kv_format, KvFormat::Fp8);
    assert_ne!(model.plan.expert_store, ExpertStoreMode::RamResident);
    assert_eq!(model.plan.ngram, NgramMode::MappedFile);

    let engine = FlashEngine::new(&model).expect("the Qwen4 sequence is allocated");
    let (first, first_outcome) = generate(&engine, &QWEN4_PROMPT, 4, &STOP);
    println!(
        "first native: {first:?} {:?}; live buffers {} bytes",
        first_outcome.reason,
        DeviceBuffer::live_bytes()
    );
    let (second, second_outcome) = generate(&engine, &QWEN4_PROMPT, 4, &STOP);
    println!("second native: {second:?} {:?}", second_outcome.reason);
    assert!(!first.is_empty(), "generation reported {first_outcome:?}");
    let (stopped, stopped_outcome) = generate(&engine, &QWEN4_PROMPT, 4, &[first[0]]);
    println!("native stop: {stopped:?} {:?}", stopped_outcome.reason);
    let stopped_engine = engine.stop(GENERATION);
    let closed_engine = engine.close(GENERATION);
    model.shutdown(owner, closed_engine);
    assert!(stopped_engine && closed_engine, "the engine did not drain and close");
    assert_eq!(DeviceBuffer::live_bytes(), baseline);
    let expected = [16, 22, 23_985, 220];
    for (tokens, outcome) in [(&first, &first_outcome), (&second, &second_outcome)] {
        assert_eq!(outcome.reason, FinishReason::Length);
        assert_eq!(outcome.generated, expected.len());
        assert_eq!(tokens.as_slice(), expected, "Qwen4 FP8-KV context {context}");
    }
    assert_eq!(stopped, first[..1]);
    assert_eq!(stopped_outcome.reason, FinishReason::Stop);
    assert_eq!(stopped_outcome.generated, 1);
}
