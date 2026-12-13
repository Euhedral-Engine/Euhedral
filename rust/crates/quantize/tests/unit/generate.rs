use super::*;

fn words(text: &str) -> Vec<String> {
    text.split_whitespace().map(str::to_owned).collect()
}

fn prompt(id: &str, tokens: usize) -> Prompt {
    Prompt {
        id: id.to_owned(),
        tokens: vec![1; tokens],
    }
}

#[test]
fn the_java_defaults_and_every_option_reach_their_setting() {
    let parsed = flags(&words("--artifact a.edrl --tokenizer /ckpt --out o --prompts p.jsonl")).unwrap();
    assert_eq!((parsed.max_tokens, parsed.batch, parsed.limit), (4096, 12, 0));
    assert_eq!(parsed.greedy_fraction, 0.25);
    let set = settings(&parsed).unwrap();
    assert_eq!(set.context.max_tokens, 8704);
    assert_eq!(set.batching.max_sequences, 12);
    assert_eq!(set.prefix_cache.size, ByteSize::mib(0));
    let parsed = flags(&words(
        "--artifact a --tokenizer /ckpt --out o --prompts p --prompts q --max-tokens 32 --batch 2 \
         --greedy-fraction 0.5 --limit 3 --host-mib 2048 --workers 6 --cuda-library libx.so",
    ))
    .unwrap();
    assert_eq!(parsed.prompts, [PathBuf::from("p"), PathBuf::from("q")]);
    assert_eq!((parsed.max_tokens, parsed.batch, parsed.limit), (32, 2, 3));
    assert_eq!(parsed.library, Some(PathBuf::from("libx.so")));
    let set = settings(&parsed).unwrap();
    assert_eq!(set.context.max_tokens, 4608);
    assert_eq!(set.batching.max_sequences, 2);
    assert_eq!(set.memory.host_weights_limit, Auto::Value(ByteSize::mib(2048)));
    assert_eq!(set.host.task_parallelism, 6);
}

#[test]
fn a_batch_outside_one_to_thirty_two_is_refused_with_the_java_message() {
    for bad in ["0", "33"] {
        let message = flags(&words(&format!("--artifact a --out o --prompts p --batch {bad}")))
            .err()
            .unwrap();
        assert_eq!(message, "--batch is 1 to 32 sequences");
    }
    assert!(flags(&words("--artifact a --out o --prompts p --batch 32")).is_ok());
}

#[test]
fn missing_and_malformed_flags_are_usage_errors_and_nothing_is_started() {
    for bad in [
        "--artifact a --out o",
        "--artifact a --prompts p",
        "--out o --prompts p",
        "--artifact a --out o --prompts p --max-tokens 0",
        "--artifact a --out o --prompts p --max-tokens many",
        "--artifact a --out o --prompts p --greedy-fraction 1.5",
        "--artifact a --out o --prompts p --greedy-fraction -0.1",
        "--artifact a --out o --prompts p --greedy-fraction nan",
        "--artifact a --out o --prompts p --workers 0",
        "--artifact a --out o --prompts p --limit",
        "--artifact a --out o --prompts p --frob 1",
    ] {
        assert_eq!(run(&words(bad)).code, EXIT_USAGE, "{bad}");
    }
    let message = flags(&words("--artifact a --out o --prompts p --frob 1"))
        .err()
        .unwrap();
    assert!(message.contains("--frob") && message.contains("--prompts") && message.contains("--library"));
}

#[test]
fn the_limit_counts_across_files_and_skips_ids_already_answered() {
    let mut seen: HashSet<String> = ["b".to_owned()].into();
    let mut chosen = Vec::new();
    let first = vec![prompt("a", 3), prompt("b", 3), prompt("c", 3)];
    assert!(!choose(&mut chosen, &mut seen, first, 3).unwrap());
    let second = vec![prompt("c", 3), prompt("d", 3), prompt("e", 3)];
    assert!(choose(&mut chosen, &mut seen, second, 3).unwrap());
    let ids: Vec<_> = chosen.iter().map(|chosen| chosen.id.as_str()).collect();
    assert_eq!(ids, ["a", "c", "d"]);
    let mut all = Vec::new();
    let third = vec![prompt("x", 1), prompt("y", 1)];
    assert!(!choose(&mut all, &mut HashSet::new(), third, 0).unwrap());
    assert_eq!(all.len(), 2);
}

#[test]
fn a_prompt_over_the_limit_is_refused_naming_its_id() {
    let message = choose(
        &mut Vec::new(),
        &mut HashSet::new(),
        vec![prompt("long", PROMPT_TOKENS + 1)],
        0,
    )
    .err()
    .unwrap();
    assert!(message.contains("long") && message.contains("4096"), "{message}");
    assert!(
        choose(
            &mut Vec::new(),
            &mut HashSet::new(),
            vec![prompt("fits", PROMPT_TOKENS)],
            0
        )
        .is_ok()
    );
}
