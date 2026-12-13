use euhedral_inference_quantization::mixed::QuantOption;

use super::*;

fn flags(extra: &str) -> Flags {
    let text = format!(
        "--source nvfp4=a.edrl --source trellis-3.0=b.edrl --base trellis-3.0 --costs c.json --priors p.json \
         --reference r.kld --state s.resume --out dir {extra}"
    );
    parse(&text.split_whitespace().map(str::to_owned).collect::<Vec<_>>()).unwrap()
}

#[test]
fn the_state_key_follows_the_references_costs_and_sources() {
    let base = identity(&flags(""));
    assert_ne!(
        identity(&flags("--reference other.kld")),
        base,
        "another reference is another search"
    );
    let mut moved = flags("");
    moved.sources.insert(QuantOption::Nvfp4, "elsewhere.edrl".into());
    assert_ne!(identity(&moved), base, "another source file is another search");
    assert_ne!(
        identity(&flags("--costs d.json")),
        base,
        "another cost file is another search"
    );
    assert_eq!(
        identity(&flags("--priors q.json --batch 4 --patience 9 --seed 5 --context 2048")),
        base,
        "the priors and the tuning may change and resume"
    );
}

#[test]
fn the_search_settings_carry_every_flag() {
    let settings = search_settings(&flags("--batch 5 --members 3"), Vec::new());
    assert_eq!((settings.batch, settings.members, settings.context), (5, 3, 32_768));
    assert!(settings.validate().is_ok());
}
