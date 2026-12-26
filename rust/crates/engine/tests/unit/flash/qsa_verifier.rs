use super::*;

fn reduction(lines: Vec<String>) -> Vec<(&'static str, Vec<u32>)> {
    lines
        .into_iter()
        .filter_map(|line| {
            let kernel = if line.starts_with("euhedral_q4_qsa_attention ") {
                "attention"
            } else if line.starts_with("euhedral_q4_qsa_merge ") {
                "merge"
            } else {
                return None;
            };
            let (_, arguments) = line.split_once("args=").unwrap();
            let ints = arguments
                .split(',')
                .filter_map(|argument| argument.strip_prefix('i'))
                .map(|argument| argument.parse().unwrap())
                .collect();
            Some((kernel, ints))
        })
        .collect()
}

#[test]
fn each_verification_row_launches_the_serial_attention_partition_at_split_boundaries() {
    let body = body();
    for (start, before, after) in [(542, 16, 17), (574, 17, 18)] {
        let serial = |position| reduction(lines(&body.ops(&call(&body, 1, chunk(position, 0))).unwrap()));
        let mut expected = serial(start);
        expected.extend(serial(start + 1));
        let pair = call(&body, 2, chunk(start, 0));
        let verified = reduction(lines(&body.verify_ops(&pair).unwrap()));
        assert_eq!(verified, expected);
        assert_eq!(verified[0].1[..5], [1, 8, 2, start, before]);
        assert_eq!(verified[2].1[..5], [1, 8, 2, start + 1, after]);
        let ordinary = reduction(lines(&body.ops(&pair).unwrap()));
        assert_eq!(ordinary.len(), 2);
        assert_eq!(ordinary[0].1[..5], [2, 8, 2, start, after]);
    }
}
