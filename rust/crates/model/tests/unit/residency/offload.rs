use super::*;

const MIB: u64 = 1 << 20;

fn object(name: &str, bytes: u64, stageable: bool) -> WeightObject<'_> {
    WeightObject {
        name,
        bytes,
        stageable,
        nvfp4: true,
    }
}

fn names(selected: &[usize], objects: &[WeightObject<'_>]) -> Vec<String> {
    selected.iter().map(|index| objects[*index].name.to_owned()).collect()
}

#[test]
fn layer_objects_are_found_by_their_name() {
    assert_eq!(layer_object("text/layers/12/mlp/down"), Some((12, "mlp/down")));
    assert_eq!(layer_object("text/layers/x/mlp/down"), None);
    assert_eq!(layer_object("text/layers//mlp/down"), None);
    assert_eq!(layer_object("text/layers/3"), None);
    assert_eq!(layer_object("mtp/layer/mlp/down"), None);
    assert!(!mapped("text/draft_head"));
    assert!(mapped(EMBEDDING) && mapped(OUTPUT_HEAD));
}

/// The reference planner's weight selection over a small table: 4 layers of a 10-byte and a 100-byte family, an
/// embedding of 500 and a head of 700.
#[test]
fn the_embedding_goes_first_then_the_smallest_projections() {
    let names_of: Vec<String> = (0..4)
        .flat_map(|layer| {
            [
                format!("text/layers/{layer}/gdn/query_key"),
                format!("text/layers/{layer}/mlp/down"),
            ]
        })
        .collect();
    let mut objects = vec![object(EMBEDDING, 500, false), object(OUTPUT_HEAD, 700, false)];
    for (position, name) in names_of.iter().enumerate() {
        objects.push(object(name, if position % 2 == 0 { 10 } else { 100 }, true));
    }
    let selector = Selector::new(&objects);
    assert_eq!(selector.select(0), Vec::<usize>::new());
    assert_eq!(names(&selector.select(500), &objects), [EMBEDDING]);
    assert_eq!(
        names(&selector.select(500 + 40 + 150), &objects),
        [
            EMBEDDING,
            "text/layers/0/gdn/query_key",
            "text/layers/1/gdn/query_key",
            "text/layers/2/gdn/query_key",
            "text/layers/3/gdn/query_key",
            "text/layers/0/mlp/down",
            "text/layers/2/mlp/down",
        ]
    );
    let everything = selector.select(1 << 40);
    assert_eq!(everything.len(), 9);
    assert!(!names(&everything, &objects).contains(&OUTPUT_HEAD.to_owned()));
}

#[test]
fn the_last_family_is_spread_evenly_over_the_layers() {
    // 8 layers of 10 bytes: 30 bytes take 3 of them, at index * 8 / 3 = 0, 2 and 5.
    let layer_names: Vec<String> = (0..8).map(|layer| format!("text/layers/{layer}/mlp/down")).collect();
    let objects: Vec<WeightObject<'_>> = layer_names.iter().map(|name| object(name, 10, true)).collect();
    let selector = Selector::new(&objects);
    assert_eq!(selector.select(30), [0, 2, 5]);
    assert_eq!(selector.select(25), [0, 2, 5]);
    assert_eq!(selector.select(31), [0, 2, 4, 6]);
    assert_eq!(selector.select(10), [0]);
    assert_eq!(selector.select(80), (0..8).collect::<Vec<_>>());
}

#[test]
fn what_is_not_a_stageable_projection_is_never_selected() {
    let objects = vec![
        object(EMBEDDING, 100, false),
        object("text/layers/0/mlp/down", 10, false),
        object("text/layers/0/mlp/down.suh", 10, true),
        object("text/layers/0/input_norm", 10, true),
        object("mtp/layer/mlp/down", 10, true),
        object("text/draft_head", 10, true),
        object(OUTPUT_HEAD, 10, true),
    ];
    let selector = Selector::new(&objects);
    assert_eq!(selector.select(1 << 30), [0]);
}

#[test]
fn a_layer_of_no_bytes_is_never_selected_and_does_not_set_the_size_of_the_last_family() {
    let layer_names: Vec<String> = (0..4).map(|layer| format!("text/layers/{layer}/mlp/down")).collect();
    let objects: Vec<WeightObject<'_>> = layer_names
        .iter()
        .enumerate()
        .map(|(layer, name)| object(name, if layer == 0 { 0 } else { 10 }, true))
        .collect();
    let selector = Selector::new(&objects);
    assert_eq!(selector.select(10), [1]);
    assert_eq!(selector.select(1 << 20), [1, 2, 3]);
}

/// An artifact of the reference's planner tests: an embedding, a head, and eight layers of a 10 MiB and a 100 MiB
/// projection, a 50 MiB object of the drafter and a 70 MiB draft head that stay.
struct Fixture {
    names: Vec<String>,
    bytes: Vec<u64>,
    stageable: Vec<bool>,
}

impl Fixture {
    fn small() -> Fixture {
        let mut fixture = Fixture {
            names: Vec::new(),
            bytes: Vec::new(),
            stageable: Vec::new(),
        };
        fixture.push(EMBEDDING, 400 * MIB, false);
        fixture.push(OUTPUT_HEAD, 600 * MIB, false);
        for layer in 0..8 {
            fixture.push(&format!("text/layers/{layer}/gdn/query_key"), 10 * MIB, true);
            fixture.push(&format!("text/layers/{layer}/mlp/down"), 100 * MIB, true);
        }
        fixture.push("mtp/input_projection", 50 * MIB, false);
        fixture.push("text/draft_head", 70 * MIB, false);
        fixture
    }

    fn push(&mut self, name: &str, bytes: u64, stageable: bool) {
        self.names.push(name.to_owned());
        self.bytes.push(bytes);
        self.stageable.push(stageable);
    }

    /// Eight layers of every family and an embedding and a head, each `bytes`.
    fn families(bytes: u64) -> Fixture {
        let mut fixture = Fixture {
            names: Vec::new(),
            bytes: Vec::new(),
            stageable: Vec::new(),
        };
        fixture.push(EMBEDDING, bytes, false);
        fixture.push(OUTPUT_HEAD, bytes, false);
        for layer in 0..8 {
            for family in FAMILIES {
                fixture.push(&format!("text/layers/{layer}/{family}"), bytes, true);
            }
        }
        fixture
    }

    fn objects(&self) -> Vec<WeightObject<'_>> {
        (0..self.names.len())
            .map(|index| WeightObject {
                name: &self.names[index],
                bytes: self.bytes[index],
                stageable: self.stageable[index],
                nvfp4: true,
            })
            .collect()
    }

    fn resident(&self) -> u64 {
        self.objects().iter().map(|o| align(o.bytes, ARENA_ALIGNMENT)).sum()
    }
}

const SLOTS: usize = 4;

fn inputs(free: u64) -> OffloadInputs {
    OffloadInputs {
        device_free: free,
        fixed_bytes: 0,
        host_budget: u64::MAX,
        staging_slots: SLOTS,
        window_slots: 2 * SLOTS,
        head_rows: 5,
    }
}

fn need(reach: &Reach) -> u64 {
    reach.resident_bytes + reach.offload.staging_bytes()
}

#[test]
fn nothing_leaves_the_device_when_everything_fits() {
    let fixture = Fixture::small();
    let reach = offload(&fixture.objects(), &inputs(fixture.resident()));
    assert!(reach.fits() && reach.offload.is_empty());
    assert_eq!(reach.resident_bytes, fixture.resident());
    assert_eq!(reach.offload, Offload::default());
}

#[test]
fn the_embedding_and_small_projections_leave_first_when_device_memory_is_short() {
    let fixture = Fixture::small();
    let free = fixture.resident() - 100 * MIB;
    let reach = offload(&fixture.objects(), &inputs(free));
    assert!(reach.fits());
    assert!(reach.offload.holds_on_host(EMBEDDING));
    assert!(!reach.offload.holds_on_host(OUTPUT_HEAD));
    assert!(need(&reach) <= free);
    // A partially offloaded plan is a prefix of the full selection, and never takes the head.
    let objects = fixture.objects();
    let everything = Selector::new(&objects).select(1 << 40);
    let everything = names(&everything, &objects);
    assert!(reach.offload.host.iter().all(|name| everything.contains(name)));
}

#[test]
fn the_output_head_is_mapped_only_when_everything_else_offloadable_is_not_enough() {
    let fixture = Fixture::small();
    // The embedding and every projection leave 880 MiB net of the staging ring: 1000 MiB needs the head too.
    let free = fixture.resident() - 1000 * MIB;
    let reach = offload(&fixture.objects(), &inputs(free));
    assert!(reach.fits());
    assert!(reach.offload.holds_on_host(OUTPUT_HEAD));
    assert!(!reach.offload.holds_on_host("text/draft_head"));
    assert!(reach.offload.disk.is_empty());
    assert_eq!(reach.offload.host.last().map(String::as_str), Some(OUTPUT_HEAD));
    // The head is in the host arena and not in the staging ring.
    assert_eq!(reach.offload.host_arena_bytes, (400 + 600 + 8 * 110) * MIB);
    assert_eq!(reach.offload.staging.unwrap().slot_bytes, 100 * MIB);
    assert!(need(&reach) <= free);
    let too_little = offload(&fixture.objects(), &inputs(fixture.resident() - 2000 * MIB));
    assert!(!too_little.fits());
}

#[test]
fn the_output_head_stays_in_host_memory_when_the_window_sends_earlier_objects_to_disk() {
    let fixture = Fixture::small();
    let mut wanted = inputs(fixture.resident() - 1000 * MIB);
    wanted.host_budget = 1100 * MIB;
    let reach = offload(&fixture.objects(), &wanted);
    assert!(reach.offload.holds_on_host(OUTPUT_HEAD));
    assert!(!reach.offload.holds_on_disk(OUTPUT_HEAD));
    assert!(reach.offload.holds_on_host(EMBEDDING));
}

#[test]
fn an_nvfp4_head_is_not_mapped_when_verification_outgrows_the_decode_kernels() {
    let fixture = Fixture::small();
    let free = fixture.resident() - 1000 * MIB;
    let mut within = inputs(free);
    within.head_rows = MAPPED_HEAD_MAX_ROWS;
    assert!(offload(&fixture.objects(), &within).offload.holds_on_host(OUTPUT_HEAD));
    let mut beyond = inputs(free);
    beyond.head_rows = MAPPED_HEAD_MAX_ROWS + 1;
    let reach = offload(&fixture.objects(), &beyond);
    assert!(!reach.offload.holds_on_host(OUTPUT_HEAD));
    assert!(!reach.fits());
    // A head that is not NVFP4 is mapped at any row count.
    let mut objects = fixture.objects();
    objects[1].nvfp4 = false;
    let reach = offload(&objects, &beyond);
    assert!(reach.offload.holds_on_host(OUTPUT_HEAD) && reach.fits());
}

#[test]
fn the_staging_slots_are_a_setting() {
    let fixture = Fixture::small();
    let mut one = inputs(fixture.resident() - 500 * MIB);
    one.staging_slots = 1;
    assert_eq!(offload(&fixture.objects(), &one).offload.staging.unwrap().slots, 1);
    let mut eight = inputs(fixture.resident() - 500 * MIB);
    eight.staging_slots = 8;
    let ring = offload(&fixture.objects(), &eight).offload.staging.unwrap();
    assert_eq!(ring.slots, 8);
    let four = offload(&fixture.objects(), &inputs(fixture.resident() - 500 * MIB))
        .offload
        .staging
        .unwrap();
    assert_eq!((four.slots, four.slot_bytes), (4, ring.slot_bytes));
}

#[test]
fn weights_beyond_the_host_budget_go_to_disk_in_selection_order() {
    let fixture = Fixture::families(16 * MIB);
    let objects = fixture.objects();
    let free = fixture.resident() - 200 * MIB;
    let mut wanted = inputs(free);
    wanted.host_budget = 256 * MIB;
    let reach = offload(&objects, &wanted);
    assert!(reach.fits());
    assert!(!reach.offload.disk.is_empty());
    assert!(reach.offload.holds_on_host(EMBEDDING));
    assert!(reach.host_bytes() <= 256 * MIB);
    let window = reach.offload.window.unwrap();
    assert_eq!(window.slots, 2 * SLOTS);
    assert_eq!(window.bytes(), 8 * (16 * MIB + HOST_ALIGNMENT));
    let host_bytes: u64 = objects
        .iter()
        .filter(|object| reach.offload.holds_on_host(object.name))
        .map(|object| align(object.bytes, HOST_ALIGNMENT))
        .sum();
    assert_eq!(host_bytes, reach.offload.host_arena_bytes);
    let order = Selector::new(&objects).select(u64::MAX >> 1);
    let order = names(&order, &objects);
    let position = |name: &String| order.iter().position(|other| other == name).unwrap();
    let last_host = reach.offload.host.iter().map(position).max().unwrap();
    let first_disk = reach.offload.disk.iter().map(position).min().unwrap();
    assert!(last_host < first_disk);
    assert!(reach.offload.disk.iter().all(|name| !reach.offload.holds_on_host(name)));
    assert!(need(&reach) <= free);
}

#[test]
fn the_device_ring_holds_the_largest_host_or_disk_tensor() {
    let fixture = Fixture::families(16 * MIB);
    let objects = fixture.objects();
    let free = fixture.resident() - 200 * MIB;
    let mut limited = inputs(free);
    limited.host_budget = 256 * MIB;
    let disk = offload(&objects, &limited);
    let host = offload(&objects, &inputs(free));
    // The same device need: every offloaded tensor is staged through the same ring, whichever tier holds it.
    assert_eq!(need(&disk), need(&host));
    let mut offloaded = disk.offload.host.clone();
    offloaded.extend(disk.offload.disk.clone());
    assert_eq!(host.offload.host, offloaded);
}

#[test]
fn a_window_that_does_not_fit_the_host_budget_is_refused() {
    let fixture = Fixture::families(16 * MIB);
    let mut wanted = inputs(fixture.resident() - 200 * MIB);
    wanted.host_budget = 32 * MIB;
    let reach = offload(&fixture.objects(), &wanted);
    assert!(!reach.fits());
    assert!(reach.host_bytes() > 32 * MIB);
}

#[test]
fn an_embedding_beyond_the_host_budget_is_refused() {
    let fixture = Fixture::families(16 * MIB);
    let mut wanted = inputs(fixture.resident() - 200 * MIB);
    wanted.host_budget = 8 * MIB;
    let reach = offload(&fixture.objects(), &wanted);
    assert!(!reach.fits());
    assert!(!reach.offload.holds_on_disk(EMBEDDING));
}

#[test]
fn unlimited_host_memory_needs_no_disk() {
    let fixture = Fixture::families(16 * MIB);
    let reach = offload(&fixture.objects(), &inputs(fixture.resident() - 200 * MIB));
    assert!(reach.fits());
    assert!(!reach.offload.host.is_empty());
    assert!(reach.offload.disk.is_empty());
    assert_eq!(reach.offload.window, None);
}

#[test]
fn a_host_budget_that_holds_the_selection_needs_no_window() {
    let fixture = Fixture::families(16 * MIB);
    let objects = fixture.objects();
    let free = fixture.resident() - 200 * MIB;
    let unlimited = offload(&objects, &inputs(free));
    let mut exact = inputs(free);
    exact.host_budget = unlimited.offload.host_arena_bytes;
    let reach = offload(&objects, &exact);
    assert!(reach.fits());
    assert_eq!(unlimited.offload.host, reach.offload.host);
    assert!(reach.offload.disk.is_empty());
    assert_eq!(reach.offload.window, None);
}

#[test]
fn the_host_arena_is_planned_as_it_is_allocated() {
    // Objects of 5000 bytes take 8192 of the arena, each at a block boundary: planning their payload alone would
    // under-count the pinned bytes the load allocates.
    let mut fixture = Fixture {
        names: Vec::new(),
        bytes: Vec::new(),
        stageable: Vec::new(),
    };
    fixture.push(EMBEDDING, 5000, false);
    fixture.push("text/layers/0/mlp/down", 5000, true);
    let objects = fixture.objects();
    let free = fixture.resident() - 5000;
    let reach = offload(&objects, &inputs(free));
    assert!(reach.offload.holds_on_host(EMBEDDING));
    assert_eq!(reach.offload.host_arena_bytes, 8192 * reach.offload.host.len() as u64);
    let mut tight = inputs(free);
    tight.host_budget = 5000 * reach.offload.host.len() as u64;
    assert!(!offload(&objects, &tight).host_fits);
}
