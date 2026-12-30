#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Wave {
    pub keys: u64,
    pub count: u32,
    pub mma: (u32, u32),
    pub scalar: (u32, u32),
}

pub(super) struct Waves {
    waves: [Wave; 32],
    len: usize,
}

impl Waves {
    pub(super) fn as_slice(&self) -> &[Wave] {
        &self.waves[..self.len]
    }
}

pub(super) fn plan(
    rows: u32,
    active: u32,
    total_pairs: u32,
    mut entry: impl FnMut(u32) -> Option<(u32, u32, u32)>,
) -> Result<Waves, &'static str> {
    if active == 0 || active > 256 || total_pairs != rows * 8 {
        return Err("invalid compact prefill dimensions");
    }
    let mut previous = None;
    let mut first = 0u32;
    let mut mma = 0;
    let mut scalar = 0;
    let mut waves = Waves {
        waves: [Wave::default(); 32],
        len: 0,
    };
    for index in 0..active {
        let (key, pair, span) = entry(index).ok_or("missing compact prefill span")?;
        if key >= 256
            || previous.is_some_and(|old| key <= old)
            || span == 0
            || pair != first
            || span > rows
            || first.checked_add(span).is_none_or(|end| end > total_pairs)
        {
            return Err("invalid compact prefill span");
        }
        previous = Some(key);
        first += span;
        if index & 7 == 0 {
            waves.waves[waves.len] = Wave {
                keys: 0,
                count: 0,
                mma: (mma, 0),
                scalar: (scalar, 0),
            };
            waves.len += 1;
        }
        let wave = &mut waves.waves[waves.len - 1];
        wave.keys |= u64::from(key) << (wave.count * 8);
        wave.count += 1;
        if span >= 8 {
            let tiles = span.div_ceil(16);
            wave.mma.1 += tiles;
            mma += tiles;
        } else {
            wave.scalar.1 += 1;
            scalar += 1;
        }
    }
    if first != total_pairs {
        return Err("incomplete compact prefill spans");
    }
    for wave in &mut waves.waves[..waves.len] {
        wave.scalar.0 += mma;
    }
    Ok(waves)
}
