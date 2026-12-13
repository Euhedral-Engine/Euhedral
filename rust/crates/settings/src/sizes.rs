//! Sizes (`4GiB`, `700MiB`, plain bytes) and durations (`10s`, `30m`, `1000ms`).

use std::fmt;
use std::time::Duration;

/// A size in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ByteSize(pub u64);

impl ByteSize {
    /// The size in bytes.
    pub const fn bytes(self) -> u64 {
        self.0
    }

    /// A size of `mebibytes` MiB.
    pub const fn mib(mebibytes: u64) -> Self {
        Self(mebibytes << 20)
    }

    /// A size of `gibibytes` GiB.
    pub const fn gib(gibibytes: u64) -> Self {
        Self(gibibytes << 30)
    }

    /// Parses a whole number with an optional binary unit (`B`, `KiB`, `MiB`, `GiB`, `TiB`); no unit means bytes.
    pub fn parse(text: &str) -> Result<Self, String> {
        let text = text.trim();
        let digits_end = text.find(|c: char| !c.is_ascii_digit()).unwrap_or(text.len());
        let (digits, unit) = text.split_at(digits_end);
        let shift = match unit.trim_start() {
            "" | "B" => 0,
            "KiB" => 10,
            "MiB" => 20,
            "GiB" => 30,
            "TiB" => 40,
            _ => return Err(format!("not a size (whole number, optional B/KiB/MiB/GiB/TiB): {text}")),
        };
        if digits.is_empty() {
            return Err(format!("not a size (whole number, optional B/KiB/MiB/GiB/TiB): {text}"));
        }
        // A size fits in a signed 64-bit count of bytes.
        let value: u64 = digits
            .parse::<i64>()
            .map_err(|_| format!("number too large: {text}"))?
            .unsigned_abs();
        if value > (i64::MAX as u64) >> shift {
            return Err(format!("size too large: {text}"));
        }
        Ok(Self(value << shift))
    }
}

impl fmt::Display for ByteSize {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}B", self.0)
    }
}

/// Parses a whole number with a unit (`ms`, `s`, `m`, `h`); a bare `0` is zero.
pub fn parse_duration(text: &str) -> Result<Duration, String> {
    let text = text.trim();
    if text == "0" {
        return Ok(Duration::ZERO);
    }
    let invalid = || format!("not a duration (whole number with ms/s/m/h): {text}");
    let digits_end = text.find(|c: char| !c.is_ascii_digit()).unwrap_or(text.len());
    let (digits, unit) = text.split_at(digits_end);
    if digits.is_empty() {
        return Err(invalid());
    }
    // The count and the seconds it makes fit in a signed 64-bit integer.
    let value: i64 = digits.parse().map_err(|_| format!("number too large: {text}"))?;
    let too_large = || format!("duration too large: {text}");
    let seconds = |factor: i64| {
        let seconds = value.checked_mul(factor).ok_or_else(too_large)?;
        Ok(Duration::from_secs(seconds.unsigned_abs()))
    };
    match unit.trim_start() {
        "ms" => Ok(Duration::from_millis(value.unsigned_abs())),
        "s" => seconds(1),
        "m" => seconds(60),
        "h" => seconds(3600),
        _ => Err(invalid()),
    }
}

#[cfg(test)]
#[path = "../tests/unit/sizes.rs"]
mod tests;
