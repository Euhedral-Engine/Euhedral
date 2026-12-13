//! Where each part of the parameters lies in the state files. A file is a header, then sections in a fixed order, each
//! cut into pieces of at most a chunk so that no piece is larger than the lane reads at once.
//!
//! The state file (`resume.bin`) holds, for every parameter in order, its values, its first and its second moment, then every parameter's gradient: a state taken between two
//! updates has gradients that the next update needs. The best file holds the values only.

use crate::mtp::Parameter;
use crate::resume::HEADER;

/// One of the four arrays a parameter has on the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Values,
    First,
    Second,
    Gradient,
}

/// Which file a layout is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum File {
    /// Everything a run continues from.
    State,
    /// The best parameters: their values.
    Best,
}

/// A piece of one parameter's array and where it lies in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub parameter: usize,
    pub part: Part,
    /// The bytes into the array where the piece starts.
    pub inside: u64,
    /// The offset of the piece in the file.
    pub offset: u64,
    pub bytes: usize,
}

/// The pieces of `file` for parameters of `counts` floats each, none larger than `chunk` bytes, in file order.
pub fn pieces(file: File, counts: &[u64], chunk: usize) -> Vec<Piece> {
    let mut order: Vec<(usize, Part)> = Vec::new();
    match file {
        File::State => {
            for parameter in 0..counts.len() {
                order.extend([Part::Values, Part::First, Part::Second].map(|part| (parameter, part)));
            }
            order.extend((0..counts.len()).map(|parameter| (parameter, Part::Gradient)));
        }
        File::Best => order.extend((0..counts.len()).map(|parameter| (parameter, Part::Values))),
    }
    let (mut offset, mut out) = (HEADER, Vec::new());
    for (parameter, part) in order {
        let total = 4 * counts[parameter];
        let mut inside = 0;
        while inside < total {
            let bytes = (total - inside).min(chunk as u64) as usize;
            out.push(Piece {
                parameter,
                part,
                inside,
                offset,
                bytes,
            });
            inside += bytes as u64;
            offset += bytes as u64;
        }
    }
    out
}

/// A piece of a file with the device address of the bytes it holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placed {
    pub piece: Piece,
    pub address: u64,
}

/// Where the device keeps the bytes of `piece`.
pub fn address(parameters: &[Parameter], piece: &Piece) -> u64 {
    let parameter = &parameters[piece.parameter];
    let base = match piece.part {
        Part::Values => parameter.values,
        Part::First => parameter.first,
        Part::Second => parameter.second,
        Part::Gradient => parameter.gradient,
    };
    base + piece.inside
}

/// The pieces of `file` for `parameters`, none larger than `chunk` bytes, with their device addresses.
pub fn place(parameters: &[Parameter], file: File, chunk: usize) -> Vec<Placed> {
    let counts: Vec<u64> = parameters.iter().map(Parameter::count).collect();
    pieces(file, &counts, chunk)
        .into_iter()
        .map(|piece| Placed {
            piece,
            address: address(parameters, &piece),
        })
        .collect()
}

#[cfg(test)]
#[path = "../../../tests/unit/mtp/train/state.rs"]
mod tests;
