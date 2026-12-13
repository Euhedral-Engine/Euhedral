//! The shared libraries a native binary imports, read from its headers: the `DT_NEEDED` names of an ELF64 file and the
//! import directory of a PE32+ file. `cargo xtask native-verify` uses it to prove that a product asks for the runtime
//! of its own platform. Every read is bounds-checked: a truncated or foreign file is refused with the offset named.

use std::collections::BTreeSet;

use crate::native::Platform;

const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
const ELF_CLASS_64: u8 = 2;
const ELF_LITTLE_ENDIAN: u8 = 1;
const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const DT_NEEDED: u64 = 1;
const DT_STRTAB: u64 = 5;
const DYNAMIC_ENTRY: usize = 16;
const PE_OPTIONAL_MAGIC_64: u16 = 0x20b;
const PE_IMPORT_DIRECTORY_AT: usize = 120;
const PE_SECTION_HEADER: usize = 40;
const PE_IMPORT_DESCRIPTOR: usize = 20;

/// The library names `data` imports, for the binary format of `platform`.
pub(crate) fn binary_imports(data: &[u8], platform: Platform) -> Result<BTreeSet<String>, String> {
    match platform {
        Platform::Linux => elf_imports(data),
        Platform::Windows => pe_imports(data),
    }
}

/// Little-endian reads that refuse to run past the end.
struct Bytes<'a>(&'a [u8]);

impl Bytes<'_> {
    fn take<const N: usize>(&self, at: usize) -> Result<[u8; N], String> {
        at.checked_add(N)
            .and_then(|end| self.0.get(at..end))
            .and_then(|slice| slice.try_into().ok())
            .ok_or_else(|| format!("truncated binary: {N} bytes at offset {at} of {}", self.0.len()))
    }

    fn u16(&self, at: usize) -> Result<u16, String> {
        self.take(at).map(u16::from_le_bytes)
    }

    fn u32(&self, at: usize) -> Result<u32, String> {
        self.take(at).map(u32::from_le_bytes)
    }

    fn u64(&self, at: usize) -> Result<u64, String> {
        self.take(at).map(u64::from_le_bytes)
    }

    /// An offset stored as 64 bits, as an index into this file.
    fn index(&self, at: usize) -> Result<usize, String> {
        let value = self.u64(at)?;
        usize::try_from(value).map_err(|_| format!("offset {value} at {at} does not fit the address space"))
    }

    /// The NUL-terminated ASCII name at `at`.
    fn name(&self, at: usize) -> Result<String, String> {
        let tail = self
            .0
            .get(at..)
            .ok_or_else(|| format!("import name offset {at} is outside the {}-byte file", self.0.len()))?;
        let length = tail.iter().position(|&byte| byte == 0).unwrap_or(tail.len());
        Ok(String::from_utf8_lossy(&tail[..length]).into_owned())
    }
}

/// A `PT_LOAD` segment: where its bytes sit in the file and at which address they are mapped.
struct Segment {
    file_offset: usize,
    address: u64,
    size: u64,
}

fn elf_imports(data: &[u8]) -> Result<BTreeSet<String>, String> {
    let bytes = Bytes(data);
    let identity: [u8; 6] = bytes.take(0)?;
    if identity[..4] != ELF_MAGIC || identity[4] != ELF_CLASS_64 || identity[5] != ELF_LITTLE_ENDIAN {
        return Err("not a little-endian ELF64 file".to_string());
    }
    let table = bytes.index(32)?;
    let entry_size = usize::from(bytes.u16(54)?);
    let count = usize::from(bytes.u16(56)?);
    let mut segments = Vec::new();
    let mut dynamic = None;
    for index in 0..count {
        let entry = index
            .checked_mul(entry_size)
            .and_then(|offset| offset.checked_add(table))
            .ok_or("ELF program header table overflows")?;
        match bytes.u32(entry)? {
            PT_LOAD => segments.push(Segment {
                file_offset: bytes.index(entry + 8)?,
                address: bytes.u64(entry + 16)?,
                size: bytes.u64(entry + 32)?,
            }),
            PT_DYNAMIC => dynamic = Some((bytes.index(entry + 8)?, bytes.index(entry + 32)?)),
            _ => {}
        }
    }
    let (dynamic_at, dynamic_length) = dynamic
        .filter(|&(_, length)| length > 0)
        .ok_or("missing ELF dynamic section")?;
    let entries = (0..dynamic_length)
        .step_by(DYNAMIC_ENTRY)
        .map(|position| Ok((bytes.u64(dynamic_at + position)?, bytes.u64(dynamic_at + position + 8)?)))
        .collect::<Result<Vec<_>, String>>()?;
    let table_address = entries
        .iter()
        .find_map(|&(tag, value)| (tag == DT_STRTAB).then_some(value))
        .ok_or("missing ELF dynamic string table")?;
    let strings = segments
        .iter()
        .find(|segment| table_address >= segment.address && table_address - segment.address < segment.size)
        .and_then(|segment| {
            usize::try_from(table_address - segment.address)
                .ok()?
                .checked_add(segment.file_offset)
        })
        .ok_or_else(|| format!("unmapped ELF import address {table_address}"))?;
    entries
        .iter()
        .filter(|&&(tag, _)| tag == DT_NEEDED)
        .map(|&(_, name)| {
            let name = usize::try_from(name).map_err(|_| format!("import name offset {name} is too large"))?;
            bytes.name(strings.checked_add(name).ok_or("ELF import name offset overflows")?)
        })
        .collect()
}

fn pe_imports(data: &[u8]) -> Result<BTreeSet<String>, String> {
    let bytes = Bytes(data);
    if bytes.take::<2>(0)? != *b"MZ" {
        return Err("not a PE file: missing MZ signature".to_string());
    }
    let pe = usize::try_from(bytes.u32(0x3c)?).map_err(|_| "PE header offset is too large".to_string())?;
    if bytes.take::<4>(pe)? != *b"PE\0\0" {
        return Err(format!("not a PE file: missing PE signature at offset {pe}"));
    }
    let coff = pe + 4;
    let optional = coff + 20;
    let magic = bytes.u16(optional)?;
    if magic != PE_OPTIONAL_MAGIC_64 {
        return Err(format!(
            "expected a PE32+ image (0x20b), found optional header magic {magic:#x}"
        ));
    }
    let import_rva = bytes.u32(optional + PE_IMPORT_DIRECTORY_AT)?;
    let sections = optional + usize::from(bytes.u16(coff + 16)?);
    let section_count = usize::from(bytes.u16(coff + 2)?);
    let file_offset = |rva: u32| -> Result<usize, String> {
        for index in 0..section_count {
            let section = sections + index * PE_SECTION_HEADER;
            let address = bytes.u32(section + 12)?;
            let size = bytes.u32(section + 8)?.min(bytes.u32(section + 16)?);
            if rva >= address && rva - address < size {
                let raw = usize::try_from(bytes.u32(section + 20)?).map_err(|_| "PE section offset is too large")?;
                return Ok(raw + usize::try_from(rva - address).map_err(|_| "PE RVA is too large")?);
            }
        }
        Err(format!("unmapped PE import RVA {rva}"))
    };
    let mut imports = BTreeSet::new();
    let mut descriptor = file_offset(import_rva)?;
    // The directory ends with an all-zero descriptor.
    loop {
        let mut empty = true;
        for word in 0..5 {
            empty &= bytes.u32(descriptor + word * 4)? == 0;
        }
        if empty {
            break;
        }
        imports.insert(bytes.name(file_offset(bytes.u32(descriptor + 12)?)?)?);
        descriptor += PE_IMPORT_DESCRIPTOR;
    }
    Ok(imports)
}

#[cfg(test)]
#[path = "../tests/unit/imports.rs"]
pub(crate) mod tests;
