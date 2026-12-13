use std::iter::once;

use super::*;

const BASE: u64 = 0x40_0000;

/// A minimal ELF64 shared object: one `PT_LOAD` over the whole file, a `PT_DYNAMIC` with the needed names.
pub(crate) fn elf(needed: &[&str]) -> Vec<u8> {
    let strings: Vec<u8> = once(0u8)
        .chain(needed.iter().flat_map(|name| name.bytes().chain([0])))
        .collect();
    let headers = 64 + 2 * 56;
    let dynamic_at = headers + strings.len();
    let mut offsets = Vec::new();
    let mut at = 1u64;
    for name in needed {
        offsets.push(at);
        at += name.len() as u64 + 1;
    }
    let dynamic_length = (needed.len() + 2) * DYNAMIC_ENTRY;
    let total = dynamic_at + dynamic_length;
    let mut file = vec![0u8; total];
    file[..4].copy_from_slice(&ELF_MAGIC);
    file[4] = ELF_CLASS_64;
    file[5] = ELF_LITTLE_ENDIAN;
    file[32..40].copy_from_slice(&64u64.to_le_bytes());
    file[54..56].copy_from_slice(&56u16.to_le_bytes());
    file[56..58].copy_from_slice(&2u16.to_le_bytes());
    let load = 64;
    file[load..load + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
    file[load + 16..load + 24].copy_from_slice(&BASE.to_le_bytes());
    file[load + 32..load + 40].copy_from_slice(&(total as u64).to_le_bytes());
    let dynamic = load + 56;
    file[dynamic..dynamic + 4].copy_from_slice(&PT_DYNAMIC.to_le_bytes());
    file[dynamic + 8..dynamic + 16].copy_from_slice(&(dynamic_at as u64).to_le_bytes());
    file[dynamic + 32..dynamic + 40].copy_from_slice(&(dynamic_length as u64).to_le_bytes());
    file[headers..dynamic_at].copy_from_slice(&strings);
    let mut entries = vec![(DT_STRTAB, BASE + headers as u64)];
    entries.extend(offsets.into_iter().map(|offset| (DT_NEEDED, offset)));
    for (index, (tag, value)) in entries.into_iter().enumerate() {
        let entry = dynamic_at + index * DYNAMIC_ENTRY;
        file[entry..entry + 8].copy_from_slice(&tag.to_le_bytes());
        file[entry + 8..entry + 16].copy_from_slice(&value.to_le_bytes());
    }
    file
}

/// A minimal PE32+ image: one section mapped at RVA 0x1000 holding an import directory with the given names.
pub(crate) fn pe(imports: &[&str]) -> Vec<u8> {
    let (pe_at, optional_size, raw) = (0x40usize, 240usize, 0x200usize);
    let directory = (imports.len() + 1) * PE_IMPORT_DESCRIPTOR;
    let mut names = Vec::new();
    let mut name_rvas = Vec::new();
    for name in imports {
        name_rvas.push(0x1000 + directory + names.len());
        names.extend(name.bytes().chain([0]));
    }
    let mut file = vec![0u8; raw + directory + names.len()];
    file[..2].copy_from_slice(b"MZ");
    file[0x3c..0x40].copy_from_slice(&(pe_at as u32).to_le_bytes());
    file[pe_at..pe_at + 4].copy_from_slice(b"PE\0\0");
    let coff = pe_at + 4;
    file[coff + 2..coff + 4].copy_from_slice(&1u16.to_le_bytes());
    file[coff + 16..coff + 18].copy_from_slice(&(optional_size as u16).to_le_bytes());
    let optional = coff + 20;
    file[optional..optional + 2].copy_from_slice(&PE_OPTIONAL_MAGIC_64.to_le_bytes());
    file[optional + PE_IMPORT_DIRECTORY_AT..optional + PE_IMPORT_DIRECTORY_AT + 4]
        .copy_from_slice(&0x1000u32.to_le_bytes());
    let section = optional + optional_size;
    let size = (directory + names.len()) as u32;
    file[section + 8..section + 12].copy_from_slice(&size.to_le_bytes());
    file[section + 12..section + 16].copy_from_slice(&0x1000u32.to_le_bytes());
    file[section + 16..section + 20].copy_from_slice(&size.to_le_bytes());
    file[section + 20..section + 24].copy_from_slice(&(raw as u32).to_le_bytes());
    for (index, rva) in name_rvas.into_iter().enumerate() {
        let descriptor = raw + index * PE_IMPORT_DESCRIPTOR;
        file[descriptor + 12..descriptor + 16].copy_from_slice(&(rva as u32).to_le_bytes());
    }
    file[raw + directory..].copy_from_slice(&names);
    file
}

fn set(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|name| (*name).to_string()).collect()
}

#[test]
fn an_elf_reports_its_needed_libraries() {
    let data = elf(&["libcudart.so.13", "libcuda.so.1"]);
    assert_eq!(
        binary_imports(&data, Platform::Linux),
        Ok(set(&["libcuda.so.1", "libcudart.so.13"]))
    );
}

#[test]
fn a_pe_reports_its_imported_dlls() {
    let data = pe(&["cudart64_13.dll", "nvcuda.dll"]);
    assert_eq!(
        binary_imports(&data, Platform::Windows),
        Ok(set(&["cudart64_13.dll", "nvcuda.dll"]))
    );
}

#[test]
fn a_pe_read_as_elf_and_an_elf_read_as_pe_are_refused() {
    assert!(binary_imports(&pe(&["nvcuda.dll"]), Platform::Linux).is_err());
    assert!(binary_imports(&elf(&["libcuda.so.1"]), Platform::Windows).is_err());
}

#[test]
fn a_truncated_elf_is_refused_with_the_offset() {
    let data = elf(&["libcuda.so.1"]);
    let error = binary_imports(&data[..data.len() - 20], Platform::Linux).expect_err("truncated");
    assert!(error.contains("truncated binary"), "{error}");
}

#[test]
fn a_truncated_pe_is_refused() {
    let data = pe(&["nvcuda.dll"]);
    assert!(binary_imports(&data[..0x150], Platform::Windows).is_err());
}

#[test]
fn an_elf_without_a_dynamic_section_is_refused() {
    let mut data = elf(&["libcuda.so.1"]);
    data[64 + 56..64 + 56 + 4].copy_from_slice(&0u32.to_le_bytes());
    let error = binary_imports(&data, Platform::Linux).expect_err("no dynamic section");
    assert!(error.contains("dynamic section"), "{error}");
}
