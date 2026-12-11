//! The raw handle of an open file, as `AsyncIo` takes it.

use euhedral_io::{OwnedFile, RawFile};

/// The raw handle `AsyncIo` reads from. The handle is borrowed: it is valid while `file` is open.
#[cfg(unix)]
pub fn raw_file(file: &OwnedFile) -> RawFile {
    use std::os::fd::AsRawFd;

    file.as_raw_fd()
}

/// The raw handle `AsyncIo` reads from. The handle is borrowed: it is valid while `file` is open.
#[cfg(windows)]
pub fn raw_file(file: &OwnedFile) -> RawFile {
    use std::os::windows::io::AsRawHandle;

    file.as_raw_handle()
}
