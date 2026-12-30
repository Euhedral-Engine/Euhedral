//! Holds a model artifact against change while an engine serves it, and makes Euhedral's own writers refuse one that is
//! held. This is the one module of the crate that opens files; every other module parses bytes the caller supplies.
//!
//! The engine trusts the bytes of the file it serves and checks no checksum (the file must therefore not change under
//! it). [`ArtifactGuard`] is the engine's own handle on the file, taken at the start of the engine's build and kept for
//! its whole life: it holds the file's shared lock. Every later open of the artifact is checked against that handle
//! ([`ArtifactGuard::admit`]): a path that now names another file (a rename or replace after the lock) is refused, so the
//! engine never reads a file it does not hold. On Windows it is also opened without write or delete sharing, so another
//! program's write, rename or delete of the file fails at its open. On Unix the lock is advisory: a program that does
//! not look at it can still write the file (no unprivileged mandatory lock exists), but Euhedral's writers do, through
//! [`WriteClaim`]; a delete or rename only moves the name, and the engine keeps the file it holds (its later opens of
//! the name are refused).
//!
//! [`WriteClaim`] is the writers' side: before it writes an artifact, a tool takes the exclusive lock on the target,
//! which fails while any engine holds it, and keeps it until the write has ended.

use std::fs::{File, OpenOptions, TryLockError, symlink_metadata};
use std::io;
use std::path::{Path, PathBuf};

use same_file::Handle;

/// Why a file could not be held, or claimed for writing.
#[derive(Debug, thiserror::Error)]
pub enum GuardError {
    /// A running engine holds the file (or, for a guard, a writer has it).
    #[error("{} is held by a running engine or a running writer: stop it before using this file", path.display())]
    Held { path: PathBuf },
    /// The engine holds no file of this path: it was asked to admit an open of a file it never held.
    #[error("{} is not a file the engine holds", path.display())]
    NotHeld { path: PathBuf },
    /// The path names another file than the one held: it was renamed over or replaced.
    #[error("{} is not the file the engine holds: it was renamed or replaced while the engine started", path.display())]
    Replaced { path: PathBuf },
    /// The file could not be opened (it is missing or unreadable): the file's own error, not a refusal of the lock.
    #[error("cannot open {}: {source}", path.display())]
    Open {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    /// The file could not be locked or compared: the file system may not support file locks.
    #[error("cannot lock {}: {source}", path.display())]
    Lock {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
}

/// The engine's hold on an artifact file: the shared lock, on a handle of its own, until it is dropped.
#[derive(Debug)]
pub struct ArtifactGuard {
    /// The path the guard was taken on, which every later open of the artifact names.
    path: PathBuf,
    /// Kept open for the lock; compared with, never read.
    file: File,
}

impl ArtifactGuard {
    /// Holds `path`. Blocking: call it at startup, before the other opens of the file. Two guards of one file coexist.
    /// A file that cannot be opened ([`GuardError::Open`]) or a file system without locks ([`GuardError::Lock`]) is
    /// refused with the path and the error: the engine does not run on a file it cannot hold. A path that names another file once the lock is taken (a writer renamed
    /// its output over it between the open and the lock) is refused as [`GuardError::Replaced`].
    #[allow(
        clippy::disallowed_methods,
        reason = "no-wait, blocking I/O: one open and one lock at startup, before any frame runs"
    )]
    pub fn hold(path: &Path) -> Result<ArtifactGuard, GuardError> {
        let mut options = OpenOptions::new();
        options.read(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            // Others may read the file and nothing else: no write handle and no delete or rename while this lives.
            const FILE_SHARE_READ: u32 = 0x1;
            options.share_mode(FILE_SHARE_READ);
        }
        let file = options.open(path).map_err(|source| {
            #[cfg(windows)]
            {
                const ERROR_SHARING_VIOLATION: i32 = 32;
                if source.raw_os_error() == Some(ERROR_SHARING_VIOLATION) {
                    return GuardError::Held {
                        path: path.to_path_buf(),
                    };
                }
            }
            GuardError::Open {
                path: path.to_path_buf(),
                source,
            }
        })?;
        Self::lock_opened(path, file)
    }

    /// Locks `file`, opened on `path`, and confirms the name still names it: the second half of [`hold`](Self::hold).
    #[allow(
        clippy::disallowed_methods,
        reason = "no-wait, blocking I/O: one open of the name the hold confirms, at startup, before any frame runs"
    )]
    fn lock_opened(path: &Path, file: File) -> Result<ArtifactGuard, GuardError> {
        let lock_error = |source| GuardError::Lock {
            path: path.to_path_buf(),
            source,
        };
        match file.try_lock_shared() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => {
                return Err(GuardError::Held {
                    path: path.to_path_buf(),
                });
            }
            Err(TryLockError::Error(source)) => return Err(lock_error(source)),
        }
        let guard = ArtifactGuard {
            path: path.to_path_buf(),
            file,
        };
        // After the lock: a name that was replaced before it took effect names a file nobody holds.
        let named = File::open(path).map_err(|source| GuardError::Open {
            path: path.to_path_buf(),
            source,
        })?;
        guard.admit(&named)?;
        Ok(guard)
    }

    /// The path the guard holds.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Admits `opened`, a handle the engine opened on [`path`](Self::path), when it is the file the guard holds, and
    /// refuses it as [`GuardError::Replaced`] when the name has come to name another file since the lock.
    pub fn admit(&self, opened: &File) -> Result<(), GuardError> {
        let identity = |source| GuardError::Lock {
            path: self.path.clone(),
            source,
        };
        let same = same_file(&self.file, opened).map_err(identity)?;
        match same {
            true => Ok(()),
            false => Err(GuardError::Replaced {
                path: self.path.clone(),
            }),
        }
    }
}

/// Admits `opened`, the engine's open of `path`, against the guard of `path` among `guards`: it must be the file held. A
/// path no guard holds is refused as [`GuardError::NotHeld`].
pub fn admit_held(guards: &[ArtifactGuard], path: &Path, opened: &File) -> Result<(), GuardError> {
    match guards.iter().find(|guard| guard.path() == path) {
        Some(guard) => guard.admit(opened),
        None => Err(GuardError::NotHeld {
            path: path.to_path_buf(),
        }),
    }
}

/// Whether both handles are the same file: the same device and index (the volume and file index on Windows).
fn same_file(first: &File, second: &File) -> io::Result<bool> {
    let first = Handle::from_file(first.try_clone()?)?;
    let second = Handle::from_file(second.try_clone()?)?;
    Ok(first == second)
}

/// A writer's exclusive lock on the artifact it is about to replace, held until it is dropped.
///
/// On Windows the engine's guard already stops a replacement through its share mode. The writer checks for the lock
/// without holding it across its own later opens and rename. It retains a handle to compare the file's identity.
#[derive(Debug)]
pub struct WriteClaim {
    _file: Option<File>,
    missing: bool,
}

impl WriteClaim {
    /// Claims `target` for writing, or refuses with its path when a running engine holds it. A target that is not there
    /// is claimed trivially. A file system without locks admits the claim: no engine can run on it, because the engine
    /// refuses a file it cannot hold.
    #[allow(
        clippy::disallowed_methods,
        reason = "no-wait, blocking I/O: one open and one lock before the writer's first frame"
    )]
    pub fn take(target: &Path) -> Result<WriteClaim, GuardError> {
        // A directory cannot be served. The writer's own open or rename determines its error.
        if target.is_dir() {
            return Ok(WriteClaim {
                _file: None,
                missing: false,
            });
        }
        let file = match open_for_claim(target) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Ok(WriteClaim {
                    _file: None,
                    missing: true,
                });
            }
            Err(source) => return Err(lock_error(target, source)),
        };
        let locked = lock_for_write(target, &file)?;
        if cfg!(windows) && locked {
            file.unlock().map_err(|source| lock_error(target, source))?;
        }
        Ok(WriteClaim {
            _file: Some(file),
            missing: false,
        })
    }

    /// Checks the handle a writer will use against the existing file it originally claimed.
    pub fn admit(&self, target: &Path, opened: &File) -> Result<(), GuardError> {
        if let Some(held) = &self._file
            && same_file(held, opened).map_err(|source| lock_error(target, source))?
        {
            return Ok(());
        }
        Err(lock_error(
            target,
            io::Error::other("the output changed while the writer was preparing it"),
        ))
    }

    /// Claims a temporary file opened without truncation. A link to the destination, or a symbolic
    /// link whose target would be truncated and whose name would be published, cannot be used.
    pub fn claim_temporary(&self, path: &Path, opened: &File) -> Result<Self, GuardError> {
        let failed = |source| lock_error(path, source);
        regular_temporary(path)?;
        if let Some(held) = &self._file
            && same_file(held, opened).map_err(failed)?
        {
            return Err(failed(io::Error::other("the temporary output aliases the destination")));
        }
        let claim = Self::take(path)?;
        claim.admit(path, opened)?;
        #[cfg(windows)]
        let claim = Self {
            _file: Some(opened.try_clone().map_err(failed)?),
            missing: false,
        };
        Ok(claim)
    }

    /// Checks the actual temporary directory entry before publishing or removing it.
    /// The exclusive writer remains live across the operation.
    pub fn revalidate_temporary(&self, path: &Path) -> Result<(), GuardError> {
        regular_temporary(path)?;
        self.revalidate(path)
    }

    /// Confirms that the path still names the file claimed before preparation, or is still absent.
    /// Windows also checks the current engine lock before the writer proceeds.
    #[allow(
        clippy::disallowed_methods,
        reason = "no-wait, blocking I/O: one destination identity check before writing or publishing"
    )]
    pub fn revalidate(&self, target: &Path) -> Result<(), GuardError> {
        let changed = || {
            lock_error(
                target,
                io::Error::other("the output changed while the writer was preparing it"),
            )
        };
        if target.is_dir() {
            return if self._file.is_none() && !self.missing {
                Ok(())
            } else {
                Err(changed())
            };
        }
        let current = match open_for_claim(target) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return if self.missing { Ok(()) } else { Err(changed()) };
            }
            Err(source) => return Err(lock_error(target, source)),
        };
        self.admit(target, &current)?;
        if cfg!(windows) {
            lock_for_write(target, &current)?;
        }
        Ok(())
    }

    /// Checks the claimed destination immediately before replacement. Windows releases the identity handle so
    /// the platform can replace the destination. Unix retains its exclusive inode lock until publication ends.
    pub fn prepare_replace(&mut self, target: &Path) -> Result<(), GuardError> {
        self.revalidate(target)?;
        #[cfg(windows)]
        drop(self._file.take());
        Ok(())
    }
}

fn regular_temporary(path: &Path) -> Result<(), GuardError> {
    let metadata = symlink_metadata(path).map_err(|error| lock_error(path, error))?;
    if !metadata.is_file() {
        return Err(lock_error(
            path,
            io::Error::other("the temporary output must be a regular file"),
        ));
    }
    Ok(())
}

fn lock_error(target: &Path, source: io::Error) -> GuardError {
    GuardError::Lock {
        path: target.to_path_buf(),
        source,
    }
}

fn lock_for_write(target: &Path, file: &File) -> Result<bool, GuardError> {
    match file.try_lock() {
        Ok(()) => Ok(true),
        Err(TryLockError::WouldBlock) => Err(GuardError::Held {
            path: target.to_path_buf(),
        }),
        Err(TryLockError::Error(error)) if error.kind() == io::ErrorKind::Unsupported => Ok(false),
        Err(TryLockError::Error(source)) => Err(lock_error(target, source)),
    }
}

/// Opens `target` for its exclusive lock. On Unix it is opened for writing where it can be: NFS emulates `flock` with
/// byte-range locks, and an exclusive one needs a handle open for writing. A file the user may not write is opened
/// read-only (the lock is then as the file system gives it, and the write that follows is refused at its own open).
#[allow(
    clippy::disallowed_methods,
    reason = "no-wait, blocking I/O: one open before the writer's first frame"
)]
fn open_for_claim(target: &Path) -> io::Result<File> {
    #[cfg(unix)]
    match OpenOptions::new().read(true).write(true).open(target) {
        Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {}
        opened => return opened,
    }
    OpenOptions::new().read(true).open(target)
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    reason = "a test: it makes and removes its own files, and blocks on the calls it checks"
)]
#[path = "../tests/unit/guard.rs"]
mod tests;
