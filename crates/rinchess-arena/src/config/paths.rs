//! Paths in experiment files, which are stored relative to the file.

use std::path::{Component, Path, PathBuf};

/// Removes `.` and `..` without consulting the file system, so that symbolic
/// links keep their names.
pub(super) fn normalize(path: &Path) -> PathBuf {
    let mut result = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                result.pop();
            }
            other => result.push(other),
        }
    }
    result
}

/// Expresses an absolute path relative to an absolute directory.
pub(super) fn relative_to(path: &Path, directory: &Path) -> PathBuf {
    let directory = normalize(directory);
    let common = path
        .components()
        .zip(directory.components())
        .take_while(|(a, b)| a == b)
        .count();
    let up = directory.components().count() - common;
    std::iter::repeat_n(Component::ParentDir, up)
        .chain(path.components().skip(common))
        .collect()
}
