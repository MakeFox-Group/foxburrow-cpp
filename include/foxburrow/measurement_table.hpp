#pragma once

// Measurements made on this host and kept across restarts (the cache dir): a
// file of tab-separated lines "<kind>\t<version>\t<fields...>", one appended as
// each measurement is made, read whole at start, where a later line for the
// same thing wins. The kernel choices (kernel_tuning.tsv), each op's first-run
// native code (native_code.tsv) and each card model's stage compute times
// (compute_fits.tsv) are such tables.

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace foxburrow::measurement_table {

// Each line of `path` split at its tabs; none when the file is absent or
// unreadable (or the path is empty).
std::vector<std::vector<std::string>> read(const std::filesystem::path& path);

// Appends `fields` to `path` as one line; nothing when the path is empty.
// `table` names the table in the warning when the file cannot be written.
void append(const std::filesystem::path& path, const std::vector<std::string>& fields, std::string_view table);

// Replaces `path` whole with `lines` (written beside it, then renamed over it); false (and said)
// when it could not.
bool rewrite(const std::filesystem::path& path, const std::vector<std::vector<std::string>>& lines,
             std::string_view table);

// The CUDA runtime and driver this process runs: the version of a table whose
// measurements change under another ("rt12080 drv13000").
std::string cuda_versions();

}  // namespace foxburrow::measurement_table
