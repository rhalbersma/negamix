// SPDX-License-Identifier: BSL-1.0
// Engine version (the revision ledger is docs/engine-revisions.md).
//   0.1.0  78c19ed  the pinned calibration reference (immutable; this constant did not exist yet)
//   0.1.1           set_ranges: exact rescaling of a positive subnormal range maximum (1 / top overflowed to inf);
//                   bitwise identical to 0.1.0 whenever 1 / top is finite
// The CMake package version (project VERSION) is the same string.
#pragma once

#include <string_view>

namespace negamix {

inline constexpr std::string_view engine_version = "0.1.1";

}  // namespace negamix
