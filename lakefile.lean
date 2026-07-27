import Lake
open Lake DSL

package «NTK» where
  leanOptions := #[
    ⟨`pp.unicode.fun, true⟩,
    ⟨`autoImplicit, false⟩
  ]

-- Mathlib is pinned to the exact commit shipped in lake-manifest.json;
-- `lake update -R` (reproducible) respects this pin. Reviewers can rerun
-- the build without floating-target drift.
require mathlib from git
  "https://github.com/leanprover-community/mathlib4.git" @ "80732f7660133e80dc57657649e7e09584749454"

@[default_target]
lean_lib «NTK» where
  globs := #[.andSubmodules `NTK]
