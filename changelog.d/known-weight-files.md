### Check a known weight file by its parts

- `ChunkVerifiedWeightFile.checkingParts` checks a file against known files by
  its length and a sum over its chunk digests, computed on several cores,
  instead of by its SHA-256, which runs on one. `checkingPartsAndHolding` does
  so in the places the tensors stay in. A file that is none of them still has
  to be measured in full. Nothing uses this by default.
