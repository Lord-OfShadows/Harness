# minigfs

A tiny file system in the style of GFS, used as a test repo for code search.

- `master/` keeps metadata and grants leases to primaries.
- `chunkserver/` stores chunk data with checksums.
- `client/` talks to both, retrying failed calls with backoff.
