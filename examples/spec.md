# Report a node's last heartbeat time

The coordinator tracks when it last heard from each chunkserver (`Node.LastSeen`) but
offers no way to read it without the whole node.

## Requirements

Add a method `LastSeen(addr string) (time.Time, bool)` to the coordinator's node
registry. It returns the time of the last heartbeat from the node reachable at `addr`,
and `false` if no node with that address has sent one.

## Acceptance criteria

- `Registry.LastSeen` exists with that signature and takes the registry's read lock.
- It returns `false` for an address that never sent a heartbeat.
- A unit test covers both a known and an unknown address.
- `go test ./internal/coordinator/` passes.
