# 0005 - The notes folder is the source of truth; lazy, incremental sync

**Status:** accepted (0.3)

## Context
Until 0.2 the indexes were built at start-up, and any edited note invalidated the whole saved vector index.
People keep notes in an editor, a git repository or a synced folder, so notes change outside TeamBrain all
the time. A restart for every edit is not acceptable, and re-embedding every note for one edit gets slower
as the notes grow (and costs money with the OpenAI embeddings API).

## Options
1. **File watcher thread** (e.g. `watchdog`): instant, but a new dependency, platform differences and a
   background thread whose lifecycle differs between stdio and HTTP mode.
2. **Polling thread**: simple, but the same lifecycle problem, and it works even when nobody asks anything.
3. **Lazy check on access**: before a search, read or claim check, compare the folder signature (file
   name, size, modification time) with the last one, at most once per interval.

## Decision
Option 3, plus an incremental vector index:
- `NoteStore.maybe_sync()` runs at most every `TEAMBRAIN_SYNC_INTERVAL` seconds (default 2, `off` to turn it
  off) and calls `sync()` only when the folder signature changed. The clock is injectable, so the
  throttling is tested without sleeping.
- `sync()` reports added, changed and deleted notes, rebuilds the keyword index (cheap) and asks the vector
  index to hold exactly the current chunks.
- The vector index stores a SHA-256 hash of each chunk's text with its vector. Vectors of known texts are
  reused (from memory, or from the saved index after a restart); only new texts are embedded; chunks of
  deleted notes are dropped. `teambrain sync` does the same from the command line.
- If embedding fails during a sync (API down), keyword search is still updated, the vector index is marked
  stale and the next sync tries again.

## Consequences
- An edit shows up in search within the interval, without a restart, and costs one embedding call for the
  changed chunks only.
- The first request after an edit pays for the sync (milliseconds for a changed note with the local model).
- The vector cache keeps only current chunks, so reverting an edit embeds that text again.
- A store-wide re-entrant lock serialises searches with syncs and note additions. That is simple and correct
  for a team tool, but limits parallel searches in one process.
