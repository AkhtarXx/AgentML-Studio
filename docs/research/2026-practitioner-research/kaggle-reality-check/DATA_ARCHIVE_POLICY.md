# DATA ARCHIVE POLICY — v1 (2026-12-19, product-owner-directed)
**Trigger:** "Worktrees aur datasets mere PC par kyun? Drive mein rakho — 1TB hai. Colab se download kar Drive mein save karo, idhar se upload nahi."

## The rules (standing, effective now)

1. **PC = repo + code only.** `C:\Users\hp\Desktop\agentanalyise` (main repo) + light working files. NO datasets, NO datalakes, NO multi-GB artifacts persist on C:.
2. **Campaign data lives in Google Drive:** `MyDrive/AgentML-Studio-Archive/<dataset>/` — every archive entry carries source URL + MD5 + bytes + the KC report that pinned it (a self-sufficient manifest).
3. **Direction of travel: Colab → Drive, NEVER PC → Drive.** Bulk data moves on datacenter bandwidth (a Colab VM downloads from the pinned mirror and saves to the Drive mount). The home connection is never used for bulk upload/download. (Today's proof: 79GB freed locally; the Drive archive is being populated via Colab, not from the PC.)
4. **Worktree hygiene:** measurement/fix agents may create worktrees for a flow; on flow completion (report committed + merged), the worktree is REMOVED in the same session that closes the flow. Straggler worktrees are swept at wave boundaries.
5. **Reconstructibility is the safety net:** every dataset's mirror + MD5 is pinned in the KC reports (LAW 0's dividend) — any local deletion is recoverable: Colab re-downloads (MD5-verified) → Drive. Datalakes rebuild from raw via the committed scripts (e.g., Criteo 45.84M: figshare tar → TSV header fix → ingest, ~35 min on a high-mem session).
6. **Session artifacts:** run JSONs/manifests >50MB use the wave-11 sidecar contract; sealed small evidence (summaries, state, ledgers) is committed to the repo; heavy raw artifacts ride to Drive with the archive if needed.
7. **Colab local scratch (VM disk) stays ephemeral** — extract-before-stop remains the law; Drive is the durable layer.

## Cleanup executed (2026-12-19)
- C: free space **42.8GB → 126.1GB** (83GB freed): top-3 data trees deleted (kc4-criteo 47GB, kc2-homecredit 12GB, kc5-blind-b 8GB — all MD5-reconstructible), ~13GB of temp swept, ALL 60+ completed worktrees removed (main repo remains, sole worktree)
- rclone `gdrive:` remote configured (Drive API access for listing/verification)
- Drive archive population via Colab: IN FLIGHT (agent: `drive-archive` session; manifest will be committed on completion)
