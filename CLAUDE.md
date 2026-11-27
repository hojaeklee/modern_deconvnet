# modern_deconvnet

Zeiler & Fergus DeconvNet reimplemented in modern PyTorch.

## Commits and pushes

- Commit and push without asking (personal repo). Conventional Commits, one commit per conceptual change.
- I review every commit in Perspica. The user-level hook `~/.claude/hooks/perspica-turn.py` opens a turn's commits when the checked-out branch's HEAD moves. If commits land where it can't see them (another branch, a worktree), open them yourself at the end of the turn: `cd <repo> && perspica --git <start>..<branch> --web` with `run_in_background`, and give me the URL.

## Agent skills

### Issue tracker

GitHub Issues on this repo (`hojaeklee/modern_deconvnet`, public); every issue command passes `-R hojaeklee/modern_deconvnet`. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root, created as terms and decisions get settled. See `docs/agents/domain.md`.
