---
description: Workspace agent workflow preferences, multi-agent delegation discipline, and handoff formatting rules.
---

# Agent Workflow & Communication Rules

## 1. Communication & Shell Formatting
- Communicate concisely in **Russian** with clickable `file://` links.
- Format every copy-pasteable shell command in plain fenced ` ```bash ` blocks with **zero blockquote `>` or `│` prefixes**.
- Separate verified measurements and facts from estimates and assumptions.

## 2. Mandatory Multi-Agent Pipeline & Subagent Discipline
- **Always delegate** heavy codebase/reference research (`research` subagents) AND multi-file code implementation (`self` subagents) instead of flooding the main context or editing everything inline.
- For non-trivial architecture/feature work, follow the 4-step loop:
  1. **Detailed Plan** (artifact with files, math/contracts, and trade-offs).
  2. **Independent Plan Critic** (`research`) to catch numerical, API, or edge-case flaws before editing.
  3. **Parallel Disjoint Implementers** (`self`) owning strictly non-overlapping file sets.
  4. **Independent Verifier** (`research`) **at the end of every phase/wave** plus compilation checks.
- Respect explicit user model-tier requests when given (e.g., `Neon` vs. `Helium`/`flash`); otherwise default to `inherit`.
- **Never rush, interrupt, or prematurely kill** a running research/forensic subagent; end the turn and wait for its reactive wakeup.

## 3. Architecture, Verification & Commit Handoff
- Before designing a new subsystem, research best-in-class open references and specs; adapt cleanly to the project's architecture without blind copying or tech-debt hacks ("костыли").
- Never fabricate test results in offline containers. Provide fast-iteration host commands (flagging `--quick` / `--skip-build` and whether native rebuilds are skipped), concrete verification checklists (specific scenes/blocks/angles), synced documentation, and clean atomic GPG-signed `git add <exact-files> && git commit -S -m "..."` commands (excluding `__pycache__` and untracked drafts) **only after user verification**.
