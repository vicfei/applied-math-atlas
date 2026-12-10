# Contributing / 贡献指南

English first; 中文摘要在后半部分。

## What we accept

This atlas is curated with three rules:

1. **Every entry needs a one-line "why it matters"** — what it teaches, at
   which theme, and when *not* to read it. Bare links are rejected.
2. **No forced bridges.** Empty cells in the three-world matrix are genuinely
   empty. Don't add a link just to fill a cell.
3. **The organizing unit is the mathematical theme, not the field.** A
   finance-only resource belongs here only if it sits naturally inside one of
   the seven themes; otherwise it belongs in a finance list.

## The Phase-2 (robotics geometry) policy

Theme 6 is a skeleton that fills in as the author's study progresses. We
accept "monument-style" entries for it (canonical books, free courses,
survey-grade references with one-line whys). Deep-water entries become
active when the author's notes reach them — this is the repo's "depth
follows real learning progress" principle, not gatekeeping for its own sake.

## PR checklist

- [ ] One-line comment in **both** `README.md` and `README.zh-CN.md`
      (the two files stay structurally in sync).
- [ ] Link verified (no dead links; prefer official free versions).
- [ ] Placed in the right theme; matrix row updated if it genuinely changes
      the picture.
- [ ] Math delimiters in `docs/` are tight `$X$` / `$$…$$`
      (GitHub rejects padded delimiters).
- [ ] If you add an example, it must run with `python3 <file>` and print a
      PASS/FAIL self-check (see `examples/ou_two_identities.py` for the
      house style).

## Digest improvements

The daily digest (`scripts/arxiv_digest.py`) is a filter, not an editor.
Keep-filter precision, tag quality, and output format improvements are
welcome. Keep it stdlib-only.

## 中文摘要

- 收录三原则：每条必须有一句话"为什么重要"；矩阵空格不硬凑；组织单位是数学主题而非领域。
- 主题 6（机器人几何）处于 Phase 2：接受"立碑式"书单条目，深水区条目随作者学习笔记到位后启用。
- PR 请同时更新双语 README；`docs/` 里的数学定界符必须紧贴（GitHub 不渲染带内侧空格的 `$ … $`）。
- 新增示例必须 `python3` 直接可跑并打印 PASS/FAIL 自检；日报脚本保持仅依赖标准库。
