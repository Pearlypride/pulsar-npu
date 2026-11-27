# Architecture Decision Records / Архитектурные решения

Format: [0000-template.md](0000-template.md). One decision per file, numbered,
never deleted — a reversed decision gets a new ADR with status *Superseded by*.

Формат — [0000-template.md](0000-template.md). Одно решение на файл, нумерация
сквозная, файлы не удаляются — отменённое решение получает новый ADR и статус
*Superseded by*.

| #    | title                                                   | status   |
|------|---------------------------------------------------------|----------|
| 0001 | [Verification flow: cocotb + Verilator, shared golden models](0001-verification-flow.md) | Accepted |
| 0002 | [Vendor-neutral RTL: SV subset, reset, memories](0002-vendor-neutral-rtl.md) | Accepted |
| 0003 | [PE weight double-buffering with a flip token](0003-pe-weight-double-buffering.md) | Accepted, amended by 0004 |
| 0004 | [Column-skewed drop-off weight preload](0004-column-skewed-drop-off-preload.md) | Accepted |
| 0005 | [Skew and de-skew inside the array](0005-skew-inside-array.md) | Accepted |
