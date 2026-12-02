# ISA PULSAR v1

[English](isa.md) · **Русский**

Статус: реализована в RTL (`rtl/ctrl`, `rtl/dma`) и в Python-ассемблере
(`sw/pulsar/isa/encoding.py`); соответствие проверяют тесты верхнего уровня, которые
исполняют на RTL программы, закодированные ассемблером. Обоснование —
[ADR-0006](decisions/0006-isa-and-execution-model.md).

## Модель исполнения

- Программа — массив **128-битных инструкций** (16 байт, little-endian) в DRAM. Хост
  пишет её байтовый адрес (кратный 16) в `PROG_ADDR` и выставляет `CTRL.START`.
- Блок выборки читает инструкции наперёд (пакетами по 4) и **по порядку** раскладывает
  их в две параллельно работающие очереди:
  - **очередь DMA**: `LOAD`, `STORE`, `SYNC` с `queue = 0`;
  - **очередь вычислений**: `GEMM`, `CONV`, `ACT`, `POOL`, `SYNC` с `queue = 1`.
- Порядок между очередями задаётся явно **считающими семафорами**: 4 канала в каждом
  направлении (DMA→вычисления, вычисления→DMA). `SYNC.signal` добавляет токен,
  `SYNC.wait` ждёт токен и забирает его. Каждый канал производитель и потребитель
  должны использовать в одном и том же порядке (например, отдельный канал для входных
  тайлов и отдельный для выходных); смешение назначений в одном канале даёт гонки.
- `END` останавливает выборку и завершается, когда обе очереди пусты и оба движка
  простаивают; затем выставляется `STATUS.DONE` и прерывание (если `CTRL.IRQ_EN`).
- Адреса scratchpad — в строках: N × INT8 (WBUF, ABUF, OBUF), N × INT32 (ACC),
  N × 32 бита (PBUF), ширина AXI в байтах (LUT).

## Кодирование

Таблица полей — в [английской версии](isa.md#encoding) (одна и та же для обоих языков).
Опкоды: `NOP`=0, `LOAD`=1, `STORE`=2, `GEMM`=3, `CONV`=4, `ACT`=5, `SYNC`=6, `END`=7,
`POOL`=8 (этап 7).

`POOL` использует поля GEMM / CONV `a_base`, `a_stride_x`, `a_stride_y`, `m_x`, `m_y`,
`acc_addr`, `p_addr` на тех же местах и дополнительно: [4] `sum` (0 — максимум, 1 — сумма),
[5] `act`, [21:6] `tap_dy`, [124:122] `k_x − 1`, [127:125] `k_y − 1` (окно 1..8 × 1..8).
Неиспользуемые биты должны быть нулями.

## Инструкции

**LOAD** `buf, spad_addr, dram_addr, seg_count, seg_rows, dram_stride` — для
s = 0..seg_count−1 копирует `seg_rows` строк из DRAM по адресу `dram_addr + s·dram_stride`
в строки `spad_addr + s·seg_rows …`. Строка scratchpad занимает в DRAM один такт AXI
(используются младшие байты), кроме строк PBUF (N × 4 байта = N·32/AXI_DATA_W тактов).

**STORE** — тот же шаблон из OBUF в DRAM; пишутся только младшие N байт каждого такта
(`wstrb`), байты выравнивания в DRAM не трогаются.

**CONV** `w_addr, a_base, a_stride_x, a_stride_y, m_x, m_y, acc_addr, acc, act, p_addr` —
один тайл весов N×N (строки WBUF `w_addr … w_addr+N−1`, строка k = входной канал k) на
M = m_x·m_y строк активаций. Выходной пиксель (y, x), m = y·m_x + x, читает строку ABUF
`a_base + y·a_stride_y + x·a_stride_x` (неявный im2col,
[ADR-0007](decisions/0007-implicit-im2col.md)):

    r = A[m] · W                         (INT32, по модулю)
    если acc: r = ACC[acc_addr + m] + r
    если act: OBUF[acc_addr + m] = postproc(r, PBUF[p_addr .. p_addr+2])
    иначе:    ACC[acc_addr + m] = r

**Упакованные веса** ([ADR-0024](decisions/0024-sub-8-bit-weight-formats.md),
[weight-formats.ru.md](weight-formats.ru.md)) — только на железе, собранном с `W_PACK = 1`;
иначе `w_fmt` и `w_shift` должны быть 0.
- `w_fmt` (биты [124:122] у GEMM / CONV): 0 INT8, 1 INT4, 2 INT3, 3 INT2, 4 / 5 / 6 —
  кодовая книга с индексами 4 / 3 / 2 бита. `w_shift` — биты [127:125].
- Тайл занимает `ceil(N·b / 8)` строк WBUF, начиная с `w_addr` (b — бит на вес), как поток
  бит с младшего: вес (строка k, полоса c) лежит в битах `(k·N + c)·b`.
- Целые форматы: вес = `sign_extend(код) << w_shift` (по модулю 2⁸).
- Кодовые книги: вес = `таблица[код]`; таблица — 16 значений INT8 в строке PBUF
  `p_addr + 3` (запись e в битах `[8e +: 8]`), то есть набор параметров занимает 4 строки.

**GEMM** — `CONV` с `a_stride_x = 1`, `m_y = 1` (декодер их форсирует): M = `m_x` подряд
идущих строк ABUF.

**POOL** `a_base, a_stride_x, a_stride_y, m_x, m_y, k_x, k_y, tap_dy, sum, act, acc_addr, p_addr` —
поканальная редукция по окну k_y × k_x, одна строка ABUF за такт
([ADR-0017](decisions/0017-pooling-and-residual-add.md)). Для выходного пикселя (y, x),
m = y·m_x + x, base = `a_base + y·a_stride_y + x·a_stride_x`:

    r = max / сумма по i < k_y, j < k_x от A[base + i·tap_dy + j]   (INT8 по дорожкам; сумма в INT32)
    если act: OBUF[acc_addr + m] = postproc(r, PBUF[p_addr .. p_addr+2])
    иначе:    ACC[acc_addr + m] = r

Как и ACT, начинается на пустом конвейере. Max-пулинг использует параметры
«тождество / перемасштабирование» (bias = −zp_in); средний пулинг — сумма с
bias = −k²·zp_in и mult/shift = s_in / (k²·s_out). Для сложения остаточной связи (**Add**)
отдельной инструкции нет: компилятор выдаёт два GEMM по двум входным тайлам с
диагональными тайлами весов (ADR-0017).

**ACT** `acc_addr, m_x, m_y, p_addr` — `OBUF[acc_addr+i] = postproc(ACC[acc_addr+i])`
для i < m_x·m_y. Обычно не нужна: последний `CONV` цикла по K выставляет `act`.

**SYNC** `queue, wait, signal, chan` — исполняет выбранная очередь; сначала `wait`
(ждёт токен другой очереди в канале `chan`), затем `signal`. `signal` очереди вычислений
выдаётся только после того, как все предыдущие вычислительные инструкции записали
результаты (конвейер слит); `signal` очереди DMA — после завершения всех предыдущих
передач (включая ответы на запись).

**END** — см. модель исполнения. **NOP** — игнорируется.

## Параметры постобработки (PBUF)

Набор параметров — 3 подряд идущие строки PBUF, канал c = выходной канал c тайла:
строка 0 — `bias` (INT32); строка 1 — `mult` [23:0] (беззнаковый); строка 2 — `shift`
[5:0], `zp_out` [15:8] (INT8), `func` [17:16]: 0 нет, 1 ReLU, 2 LUT.

`postproc(acc) = clamp(((acc + bias)·mult + 2^(shift−1)) >> shift + zp_out, −128, 127)`,
затем ReLU (`max(y, zp_out)`) или `LUT[y & 0xFF]` ([ADR-0008](decisions/0008-requantization.md)).
LUT (256 значений INT8) загружается `LOAD buf=L`.

## Счётчики производительности

См. `rtl/ctrl/pulsar_csr.sv`: `CYCLES`, `ARRAY_ROWS`, `ARRAY_WAIT_DATA`,
`ARRAY_WAIT_DRAIN`, `ARRAY_STARVE`, `DMA_BUSY`, `DMA_WAIT_SYNC`, `INSNS`, `PROLOGUE`,
`ARRAY_WAIT_DATA_STEADY`.
