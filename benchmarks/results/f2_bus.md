# F2 DDR4: reads behind writes on one command path (stage 14, item 1)

Made by `benchmarks/f2_bus.py` (`make f2-bus`); nothing here was run on a card in stage 14.

* **Measured**: the micro programs of the stage-13 session (measured on AWS F2 (VU47P), stage 13), the mode of the cycles of every program.
* **Model**: the cycle model without the stall. *Baseline* = `F2_DDR4` of stage 13; *bus* = the same with a shared command path, fitted here.
* Fitted on 86 programs, scored on 33 held-out programs of sets 4 and 5 the fit never saw.

## Fitted parameters

| parameter | value | meaning |
|---|---:|---|
| `wr_groups` | 4 | command machines, word index modulo this (set, not fitted: the DDR4 bank groups) |
| `wr_part` | 27 | cycles a machine is busy with a partly written 64-byte word |
| `wr_full` | 8 | the same for a fully written word |
| `wr_gq` | 1 | words a machine holds besides the one it works on |
| `wr_cmd` | 22 | cycles from a W beat to its command, at the earliest |
| `wq_depth` | 10 | W beats that may wait to be taken (0 = no limit) |

48 starting points of the search; the best fit set error is 664 cycles.

The number of machines is a structure, checked by fitting the others for each:

| machines | fit set error | held-out error | `wr_part` | `wr_full` | `wr_gq` | `wr_cmd` | `wq_depth` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 664 | 386 | 27 | 8 | 1 | 22 | 10 |
| 1 | 959 | 601 | 7 | 3 | 3 | 35 | 16 |
| 2 | 794 | 521 | 14 | 2 | 0 | 22 | 17 |
| 8 | 1,008 | 646 | 14 | 0 | 0 | 35 | 19 |

## Error of the model, cycles summed over the programs

| programs | count | baseline | bus | largest, baseline | largest, bus |
|---|---:|---:|---:|---:|---:|
| fit set | 86 | 1,675 | 664 | 231 | 81 |
| **held out** | 33 | 816 | 386 | 197 | 61 |
| longer than a stall period (not scored) | 29 | 6,301 | 6,147 | 1,820 | 1,820 |

Verdict by the rule fixed before the fit: **confirmed**: the held-out error is at most half of the baseline's.

## Networks (never fitted)

Model over 32 stall phases against the measured runs of stage 13. The last rows are **predictions** for the compiler option of stage 14, to be measured on the card: *beat* = every STORE segment starts on a 64-byte word (`--store-align beat`); *groups* = also an odd number of words between the lines, so the partly written last words go to different bank groups (`--store-align groups`).

| network | | min | median | max |
|---|---|---:|---:|---:|
| selftest | measured | 4,253 | 4,390 | 4,568 |
| selftest | model, baseline | 4,107 | 4,266 | 4,560 |
| selftest | model, bus | 4,214 | 4,366 | 4,560 |
| selftest | prediction, baseline, beat | 4,221 | 4,306 | 4,560 |
| selftest | prediction, bus, beat | 4,248 | 4,335 | 4,560 |
| selftest | prediction, baseline, groups | 4,251 | 4,358 | 4,560 |
| selftest | prediction, bus, groups | 4,278 | 4,408 | 4,601 |
| mnist | measured | 26,663 | 26,882 | 27,154 |
| mnist | model, baseline | 26,437 | 26,617 | 26,784 |
| mnist | model, bus | 26,809 | 26,982 | 27,153 |
| mnist | prediction, baseline, beat | 26,688 | 26,818 | 26,990 |
| mnist | prediction, bus, beat | 26,843 | 27,006 | 27,180 |
| mnist | prediction, baseline, groups | 26,898 | 27,130 | 27,337 |
| mnist | prediction, bus, groups | 26,979 | 27,176 | 27,337 |

## Every program a STORE can change

| set | program | role | measured | baseline | bus | error, baseline | error, bus |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | `load1024` | long | 1,162 | 1,132 | 1,132 | +30 | +30 |
| 1 | `store1` | fit | 81 | 81 | 81 | +0 | +0 |
| 1 | `store4` | fit | 85 | 84 | 84 | +1 | +1 |
| 1 | `store16` | fit | 96 | 96 | 96 | +0 | +0 |
| 1 | `store64` | fit | 140 | 144 | 144 | -4 | -4 |
| 1 | `store256` | fit | 332 | 336 | 336 | -4 | -4 |
| 1 | `store1024` | long | 1,127 | 1,104 | 1,104 | +23 | +23 |
| 2 | `segs64_6` | long | 876 | 749 | 749 | +127 | +127 |
| 2 | `segs64_17` | long | 1,033 | 928 | 928 | +105 | +105 |
| 2 | `loads8` | long | 9,083 | 8,630 | 8,630 | +453 | +453 |
| 2 | `stores8` | long | 8,753 | 8,461 | 8,461 | +292 | +292 |
| 2 | `loads32` | long | 36,217 | 34,397 | 34,397 | +1,820 | +1,820 |
| 2 | `stores32` | long | 34,735 | 33,685 | 33,685 | +1,050 | +1,050 |
| 3 | `nop240` | long | 1,787 | 1,520 | 1,520 | +267 | +267 |
| 3 | `ld_st1` | fit | 137 | 137 | 137 | +0 | +0 |
| 3 | `st_ld1` | fit | 133 | 128 | 134 | +5 | -1 |
| 3 | `ld_st16` | fit | 167 | 167 | 167 | +0 | +0 |
| 3 | `st_ld16` | fit | 158 | 158 | 158 | +0 | +0 |
| 3 | `ld_st64` | fit | 259 | 263 | 263 | -4 | -4 |
| 3 | `st_ld64` | fit | 254 | 254 | 254 | +0 | +0 |
| 3 | `ld_st256` | fit | 643 | 647 | 647 | -4 | -4 |
| 3 | `st_ld256` | fit | 638 | 638 | 638 | +0 | +0 |
| 3 | `multis4` | fit | 228 | 225 | 225 | +3 | +3 |
| 3 | `mix4` | fit | 274 | 272 | 272 | +2 | +2 |
| 3 | `multi16` | long | 1,169 | 1,111 | 1,111 | +58 | +58 |
| 3 | `multis16` | fit | 752 | 741 | 741 | +11 | +11 |
| 3 | `mix16` | long | 1,019 | 941 | 941 | +78 | +78 |
| 3 | `multi64` | long | 4,553 | 4,213 | 4,213 | +340 | +340 |
| 3 | `multis64` | long | 3,090 | 2,805 | 2,805 | +285 | +285 |
| 3 | `mix64` | long | 3,792 | 3,587 | 3,587 | +205 | +205 |
| 3 | `segrow64` | long | 825 | 799 | 799 | +26 | +26 |
| 4 | `ss1x40s0` | fit | 116 | 120 | 120 | -4 | -4 |
| 4 | `ssld1x40s0` | fit | 210 | 206 | 206 | +4 | +4 |
| 4 | `ss2x10s192` | holdout | 101 | 100 | 100 | +1 | +1 |
| 4 | `ssld2x10s192` | fit | 179 | 170 | 170 | +9 | +9 |
| 4 | `ss4x10s192` | fit | 116 | 120 | 120 | -4 | -4 |
| 4 | `ssld4x10s192` | holdout | 224 | 214 | 214 | +10 | +10 |
| 4 | `ss6x10s192` | fit | 136 | 140 | 140 | -4 | -4 |
| 4 | `ssld6x10s192` | fit | 258 | 258 | 258 | +0 | +0 |
| 4 | `ss12x10s192` | holdout | 200 | 200 | 200 | +0 | +0 |
| 4 | `ssld12x10s192` | fit | 390 | 390 | 392 | +0 | -2 |
| 4 | `ss24x10s192` | fit | 324 | 322 | 322 | +2 | +2 |
| 4 | `ssld24x10s192` | holdout | 666 | 656 | 665 | +10 | +1 |
| 4 | `ss12x10s192o208` | fit | 212 | 200 | 211 | +12 | +1 |
| 4 | `ssld12x10s192o208` | fit | 454 | 402 | 459 | +52 | -5 |
| 4 | `ss12x12s192` | holdout | 224 | 224 | 224 | +0 | +0 |
| 4 | `ssld12x12s192` | fit | 414 | 414 | 414 | +0 | +0 |
| 4 | `ss12x4s64` | fit | 146 | 148 | 148 | -2 | -2 |
| 4 | `ssld12x4s64` | holdout | 248 | 242 | 242 | +6 | +6 |
| 4 | `ss12x1s64` | fit | 133 | 136 | 136 | -3 | -3 |
| 4 | `ssld12x1s64` | fit | 236 | 230 | 235 | +6 | +1 |
| 4 | `ss12x1s16` | holdout | 150 | 136 | 136 | +14 | +14 |
| 4 | `ssld12x1s16` | fit | 267 | 194 | 280 | +73 | -13 |
| 4 | `ss6x5s80` | fit | 119 | 117 | 117 | +2 | +2 |
| 4 | `ssld6x5s80` | holdout | 262 | 195 | 201 | +67 | +61 |
| 4 | `ss6x4s64` | fit | 116 | 114 | 114 | +2 | +2 |
| 4 | `ssld6x4s64` | fit | 190 | 184 | 184 | +6 | +6 |
| 4 | `ss3x3s48` | holdout | 89 | 89 | 89 | +0 | +0 |
| 4 | `ssld3x3s48` | fit | 172 | 147 | 174 | +25 | -2 |
| 4 | `ss12x16s256` | fit | 268 | 272 | 272 | -4 | -4 |
| 4 | `ssld12x16s256` | holdout | 510 | 510 | 510 | +0 | +0 |
| 4 | `ss32x4s64` | fit | 279 | 278 | 278 | +1 | +1 |
| 4 | `ssld32x4s64` | fit | 458 | 452 | 452 | +6 | +6 |
| 4 | `ssfar12x10s192` | holdout | 399 | 399 | 401 | +0 | -2 |
| 4 | `ldss12x10s192` | fit | 398 | 399 | 399 | -1 | -1 |
| 4 | `ssnop8_12x10s192` | fit | 418 | 390 | 392 | +28 | +26 |
| 4 | `ssnop32_12x10s192` | holdout | 551 | 476 | 502 | +75 | +49 |
| 4 | `ssnop64_12x10s192` | fit | 756 | 672 | 698 | +84 | +58 |
| 4 | `ssnop128_12x10s192` | long | 1,261 | 1,064 | 1,090 | +197 | +171 |
| 4 | `ssfar6x5s80` | holdout | 262 | 204 | 210 | +58 | +52 |
| 4 | `ldss6x5s80` | fit | 205 | 204 | 204 | +1 | +1 |
| 4 | `ssnop8_6x5s80` | fit | 282 | 195 | 201 | +87 | +81 |
| 4 | `ssnop32_6x5s80` | holdout | 418 | 355 | 364 | +63 | +54 |
| 4 | `ssnop64_6x5s80` | fit | 622 | 551 | 560 | +71 | +62 |
| 4 | `ssnop128_6x5s80` | long | 1,122 | 943 | 952 | +179 | +170 |
| 4 | `st_ldA4` | holdout | 135 | 134 | 134 | +1 | +1 |
| 4 | `st_ldA5` | fit | 144 | 136 | 136 | +8 | +8 |
| 4 | `st_ldA10` | fit | 149 | 146 | 146 | +3 | +3 |
| 4 | `st_ldA30` | holdout | 190 | 186 | 186 | +4 | +4 |
| 4 | `st_ldA156` | fit | 443 | 438 | 438 | +5 | +5 |
| 5 | `u0r1` | fit | 157 | 152 | 158 | +5 | -1 |
| 5 | `u0r4` | fit | 156 | 155 | 155 | +1 | +1 |
| 5 | `u0r5` | holdout | 162 | 156 | 156 | +6 | +6 |
| 5 | `u0r10` | fit | 162 | 161 | 161 | +1 | +1 |
| 5 | `u0r40` | fit | 186 | 191 | 191 | -5 | -5 |
| 5 | `u16r1` | holdout | 157 | 152 | 158 | +5 | -1 |
| 5 | `u16r4` | fit | 160 | 155 | 160 | +5 | +0 |
| 5 | `u16r5` | fit | 160 | 156 | 160 | +4 | +0 |
| 5 | `u16r10` | holdout | 161 | 161 | 161 | +0 | +0 |
| 5 | `u16r40` | fit | 200 | 191 | 222 | +9 | -22 |
| 5 | `u32r1` | fit | 158 | 152 | 158 | +6 | +0 |
| 5 | `u32r4` | holdout | 159 | 155 | 159 | +4 | +0 |
| 5 | `u32r5` | fit | 159 | 156 | 159 | +3 | +0 |
| 5 | `u32r10` | fit | 161 | 161 | 161 | +0 | +0 |
| 5 | `u32r40` | holdout | 200 | 191 | 221 | +9 | -21 |
| 5 | `u48r1` | fit | 157 | 152 | 158 | +5 | -1 |
| 5 | `u48r4` | fit | 158 | 155 | 158 | +3 | +0 |
| 5 | `u48r5` | holdout | 157 | 156 | 158 | +1 | -1 |
| 5 | `u48r10` | fit | 161 | 161 | 161 | +0 | +0 |
| 5 | `u48r40` | fit | 199 | 191 | 220 | +8 | -21 |
| 5 | `un1o0` | holdout | 156 | 155 | 155 | +1 | +1 |
| 5 | `uns1o0` | fit | 85 | 84 | 84 | +1 | +1 |
| 5 | `un2o0` | fit | 160 | 159 | 159 | +1 | +1 |
| 5 | `uns2o0` | holdout | 88 | 88 | 88 | +0 | +0 |
| 5 | `un4o0` | fit | 167 | 167 | 167 | +0 | +0 |
| 5 | `uns4o0` | fit | 96 | 96 | 96 | +0 | +0 |
| 5 | `un8o0` | holdout | 189 | 193 | 193 | -4 | -4 |
| 5 | `uns8o0` | fit | 123 | 122 | 122 | +1 | +1 |
| 5 | `un16o0` | fit | 244 | 245 | 245 | -1 | -1 |
| 5 | `uns16o0` | holdout | 173 | 174 | 174 | -1 | -1 |
| 5 | `un32o0` | fit | 350 | 349 | 349 | +1 | +1 |
| 5 | `uns32o0` | fit | 280 | 278 | 278 | +2 | +2 |
| 5 | `un1o16` | holdout | 160 | 155 | 160 | +5 | +0 |
| 5 | `uns1o16` | fit | 85 | 84 | 84 | +1 | +1 |
| 5 | `un2o16` | fit | 180 | 159 | 160 | +21 | +20 |
| 5 | `uns2o16` | holdout | 88 | 88 | 88 | +0 | +0 |
| 5 | `un4o16` | fit | 190 | 167 | 187 | +23 | +3 |
| 5 | `uns4o16` | fit | 96 | 96 | 96 | +0 | +0 |
| 5 | `un8o16` | holdout | 244 | 193 | 241 | +51 | +3 |
| 5 | `uns8o16` | fit | 123 | 122 | 122 | +1 | +1 |
| 5 | `un16o16` | fit | 351 | 245 | 349 | +106 | +2 |
| 5 | `uns16o16` | holdout | 201 | 174 | 219 | +27 | -18 |
| 5 | `un32o16` | fit | 580 | 349 | 565 | +231 | +15 |
| 5 | `uns32o16` | fit | 427 | 278 | 435 | +149 | -8 |
| 5 | `stnop8` | long | 1,127 | 1,104 | 1,104 | +23 | +23 |
| 5 | `ldnop8` | long | 1,170 | 1,140 | 1,140 | +30 | +30 |
| 5 | `st16nop8` | fit | 203 | 183 | 183 | +20 | +20 |
| 5 | `stnop16` | long | 1,127 | 1,104 | 1,104 | +23 | +23 |
| 5 | `ldnop16` | long | 1,178 | 1,148 | 1,148 | +30 | +30 |
| 5 | `st16nop16` | fit | 256 | 232 | 232 | +24 | +24 |
| 5 | `stnop32` | long | 1,127 | 1,104 | 1,104 | +23 | +23 |
| 5 | `ldnop32` | long | 1,203 | 1,164 | 1,164 | +39 | +39 |
| 5 | `st16nop32` | fit | 358 | 330 | 330 | +28 | +28 |
| 5 | `stnop64` | long | 1,127 | 1,104 | 1,104 | +23 | +23 |
| 5 | `ldnop64` | long | 1,218 | 1,196 | 1,196 | +22 | +22 |
| 5 | `st16nop64` | fit | 563 | 526 | 526 | +37 | +37 |
| 5 | `stnop128` | long | 1,261 | 1,104 | 1,095 | +157 | +166 |
| 5 | `ldnop128` | long | 1,621 | 1,554 | 1,554 | +67 | +67 |
| 5 | `st16nop128` | long | 1,039 | 918 | 918 | +121 | +121 |
| 5 | `tail2` | holdout | 407 | 210 | 456 | +197 | -49 |
| 5 | `tail3` | fit | 408 | 213 | 457 | +195 | -49 |
| 5 | `tail6` | fit | 435 | 231 | 406 | +204 | +29 |
| 5 | `tail7` | holdout | 428 | 237 | 407 | +191 | +21 |
| 5 | `tail8` | fit | 243 | 247 | 247 | -4 | -4 |
| 5 | `tail12` | fit | 290 | 295 | 295 | -5 | -5 |
| 5 | `tail16` | holdout | 338 | 343 | 343 | -5 | -5 |
| 5 | `umix4` | fit | 289 | 272 | 292 | +17 | -3 |
| 5 | `umix16` | long | 1,149 | 941 | 1,069 | +208 | +80 |
