# «PULSAR изнутри» / "PULSAR inside": script and storyboard (stage 21, step 1)

Status: **draft for approval.** Nothing is built yet. Step 2 (build, voice, subtitles, number
test, `make ci`, commit) starts only after approval.

- Format: 1920×1080, 30 fps, H.264, −16 LUFS. Outputs: `media/video/deep/pulsar_inside_{en,ru}.mp4`,
  `chapters.txt`, and `.srt` files with burned-in subtitles.
- Voice: Libra TTS, speaker `jon`, at the pinned revision of stage 20 (`media/video/README.md`,
  section "Sound"). Takes are made on Modal. The selection rule is the same as in stage 20:
  WER 0 and tempo ≤ 1.05.
- Tone: an engineering talk. The video says "ускоритель PULSAR" / "the PULSAR accelerator" and
  "прототип на FPGA" / "an FPGA prototype". The phrases banned by the brief do not appear.
- Labels: every number on screen carries a pill. The pill is **ИЗМЕРЕНО / MEASURED** (on the
  F2 card or on the A10G GPU), **СИМУЛЯЦИЯ / SIMULATION** (software, the golden machine, or
  RTL in Verilator), **ОЦЕНКА / ESTIMATE**, or **ПУБЛИЧНО / PUBLIC** (a third-party number,
  with its source in the frame). The voice says the label whenever a number is not measured
  on the card.
- Numbers: in the build, every number in the text below is a template key, `{key}`. The value
  comes from `media/video/deep/out/numbers.json`, and that value is computed from the source
  file in the table at the end. Here the numbers are written out so the text can be read.
- Screenshots: each one has a small caption with its repository path in the bottom-left
  corner, in the same style as `source()` in the stage-20 builder.

## 0. Places where the brief does not match the repository (please decide)

| # | the brief says | what the files say | what this draft does |
|---|---|---|---|
| A | "1.75 M runs without errors" | The number appears only in the investor deck. The exact figure is **1,754,515** network runs in three sessions (s1 + s2 + s3, CNN only), all bit-exact. **1,088,705 of them went through DDR4.** It is computed in `sw/tests/test_lab_investor.py:63` from `benchmarks/results/f2_hw.json`, `f2_det.json` and `f2_det16.json`. | The voice says "1,754,515 runs in three sessions, every output bit-exact". It does not say "from SRAM". |
| B | "ResNet-50 ~100× slower than Jetson AGX Orin" | **Not in the repository.** PULSAR never ran ResNet-50. `benchmarks/REPORT.md:58,60` has only ResNet-18 on PULSAR (40.066 ms) next to Orin on ResNet-50 (0.636 ms, public MLPerf v3.1), and it says the two are not comparable. | The voice gives both numbers with no multiplier: "ResNet-18 takes 40 ms here; in public MLPerf results a Jetson AGX Orin runs the heavier ResNet-50 in 0.64 ms." The alternatives are to drop the line, or to estimate ResNet-50 on the cycle model, which would be new work in the compiler. |
| C | "two FPGAs and an instruct model, then silicon" | **There is no instruct model anywhere.** ADR-0030 has `stories42M` on the second FPGA of an f2.12xlarge (the quota request is open). ADR-0026 says SmolLM2-135M needs 2 FPGAs at 4 bits (an estimate). The investor roadmap is multi-chip → pilots → a 130 nm test chip, as a plan without dates. | The voice says "two FPGAs and a larger model, then a test chip; these are plans". "Instruct" is added only if you confirm it, and then it is shown as a plan. |
| D | "GPU A10G is 1.42× faster" | This is **fp32, batch 1** (4.903 against 6.966 ms p50). The "66 of 88" figure is **bf16** in a batch. | The voice names the modes. |
| E | "16 SRAM banks × 1 MiB" | This is the memory of the F2 build (UltraRAM, `fpga/aws_f2/`). It is not part of the core in `rtl/`, whose scratchpads are separate. | The voice says "on the F2 card the memory is 16 banks…". |
| F | "the AF4 weight decoder" | AF4 is an **affine** format, `w = (code − z)·m`, with 4-bit codes. The 16-entry table belongs to the CB formats. The latency is fixed: 3 cycles from read to array (ADR-0027). The investor notes say "2", meaning the extra cycles over the direct path. | The voice says "fixed latency, the same for every format and value", with no cycle number. |
| G | "250 MHz, slack +0.013 ns" | +0.013 ns is the **LLM build** (`n16t`, AFI of s4/s5). The ResNet-18 build (`n16v3`) closed with **+0.002 ns**. | Both are said in chapter 6, each with its build. |
| H | "a real green test run", "Vivado reports" | Both are in `build/`, which is git-ignored. **Lines 1–2 of the CI log contain the AWS account number and the IAM user name.** | In step 2, the `make ci` log of this stage and the n16t timing summary are saved to `media/video/deep/evidence/` with the IAM name and account number removed, plus SHA-256. The captions point there. |
| I | "screenshots from docs/img/aws" | The four new JPGs (`s4_*.jpg`, `afi_history.jpg`) are untracked and **not masked**. The IAM user name is visible in `s4_cloudtrail_run_terminate.jpg` and `afi_history.jpg`. `s4_runinstances_f2.jpg` shows the key-pair name. `s4_afi_create.jpg` shows the S3 bucket name. All four show the account alias. | In step 2 they are masked the way `scripts/aws_shots.py` does it: user name, key-pair name, bucket and alias covered, pointer painted over. They are saved as PNG next to the published ones and listed in `docs/img/aws/README.md`. Only the masked versions are used. |
| J | "GPUs have batch-invariant modes at a speed cost" | This is not in the repository. A public source: Horace He and Thinking Machines Lab, "Defeating Nondeterminism in LLM Inference", 10 Sep 2025. On Qwen3-8B with vLLM and 1000 sequences, the default takes 26 s, the batch-invariant version 42 s, and the unoptimised one 55 s. | The fact is said with the **PUBLIC** label and the source in the frame. Our A10G was not run in such a mode. |
| K | chapter lengths | The brief's chapter targets add up to ≈12 min 15 s, above the 8–10 min limit. | Every chapter is shortened in proportion, to ≈9 min 55 s. The final timing follows the recorded voice. |
| L | "s5 terminal recording with the live counter" | The main proof is **s4**: 26,520 token runs. s5 is the short recording made for video: 1,275 runs from on-chip memory. | The terminal comes from s5, and the totals come from s4. Both are named. |

## 1. Timeline (targets; the final timing follows the takes)

| # | chapter (RU / EN) | start | length | EN words | RU words |
|---|---|---|---|---:|---:|
| 1 | Проблема / The problem | 0:00 | 0:40 | ≈80 | ≈65 |
| 2 | Что такое PULSAR / What PULSAR is | 0:40 | 0:35 | ≈70 | ≈60 |
| 3 | Архитектура / Architecture | 1:15 | 1:15 | ≈155 | ≈130 |
| 4 | Компилятор / The compiler | 2:30 | 0:50 | ≈100 | ≈85 |
| 5 | Как мы проверяем / How we check | 3:20 | 0:50 | ≈95 | ≈80 |
| 6 | Дорога к железу / The road to hardware | 4:10 | 1:10 | ≈140 | ≈120 |
| 7 | Результаты на CNN / Results on CNNs | 5:20 | 0:45 | ≈85 | ≈70 |
| 8 | Языковая модель / The language model | 6:05 | 1:10 | ≈140 | ≈120 |
| 9 | Сравнение с GPU / Against a GPU | 7:15 | 0:55 | ≈115 | ≈95 |
| 10 | Чек / The receipt | 8:10 | 0:35 | ≈65 | ≈55 |
| 11 | Ограничения / Limits | 8:45 | 0:40 | ≈80 | ≈65 |
| 12 | Что дальше / What next | 9:25 | 0:30 | ≈55 | ≈45 |

The pace is from stage 20: jon reads about 2.2–2.5 words/s in EN and 2.0–2.2 in RU, after the
pauses are trimmed. Each chapter is split into lines of 1–3 sentences. Every line is its own
take, and a scene lasts as long as its line plus 0.25 s on each side. Chapters start with a
title card of 2 s and a soft beep from the same click as stage 20, 12 dB lower. There is no
music.

---

## Chapter 1. Проблема / The problem (0:00, ≈40 s)

**EN**
> An accelerator runs a neural network. Two questions: how long will the answer take, and
> will it be the same answer next time?
> On the PULSAR accelerator, one token of a language model takes 1,741,573 cycles. Every
> token, every run, and the number is known before the run. Measured on the card.
> A GPU with the same model, batched with other requests, changed its text in 66 of 88 runs.
> This talk is about that difference, and about its price.

**RU**
> Ускоритель исполняет нейросеть. Два вопроса: сколько займёт ответ — и будет ли он тем же
> в следующий раз?
> На ускорителе PULSAR один токен языковой модели занимает 1 741 573 такта. Каждый токен,
> каждый прогон, и это число известно до запуска. Измерено на карте.
> Видеокарта с той же моделью, в пакете с чужими запросами, изменила текст в 66 из 88
> прогонов.
> Этот разбор — о том, откуда эта разница и чего она стоит.

| t | in frame | source | label |
|---|---|---|---|
| 0–2 s | Title card: "PULSAR изнутри / PULSAR inside". Subtitle: "Технический разбор · прототип на FPGA (AWS F2), не кремний". | — | — |
| 2–14 s | Black background. A large counter `1 741 573` and the words "тактов на токен / cycles per token". Below it, a strip of 255 tokens of prompt 0 from on-chip memory, flat. | `docs/evidence/s5/demo_sram.json` | MEASURED · AWS F2, s5 |
| 14–22 s | Under the counter: "s4: 26 520 прогонов токена — одно число, равное модели". | `benchmarks/results/f2_hw/s4/` (via `f2_llm.md`) | MEASURED · s4 |
| 22–34 s | Right panel: "GPU NVIDIA A10G · bf16 · пакеты 4/16/64". The large figure "66 / 88" and "текст изменился / text changed". | `benchmarks/results/gpu_hw/g1/bf16.json.gz` | MEASURED · A10G, g1 |
| 34–40 s | Both panels shrink. The 12 chapter titles appear as an agenda. | — | — |

## Chapter 2. Что такое PULSAR / What PULSAR is (0:40, ≈35 s)

**EN**
> PULSAR is an open inference accelerator. The RTL, the cycle model, the compiler and the
> tests are in one repository, under Apache 2.0.
> The idea is narrow. The network, its weights and its activations live in memory on the
> chip, with no external memory in the loop. Then every instruction has a fixed cost, and
> the time of a run is computed before it starts: exactly from on-chip memory, and through
> external memory as an upper bound, a WCET, that no run has crossed.
> We do not sell speed. We sell predictability.

**RU**
> PULSAR — открытый ускоритель инференса. RTL, потактовая модель, компилятор и тесты лежат
> в одном репозитории под лицензией Apache 2.0.
> Идея узкая. Сеть, её веса и активации лежат в памяти на кристалле, внешней памяти в цикле
> нет. Тогда у каждой инструкции фиксированная цена, и время прогона считается до запуска:
> из памяти на кристалле — точно, через внешнюю память — как верхняя граница, WCET, которую
> не превысил ни один прогон.
> Мы продаём не скорость, а предсказуемость.

| t | in frame | source | label |
|---|---|---|---|
| 0–10 s | A render of the real file, the top of `README.md` (lines 1–8), and the header line of `LICENSE`. The phrase "open INT8 neural-network inference accelerator" is highlighted. | `README.md:1-8`, `LICENSE:1-3` | — |
| 10–26 s | A drawing built from real names. On the left, "the network + weights + activations" go into a "SRAM on the chip" block, with a crossed-out arrow to "DDR4". On the right, two lines: "из SRAM: время = число" and "через DDR4: время ≤ граница (WCET)". | ADR-0011, ADR-0012, ADR-0028 (the paths are in the frame) | — |
| 26–35 s | One sentence in large type: "Мы продаём предсказуемость, а не скорость / We sell predictability, not speed". | — | — |

## Chapter 3. Архитектура / Architecture (1:15, ≈75 s)

**EN**
> The core is a 16 by 16 systolic array: 256 INT8 multipliers, weight-stationary, with INT32
> accumulation.
> This is one processing element in the RTL: multiply, add the partial sum from the element
> above, pass it on. The array is 256 of them, wired by one generate loop.
> Weights arrive packed. In the AF4 format a weight is four bits. The decoder in front of the
> array turns each code into an INT8 weight: the code minus a zero point, times a multiplier,
> per lane. Its latency is fixed, the same for every format and every value.
> On the F2 card the memory is 16 banks of one mebibyte of UltraRAM. The read latency is
> longer than a single bank's, but it is always the same.
> A small ISA drives it all: load, store, matrix multiply, convolution, pooling, activation,
> a vector unit for the transformer, and synchronisation. One instruction is 16 bytes.
> And one register counts cycles from START to DONE. That counter is the number in every
> chart of this talk.

**RU**
> Ядро — систолический массив 16 на 16: 256 умножителей INT8, веса стоят на месте, накопление
> в INT32.
> Вот один процессорный элемент в RTL: умножить, прибавить частичную сумму от соседа сверху,
> передать дальше. Массив — 256 таких элементов, их соединяет один цикл generate.
> Веса приходят упакованными. В формате AF4 вес — четыре бита. Декодер перед массивом
> превращает каждый код в вес INT8: код минус нулевая точка, умноженный на множитель, по
> каждой дорожке. Задержка у него постоянная — одна и та же для любого формата и любого
> значения.
> На карте F2 память — 16 банков UltraRAM по одному мебибайту. Задержка чтения больше, чем у
> одного банка, но всегда одна и та же.
> Всем управляет небольшой набор инструкций: загрузка, выгрузка, умножение матриц, свёртка,
> пулинг, активация, векторный блок для трансформера и синхронизация. Одна инструкция —
> 16 байт.
> И один регистр считает такты от START до DONE. Этот счётчик — число на каждом графике
> этого разбора.

| t | in frame | source | label |
|---|---|---|---|
| 0–10 s | A block diagram redrawn from the README ASCII art: CSR → controller → DMA → WBUF/ABUF → N×N array → accumulator → post-processing. The array is highlighted, with "16 × 16 · 256 MAC · INT8 → INT32". | `README.md:121-143`, `docs/architecture.md` §1 | — |
| 10–22 s | Code: the MAC of the PE. The line `assign mac = psum_i + ACC_W'(prod);` is highlighted. | `rtl/pe/pulsar_pe.sv:81-97` | — |
| 22–28 s | Code: the `g_col` generate loop of the array, with a small 16×16 grid that lights up. | `rtl/array/pulsar_systolic_array.sv:134-157` | — |
| 28–42 s | Code: the per-lane decode, the AF4 branch `(code − z)·m`. Next to it, the formula header of the module. | `rtl/wdec/pulsar_wcodebook.sv:1-21, 87-107` | — |
| 42–52 s | Code: one UltraRAM bank (`ram_style = "ultra"`), and the comment "16 x 1 MiB" with the register stages. A 4×4 grid of banks appears next to it. | `fpga/aws_f2/pulsar_f2_sram_bank.sv:19-39`, `fpga/aws_f2/pulsar_f2_sram.sv:99-108` | — |
| 52–64 s | Left: the opcode list (`class Op`). Right: the bit-field table of the ISA. | `sw/pulsar/isa/encoding.py:69-79`, `docs/isa.md:31-53` | — |
| 64–75 s | Code: the counter, `cnt_q[i] <= cnt_q[i] + 32'd1` while BUSY, and bit 0 `1'b1 // 0 CYCLES`. | `rtl/ctrl/pulsar_csr.sv:138-143`, `rtl/top/pulsar_top.sv:549-567` | — |

How code is rendered: JetBrains Mono on a dark panel. Each frame shows line numbers, the path
and the commit hash in the header, and the key line highlighted. The text is read from the
file at the build commit. The test checks that the excerpt in the frame equals the lines in
git.

## Chapter 4. Компилятор / The compiler (2:30, ≈50 s)

**EN**
> The compiler takes a quantized ONNX network. It picks the four-bit codes with GPTQ, on
> calibration data, layer by layer. Then it schedules every tile and writes one program and
> one memory image.
> This is its real output for the language model: 67,518 instructions, an image of
> 11,403,408 bytes, in 16 MiB of memory. For ResNet-18 with AF4 weights: 169,153
> instructions.
> What do four bits cost? In simulation, on Imagewoof — ImageNet classes the calibration
> never saw — top-1 drops 0.97 points against INT8. For the language model, perplexity is
> 1.093 times the float one.

**RU**
> Компилятор берёт квантованную сеть в ONNX. Четырёхбитные коды он подбирает методом GPTQ на
> калибровочных данных, слой за слоем. Потом расписывает каждый тайл и пишет одну программу
> и один образ памяти.
> Вот его настоящий вывод для языковой модели: 67 518 инструкций, образ 11 403 408 байт в
> 16 МиБ памяти. Для ResNet-18 с весами AF4 — 169 153 инструкции.
> Чего стоят четыре бита? В симуляции, на Imagewoof — классах ImageNet, которых калибровка не
> видела, — точность top-1 ниже INT8 на 0,97 пункта. У языковой модели перплексия в
> 1,093 раза выше, чем у float.

| t | in frame | source | label |
|---|---|---|---|
| 0–14 s | The pipeline diagram: ONNX → IR → GPTQ / AF4 → backend → program + image. Next to it, code from `affine.py`: the header formula `w8 = (code - z) * m`. | `docs/compiler.md:9-27`, `sw/pulsar/wfmt/affine.py:1-22` | — |
| 14–32 s | The real output, as a render of the JSON lines: `insns 67518`, `image_bytes 11403408`, `kv_bytes 884736`. Then a bar of 11.4 of 16 MiB. Then a render of the ResNet-18 lines `insns 169153`, `image_bytes 14122144`. | `benchmarks/results/llm_f2_stories15M.json:170-185`, `benchmarks/results/f2_det16.json:2060-2069` | SIMULATION (compiler output) |
| 32–50 s | A table of two rows: "ResNet-18 AF4 + GPTQ, Imagewoof: −0.97 п.п. к INT8 (INT8 76.89 %)" and "stories15M AF4: перплексия 5.579 / 5.103 = 1.093×". | `benchmarks/results/wfmt.md:368-374`, `docs/llm-f2.md:13` | SIMULATION |

## Chapter 5. Как мы проверяем / How we check (3:20, ≈50 s)

**EN**
> There are four levels, and they must give one answer. A NumPy reference computes the
> network directly. The golden machine executes the PULSAR program bit for bit. The cycle
> model predicts every counter. And the RTL runs in Verilator, under cocotb.
> The test does not ask whether they are close. It asserts they are equal: the memory byte
> for byte, every output, every counter, every queue event.
> This is a real run of make ci from this stage: 350 Python tests and 44 RTL tests passed,
> and five random initial states. RTL equals the model before anything touches hardware.

**RU**
> Уровней четыре, и ответ у них должен быть один. Эталон на NumPy считает сеть напрямую.
> Золотая машина исполняет программу PULSAR бит в бит. Потактовая модель предсказывает
> каждый счётчик. А RTL работает в Verilator под cocotb.
> Тест не спрашивает, близки ли они. Он требует равенства: память байт в байт, каждый выход,
> каждый счётчик, каждое событие очередей.
> Это настоящий прогон make ci этого этапа: прошли 350 тестов на Python и 44 теста RTL, и пять
> случайных начальных состояний. RTL равен модели — до того, как что-то попадёт на железо.

| t | in frame | source | label |
|---|---|---|---|
| 0–16 s | A ladder of four steps (reference → golden machine → cycle model → RTL), each step with its file. | `sw/pulsar/compiler/reference.py`, `sw/pulsar/golden/machine.py`, `sw/pulsar/perf/cyclesim.py`, `sim/top/test_top.py` | — |
| 16–30 s | Code: `assert perf == predicted.counters` and the two queue-trace asserts, highlighted. | `sim/top/test_top.py:183-198` | SIMULATION |
| 30–50 s | The CI log scrolls (summary lines only): pytest "… passed", cocotb "… passed", "random-init: 5/5 seeds passed". It ends on a green "make ci: OK". | `media/video/deep/evidence/ci.log` (the stage-21 `make ci` log, cleaned, with SHA-256) | SIMULATION |

The test counts in the script are taken from that log; 350 and 44 are the stage-20 values and
will be replaced by whatever the stage-21 run gives.

## Chapter 6. Дорога к железу / The road to hardware (4:10, ≈70 s)

**EN**
> The hardware is an AWS EC2 F2 instance: an AMD Virtex UltraScale+ VU47P FPGA behind the AWS
> shell.
> Vivado builds the design at 250 MHz. The language-model build closed timing with a slack of
> plus 0.013 nanoseconds. That is small: 13 picoseconds on a 4-nanosecond clock. The
> ResNet-18 build had plus 0.002. Both work as measured, but the next change will need timing
> work.
> The build becomes an Amazon FPGA image, an AFI. CloudTrail keeps the record: the image
> created, the instance launched, and terminated about 22 minutes later.
> The quota for F instances, and the bill: 2.978 hours of f2.6xlarge, 5 dollars 90 before
> credits, for the first three sessions. The language-model session cost 71 cents.

**RU**
> Железо — машина AWS EC2 F2: FPGA AMD Virtex UltraScale+ VU47P за оболочкой AWS.
> Vivado собирает проект на 250 МГц. Сборка с языковой моделью закрыла тайминг с запасом
> плюс 0,013 наносекунды. Это мало: 13 пикосекунд на такт в 4 наносекунды. У сборки для
> ResNet-18 было плюс 0,002. Обе работают, это измерено, но следующее изменение потребует
> работы над таймингом.
> Сборка становится образом FPGA в Amazon — AFI. CloudTrail хранит запись: образ создан,
> машина запущена и примерно через 22 минуты остановлена.
> Квота на машины F и счёт: 2,978 часа f2.6xlarge, 5 долларов 90 центов до кредитов, — за
> первые три сессии. Сессия с языковой моделью стоила 71 цент.

| t | in frame | source | label |
|---|---|---|---|
| 0–10 s | A drawing: host → PCIe → AWS shell → PULSAR CL → UltraRAM / DDR4. Labels "VU47P · 250 MHz". | `docs/f2-bringup.md`, ADR-0021 | — |
| 10–30 s | The Vivado timing summary for n16t (a render of the text report): `Slack (MET) : 0.013ns`, `Requirement 4.000ns`, highlighted. Then a scale of 4 ns with the 13 ps sliver marked. Then one line: "n16v3 (ResNet-18): +0.002 ns". | `media/video/deep/evidence/n16t_timing.txt` (a cleaned excerpt of the post-route report), `README.md:64` | Vivado report (static timing, not a measurement) |
| 30–44 s | `s4_afi_create.jpg` (masked), with a frame around `agfi-05420aa03c5406733`. Then `afi_history.jpg` (masked). | `docs/img/aws/s4_afi_create.png`, `docs/img/aws/afi_history.png` (after masking) | — |
| 44–54 s | `s4_cloudtrail_run_terminate.jpg` (masked): RunInstances 21:29:21 and TerminateInstances 21:50:52. Then `s4_runinstances_f2.jpg` with `"instanceType": "f2.6xlarge"` framed. | `docs/img/aws/s4_*.png` (after masking), `docs/evidence/sessions.json` | — |
| 54–70 s | `f2_quota.png`, then `billing_dec.png`, then a line "s4: 22 мин, $0.71". | `docs/img/aws/f2_quota.png`, `docs/img/aws/billing_dec.png`, `docs/evidence/sessions.json` | MEASURED (AWS bill) |

## Chapter 7. Результаты на CNN / Results on CNNs (5:20, ≈45 s)

**EN**
> First, convolutional networks. In three sessions the card made 1,754,515 network runs, and
> every output was bit-exact with the golden model.
> ResNet-18 with AF4 weights, from on-chip memory: 8,206 runs, one cycle count, 10,016,402.
> That is 40.066 milliseconds, the number the model gave before the session.
> The same bitstream, with the network behind the DDR4 controller: 2,000 runs and 1,314
> different counts. No run crossed the bound, but the time is no longer a constant.

**RU**
> Сначала свёрточные сети. За три сессии карта сделала 1 754 515 прогонов сетей, и каждый
> выход совпал с золотой моделью бит в бит.
> ResNet-18 с весами AF4 из памяти на кристалле: 8 206 прогонов, одно число тактов —
> 10 016 402. Это 40,066 миллисекунды, то самое число, которое модель дала до сессии.
> Тот же битстрим, сеть за контроллером DDR4: 2 000 прогонов и 1 314 разных чисел. Граница не
> превышена ни разу, но время уже не константа.

| t | in frame | source | label |
|---|---|---|---|
| 0–12 s | Large: "1 754 515 прогонов · 0 неверных". Below it, s1/s2/s3 with their counts. A few real lines of the s3 session log scroll in the background. | `f2_hw.json`, `f2_det.json`, `f2_det16.json`; `benchmarks/results/f2_hw/s3/session.log.gz` | MEASURED · s1–s3 |
| 12–45 s | Two histograms redrawn from the data on one axis ("cycles above the fastest run of the series"). Left: DDR4, 2,000 runs, 1,314 values. Right: on-chip, a single bar of 8,206 runs. Then the line "10 016 402 = модель 10 016 402". | `benchmarks/results/f2_det16.json` (the same data as `docs/img/f2_determinism_resnet18.en.svg`) | MEASURED · s3 |

## Chapter 8. Языковая модель / The language model (6:05, ≈70 s)

**EN**
> Now a transformer. stories15M: 15.2 million weights, six layers, context 256. With AF4
> weights the whole model lives on the chip.
> A transformer unit next to the array does normalisation, rotary positions, attention and
> the MLP. Every operation takes a fixed number of cycles. The KV cache sits in the unit's own
> on-chip memory, 884,736 bytes. Attention always walks all 256 positions, so the time does
> not depend on the place in the text.
> This is the card, recorded. Every token: 1,741,573 cycles, 6.966 milliseconds. In session
> s4, 26,520 token runs gave one count, equal to the model, and every token equal to the
> reference.
> The same program through DDR4: the same text, but 244 different counts in 255 tokens.

**RU**
> Теперь трансформер. stories15M: 15,2 миллиона весов, шесть слоёв, контекст 256. С весами
> AF4 вся модель помещается на кристалле.
> Блок трансформера рядом с массивом делает нормализацию, поворотные позиции, внимание и MLP.
> Каждая операция — фиксированное число тактов. KV-кэш лежит в собственной памяти блока на
> кристалле: 884 736 байт. Внимание всегда проходит все 256 позиций, поэтому время не зависит
> от места в тексте.
> Это запись с карты. Каждый токен — 1 741 573 такта, 6,966 миллисекунды. В сессии s4
> 26 520 прогонов токена дали одно число, равное модели, и каждый токен совпал с эталоном.
> Та же программа через DDR4: текст тот же, но 244 разных числа на 255 токенов.

| t | in frame | source | label |
|---|---|---|---|
| 0–10 s | Model card: d = 288, 6 layers, 6 heads, MLP 768, vocabulary 32,000, context 256, 15.2 M weights, MIT. | `docs/llm-f2.md:12` | — |
| 10–24 s | Code: the per-layer loop of the compiler (NORM → q/k + ROPE → v → ATTN → o → NORM → gate/up → MLP → down). The operations light up one by one. | `sw/pulsar/llm/compile.py:301-324` | — |
| 24–34 s | Code: `u_kv`, the KV memory, and the `KV_ROWS` parameter. A memory table appears next to it: weights 10,323,040 B, programs 1,080,368 B, KV 884,736 B. | `rtl/tfm/pulsar_tfm.sv:22-31, 371-382`, `docs/llm-f2.md:62-70` | — |
| 34–56 s | The s5 terminal, as in stage 20. Prompt 0 at real speed (~1.8 s), then slowed 20×, with the counter on the right standing at 1 741 573 and a flat strip. Then the line "s4: 26 520 прогонов, 1 число, = модель". | `docs/evidence/s5/demo_sram.json`, `demo_sram.cast`; `f2_llm.md` | MEASURED · s5, s4 |
| 56–70 s | The same terminal through DDR4, slowed 20×. The counter jumps and the strip is jagged on the same scale. The line "244 разных на 255; текст тот же: 256 из 256". | `docs/evidence/s5/demo_ddr.json`, `demo_ddr.cast` | MEASURED · s5 |

## Chapter 9. Сравнение с GPU / Against a GPU (7:15, ≈55 s)

**EN**
> How does this compare with a GPU? The same model and the same weights, in PyTorch, on an
> NVIDIA A10G.
> To be clear, the GPU is faster. In fp32 at batch 1 it is 1.42 times faster per token, and
> it serves 64 sequences in about the same step time. At batch 1 it is also deterministic,
> even under load.
> The difference appears when requests share a batch. In bf16 the text changed in 66 of 88
> batched runs. In int8 it changed in all of them.
> GPUs can be made batch-invariant. Public work from Thinking Machines shows such kernels in
> vLLM, at a cost in speed: 42 seconds against 26 on their test. On PULSAR the determinism is
> in the hardware: the answer depends on the input only.

**RU**
> Как это выглядит рядом с видеокартой? Та же модель, те же веса, PyTorch на NVIDIA A10G.
> Сразу скажем: видеокарта быстрее. В fp32 при пакете 1 она в 1,42 раза быстрее на токен и
> обслуживает 64 последовательности примерно за то же время шага. При пакете 1 она ещё и
> детерминирована, даже под нагрузкой.
> Разница появляется, когда запросы делят пакет. В bf16 текст изменился в 66 из 88 пакетных
> прогонов. В int8 — во всех.
> Видеокарту можно сделать независимой от пакета. Публичная работа Thinking Machines
> показывает такие ядра в vLLM — ценой скорости: 42 секунды против 26 на их тесте. У PULSAR
> детерминизм заложен в железе: ответ зависит только от входа.

| t | in frame | source | label |
|---|---|---|---|
| 0–8 s | Method: "8 промптов s4 · 256 позиций · пакеты 1/4/16/64 · fp32 / bf16 / int8 · с нагрузкой и без". | `docs/gpu-vs-pulsar.md:12-17`, ADR-0031 | — |
| 8–24 s | The time-per-token table (p50 / p99 / p99.9 / max): PULSAR on-chip, PULSAR DDR4, GPU fp32 b1, GPU fp32 b1 under load. The highlight "1.42× быстрее / faster" and "64 последовательности". | `benchmarks/results/gpu_vs_pulsar.md:14, 44-56` (computed from `gpu_hw/g1/*.json.gz`) | MEASURED · A10G, F2 |
| 24–38 s | The answer table: fp32 / bf16 / int8 × "пакет 1 повтор" / "пакеты 4–64". Large: bf16 "66 из 88", int8 "88 из 88". | `docs/gpu-vs-pulsar.md:25-32` (from `gpu_hw/g1/*.json.gz`) | MEASURED · A10G |
| 38–48 s | A card: "batch-invariant kernels, vLLM, Qwen3-8B, 1000 запросов: 26 с → 42 с" with the source "H. He, Thinking Machines Lab, 10.09.2025". | thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference | PUBLIC |
| 48–55 s | The two histograms of time per token (PULSAR on-chip: one bar; GPU: a spread). | `benchmarks/results/gpu_vs_pulsar.svg` data (redrawn) | MEASURED |

## Chapter 10. Чек / The receipt (8:10, ≈35 s)

**EN**
> Every answer comes with a receipt: hashes of the model image, the programs, the logits of
> every step, and the cycle count. pulsar verify recomputes it on the golden machine.
> Here it is on the s5 receipt: 255 tokens, OK. Change one byte of the model image:
> REJECTED.
> A receipt does not prove which card made the answer; nothing on the card signs. It proves
> that the answer follows from this model and this input.

**RU**
> У каждого ответа есть чек: хэши образа модели, программ, логитов каждого шага и число
> тактов. pulsar verify пересчитывает его на золотой машине.
> Вот чек сессии s5: 255 токенов — OK. Меняем один байт в образе модели — REJECTED.
> Чек не доказывает, какая карта дала ответ: на карте ничто не подписывает. Он доказывает,
> что ответ следует из этой модели и этого входа.

| t | in frame | source | label |
|---|---|---|---|
| 0–10 s | The receipt fields as a render of JSON: `image_sha256`, `step_logits_sha256`, `cycles`. | `docs/evidence/receipts/s5-prompt0.json`, `sw/pulsar/receipt.py:90-100` | — |
| 10–28 s | A replay of `s5-verify-ok.cast` (sped up, factor in the frame) ending "OK", then `s5-verify-rejected.cast` at real speed: "FAIL image … REJECTED". | `docs/evidence/receipts/s5-verify-ok.cast`, `s5-verify-rejected.cast`, `s5-tamper.txt` | MEASURED (recording) |
| 28–35 s | The line "Чек ≠ подпись карты" next to `docs/gpu-vs-pulsar.md:64-65`. | `docs/gpu-vs-pulsar.md:63-65` | — |

## Chapter 11. Ограничения / Limits (8:45, ≈40 s)

**EN**
> Now the limits. This is an FPGA prototype, not silicon. The language model is small:
> 15 million weights.
> In absolute speed PULSAR is far behind. ResNet-18 takes 40 milliseconds here. In public
> MLPerf results a Jetson AGX Orin runs the heavier ResNet-50 in 0.64 milliseconds.
> TOPS per watt is only an estimate, 0.010 to 0.015, because power was not read during the
> runs. And the timing slack is small.

**RU**
> Теперь ограничения. Это прототип на FPGA, а не кремний. Языковая модель маленькая:
> 15 миллионов весов.
> По абсолютной скорости PULSAR далеко позади. ResNet-18 здесь идёт 40 миллисекунд. В
> публичных результатах MLPerf Jetson AGX Orin выполняет более тяжёлую ResNet-50 за
> 0,64 миллисекунды.
> TOPS на ватт — только оценка, от 0,010 до 0,015: мощность во время прогонов не снималась.
> И запас по таймингу маленький.

| t | in frame | source | label |
|---|---|---|---|
| 0–40 s | A list of five items, one per sentence. Each has a small pill: "FPGA, не кремний"; "15,2 M весов"; "ResNet-18 40,066 мс (измерено) · Orin ResNet-50 0,636 мс (публично, MLPerf v3.1)"; "0,010–0,015 TOPS/W (оценка)"; "+0,013 / +0,002 нс". | `benchmarks/REPORT.md:58,60,93,124-147`, `README.md:64,79` | MEASURED / PUBLIC / ESTIMATE per item |

## Chapter 12. Что дальше / What next (9:25, ≈30 s)

**EN**
> Next: two FPGAs and a larger model, then a test chip. These are plans, and their timing
> depends on funding.
> Everything shown here can be checked. make evidence-check verifies the hashes of the raw
> files of every session. The repository is github.com/Pearlypride/pulsar-npu.

**RU**
> Дальше — две FPGA и модель крупнее, потом тестовый кристалл. Это планы, сроки зависят от
> финансирования.
> Всё показанное можно проверить: make evidence-check сверяет хэши сырых файлов каждой
> сессии. Репозиторий — github.com/Pearlypride/pulsar-npu.

| t | in frame | source | label |
|---|---|---|---|
| 0–12 s | Three steps: "2 FPGA (f2.12xlarge) · модель крупнее" → "тестовый кристалл 130 нм" (the 4×4 core already goes through OpenLane to GDS: flow checks, not silicon). Each step has a "ПЛАН / PLAN" pill. | ADR-0030 ("After this stage"), ADR-0026, `docs/asic.md` | PLAN |
| 12–24 s | A terminal: a real run of `make evidence-check`, recorded in step 2 (output only, no account data), ending with every session OK. | `media/video/deep/evidence/evidence_check.cast` | — |
| 24–30 s | The final card: "github.com/Pearlypride/pulsar-npu · Apache-2.0" and "прототип на FPGA, не кремний". | — | — |

---

## 2. Numbers: key → source

Every value below is read by the step-2 builder from the source file. None is typed into
the builder. Where a key already exists in `media/video/out/numbers.json` (stage 20), it is
reused with the same code.

| key | value | source | how |
|---|---|---|---|
| `sram_cycles` | 1,741,573 | `docs/evidence/s5/demo_sram.json` | every token run of s5 prompts 0–3 |
| `sram_ms` | 6.966 | same | cycles / 250 MHz |
| `s4_sram_tokens`, `s4_sram_distinct` | 26,520 · 1 | `benchmarks/results/f2_hw/s4/sram_llm*.json.gz` | stage-20 code |
| `ddr_distinct`, `ddr_runs` | 244 · 255 | `docs/evidence/s5/demo_ddr.json` | stage-20 code |
| `gpu_batched_changed`, `gpu_batched_runs` | 66 · 88 | `benchmarks/results/gpu_hw/g1/bf16.json.gz` | stage-20 code |
| `gpu_int8_changed` | 88 | `gpu_hw/g1/int8.json.gz` | the same rule as bf16 |
| `gpu_speedup` | 1.42 | `gpu_hw/g1/fp32.json.gz` + `f2_hw/s4` | 6.966 / p50 fp32 b1 (4.903) |
| `gpu_serve` | 64 | `gpu_hw/g1/fp32.json.gz` | the largest batch measured |
| `cnn_runs` | 1,754,515 | `benchmarks/results/f2_hw.json`, `f2_det.json`, `f2_det16.json` | the sum in `sw/tests/test_lab_investor.py` |
| `r18_runs`, `r18_cycles`, `r18_ms` | 8,206 · 10,016,402 · 40.066 | `benchmarks/results/f2_det16.json` | three on-chip series |
| `r18_ddr_runs`, `r18_ddr_distinct` | 2,000 · 1,314 | same | DDR4 series |
| `llm_insns`, `llm_image_bytes`, `kv_bytes` | 67,518 · 11,403,408 · 884,736 | `benchmarks/results/llm_f2_stories15M.json` | compiler output |
| `r18_insns` | 169,153 | `benchmarks/results/f2_det16.json` | compiler output |
| `af4_woof_pp` | −0.97 | `benchmarks/results/wfmt.md` (the AF4 + GPTQ row) | parsed from the table |
| `ppl_ratio` | 1.093 | `benchmarks/results/llm.md` or `f2_llm` JSON | 5.579 / 5.103 |
| `llm_params` | 15.2 M | `benchmarks/results/llm_f2_stories15M.json` | declared parameter count |
| `wns_llm`, `wns_r18` | +0.013 · +0.002 ns | `media/video/deep/evidence/n16t_timing.txt`; `docs/decisions/0029-sram-16mib-f2.md` | parsed |
| `bill_hours`, `bill_usd` | 2.978 h · $5.90 | `docs/img/aws/README.md` (the bill shown in the frame) | parsed |
| `s4_minutes`, `s4_usd` | 22 · $0.71 | `docs/evidence/sessions.json` | stored |
| `ci_py`, `ci_rtl` | the stage-21 run | `media/video/deep/evidence/ci.log` | parsed |
| `verify_runs` | 255 | `docs/evidence/receipts/verify-s5-0.json` | stage-20 code |
| `orin_r50_ms` | 0.636 | `benchmarks/REPORT.md:60` | public (MLPerf v3.1) |
| `tops_w` | 0.010–0.015 | `benchmarks/REPORT.md:93` | estimate |
| `tm_default_s`, `tm_invariant_s` | 26 · 42 | the Thinking Machines post (URL in the frame) | public, typed once into `deep/sources.json` with the URL and date |

Test (`sw/tests/test_deep_video.py`):

- Every `{key}` in the EN and RU templates exists in `numbers.json`.
- Every value is recomputed from its source and equals the stored one.
- No digit appears in the text outside a `{key}`; the exceptions are model and file names
  such as ResNet-18, VU47P, AF4 and s4.
- Every code excerpt equals the lines in git.
- Every screenshot has a source caption.
- The `.srt` text equals the spoken text.

## 3. What step 2 is

This is **bigger than stage 20**, so here is the estimate before starting.

- **Builder.** A new builder, `media/video/deep/build.py`. It reuses the stage-20 canvas,
  fonts, terminal and histograms. New in it:
  - code renders with highlighting (Pygments, BSD licence: a new dev dependency);
  - image scenes with captions;
  - diagrams;
  - an agenda and chapter cards;
  - burned-in subtitles and `.srt`;
  - `chapters.txt`.

  About 45 scenes per language.
- **Masking.** The four AWS screenshots are masked and the result is checked by eye.
- **Evidence files.** The CI log and the timing summary are cleaned and saved to
  `media/video/deep/evidence/`, and `make evidence-check` is recorded. No F2 is started.
- **Voice.** About 1,200 EN words and 1,000 RU words, in about 60 lines, with 3 takes each, on
  Modal. The **estimate** is $3–5, scaled from stage 20 ($0.56 for 42 short takes, plus the
  check). The ceiling is $10.
- **Render.** 2 × ~18,000 frames. It runs on the cloud worker (c7a.4xlarge spot, a few
  dollars at most), not on the laptop.
- **Checks.** Sync is checked on one still per line (a sync sheet). Then the number test and
  `make ci` run, then the commit and push.
- **Size.** Two 10-minute H.264 files at 1080p with mostly static frames come to roughly
  40–80 MB each. Stage 20 kept its mp4 files in git. For these I propose **Git LFS or a GitHub
  release asset** instead of plain git. Please decide.
