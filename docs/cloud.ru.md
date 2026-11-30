# Облачный воркер для тяжёлых прогонов

[English](cloud.md) · **Русский**

Этап 8d, [ADR-0023](decisions/0023-cloud-worker.md). Тяжёлые прогоны уходят на одну
одноразовую машину AWS, чтобы ПК оставался свободным. Лёгкая работа остаётся здесь: правки,
`make test-sw`, линт, «Лаборатория».

```bash
make ci                                   # на воркере: синхронизация, запуск, живой лог, результаты назад
make test-random-init RANDOM_INIT_N=32    # переменные передаются
make asic ASIC_DESIGN=top4                # OpenLane 2 + sky130 в Docker на воркере
make ci CLOUD=0                           # здесь, как раньше
scripts/cloud.sh run pytest sim/top/test_top.py -k N8 -n 8   # любая команда
scripts/cloud.sh status                   # воркер, счётчик простоя, траты за месяц
scripts/cloud.sh down                     # выключить сейчас (иначе — через 20 мин простоя)
```

## Что где запускается

| по умолчанию на воркере | всегда здесь |
|---|---|
| `ci`, `test-rtl`, `test-random-init`, `latency`, `bench`, `asic` | `test-sw`, `lint`, `fmt`, `fmt-check`, `synth`, `reset-audit`, `lab`, `models`, скрипты F2 |

Каждая тяжёлая цель вызывает `scripts/cloud.sh make <цель>-local`. Она запускается здесь, а не
на воркере, если:
- задан `CLOUD=0`;
- это GitHub CI;
- это сам воркер;
- у checkout нет AWS-профиля `pulsar` (свежий клон работает без AWS).

На воркере `JOBS=8` и `PULSAR_BUILD_JOBS=2`.

## Машина

- **Инстанс:** `c7a.4xlarge` (16 ядер, 32 ГиБ, x86), Ubuntu 24.04, us-east-1, тег
  `project=pulsar`.
  - По умолчанию spot. Если свободных мощностей spot нет, `cloud.sh` запускает on-demand и
    пишет об этом.
  - `PULSAR_CLOUD_MARKET=on-demand` — только on-demand.
  - `PULSAR_CLOUD_TYPE=c7i.4xlarge` — второй разрешённый тип.
- **Инстанс одноразовый.** `down` и любая защита его удаляют.
- **Диск данных** `pulsar-worker-data` (80 ГБ gp3, $6.40 в месяц) остаётся. На нём:
  - checkout `~/pulsar` со своими `build/`, `.venv` и прогонами OpenLane;
  - OSS CAD Suite и Verible;
  - Docker с образом OpenLane и PDK;
  - кэш apt-пакетов;
  - логи задач и журнал работы.
- **Первый `up` на новом диске:** несколько минут на установку инструментов. Дальше около
  минуты: загрузка плюс пакеты из кэша на диске.
- **Синхронизация:** `rsync` рабочего дерева, включая незакоммиченные правки. `build/`,
  `.venv` и `asic/*/runs` у воркера свои.
- **`pull`** забирает то, что читают «Лаборатория» и документация: логи, отчёты, JSON, junit,
  графики, `benchmarks/results/`, прогоны OpenLane (без `.odb` / `.spef` / `.sdf`).
  `pull --all` забирает весь `build/`. `run` после задачи забирает результаты сам.

## Задачи и «Лаборатория»

`scripts/cloud.sh run <команда>` запускает команду отдельно от SSH и транслирует её лог сюда и
в `build/cloud/jobs/<id>.log`.
- Ctrl-C отсоединяет, задача продолжается.
- `scripts/cloud.sh attach <id>` подключается снова.
- `kill <id>` останавливает задачу; `jobs` показывает список.

В «Лаборатории» в режиме инженера карточка **«Облачный воркер»** показывает:
- состояние, тип, рынок и цену;
- сколько минут работает и оценку стоимости сессии;
- счётчик простоя;
- траты за месяц;
- задачи воркера (в «Задачах»).

Логи задач — в списке «Логи», с живым хвостом.

## Защиты

| защита | где | что |
|---|---|---|
| стоп по простою | воркер, таймер systemd раз в минуту | выключение (= удаление) после `PULSAR_CLOUD_IDLE_MIN` = 20 мин без задач и без sync / run |
| предел времени | там же | выключение после `PULSAR_CLOUD_MAX_HOURS` = 8 ч работы, что бы ни шло |
| сигнал CloudWatch | AWS, на каждый инстанс | удаление после 60 мин ниже 3 % CPU (если откажет сам сторож) |
| месячный предел | `cloud.sh up` | новый воркер не запускается, когда траты месяца достигли `PULSAR_CLOUD_MONTH_LIMIT` = $100 (месячный предохранитель владельца) |

Траты месяца — большее из двух чисел:
- **AWS Budgets** (`pulsar-50`);
- **собственный журнал воркера.** Сторож раз в минуту пишет время загрузки, время «ещё жив» и
  цену. `cloud.sh` копирует журнал в `build/cloud/ledger/` и добавляет диск пропорционально
  дням.

До 30.11.2026 бюджеты вычитали кредиты: они показывали $0.00, хотя этап 8 B потратил около
$1.1. С тех пор они считают траты без вычетов (`IncludeCredit` и `IncludeRefund` выключены),
так что оба числа настоящие. AWS Budgets отстаёт на несколько часов, журнал — нет.

Spot-прерывание приходит с предупреждением за 2 минуты. Сторож пишет его в лог текущей
задачи, и задача заканчивается без кода выхода: её нужно запустить снова. `cloud.sh` сначала
пробует spot, а если мощностей нет — on-demand.

## Стоимость (оценка)

`scripts/cloud.sh cost <часов в день>` считает её по текущим ценам. На 30.11.2026 c7a.4xlarge
стоит $0.3811 в час на spot и $0.82112 в час on-demand; плюс IPv4, корневой диск и диск данных
$6.40.

| режим (30 дней) | spot | on-demand |
|---|---|---|
| 2 ч в день | ≈ $30 | ≈ $56 |
| 3 ч в день | ≈ $41 | ≈ $81 |
| 4 ч в день | ≈ $53 | ≈ $106 |

## Разовая настройка

1. **Обновить IAM-политику** (администратор, AWS CloudShell). Новая версия разрешает:
   - типы `c7a.4xlarge` и `c7i.4xlarge`;
   - образы Ubuntu от Canonical;
   - spot-запросы;
   - создание и подключение диска данных с тегом;
   - сигналы CloudWatch `pulsar-*`;
   - просмотр цен spot.

   ```bash
   curl -fsSLO https://raw.githubusercontent.com/Pearlypride/pulsar-npu/main/fpga/aws_f2/iam/pulsar-f2-builder.json
   ARN="arn:aws:iam::$(aws sts get-caller-identity --query Account --output text):policy/pulsar-f2-builder"
   aws iam list-policy-versions --policy-arn "$ARN" --query 'Versions[].[VersionId,IsDefaultVersion]' --output text
   # версий не больше 5: если их 5, сначала удалить самую старую неактивную:
   #   aws iam delete-policy-version --policy-arn "$ARN" --version-id v1
   aws iam create-policy-version --policy-arn "$ARN" --policy-document file://pulsar-f2-builder.json --set-as-default
   aws iam create-service-linked-role --aws-service-name spot.amazonaws.com   # один раз; "has been taken" = уже есть
   aws iam create-service-linked-role --aws-service-name events.amazonaws.com # действие EC2 у сигнала CloudWatch; один раз
   ```
2. `scripts/cloud.sh up` при первом запуске создаёт:
   - ключ `~/.ssh/pulsar_worker`;
   - группу безопасности `pulsar-worker-ssh` (SSH только с текущего адреса; `allow-my-ip`,
     если адрес сменился);
   - диск данных в зоне доступности с самой дешёвой ценой spot.
3. `scripts/cloud.sh destroy` удаляет ещё и диск, группу и ключ. Перед этим спрашивает.

## Файлы

| файл | что |
|---|---|
| `scripts/cloud.sh` | управление (запускается здесь) |
| `scripts/cloud_worker/init.sh` | user data: подключает диск, ставит пакеты и сторожа |
| `scripts/cloud_worker/watchdog.sh` | стоп по простою, предел времени, журнал, предупреждение spot |
| `scripts/cloud_worker/bootstrap.sh` | инструменты на диске (идемпотентно, закреплённые версии) |
| `build/cloud/` | локальное состояние: `state.env`, `status.json`, `jobs/`, `ledger/` |
