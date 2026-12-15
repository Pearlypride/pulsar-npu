# AWS console screenshots for the investor deck

Slides 6 and 7 of the investor deck (`sw/pulsar/lab/static/investor.js`) show these files.
They are the published versions: `scripts/aws_shots.py` made them from the raw screenshots
(not in the repository) and lists every change: crops, the covered IAM user name, the frames
around the key rows, the mouse pointer painted over.

| file | what it shows | changed |
|---|---|---|
| `cloudtrail_s3.png` | CloudTrail event history for the s3 instance `i-0063881d31df4381e`: RunInstances and TerminateInstances (times in UTC+5) | the "User name" column covered; frame around the two records |
| `billing_dec.png` | Billing, December 2026, EC2 on-demand in US East: f2.6xlarge 2.978 h, USD 5.90 before credits | cropped to the on-demand block; pointer painted over; frame around the f2.6xlarge row |
| `afi.png` | CloudShell, `aws ec2 describe-fpga-images`: the AFIs, all `Public False` | cropped above the prompt; frame around the three AFIs of s1, s2, s3 |
| `f2_quota.png` | Service Quotas, "Running On-Demand F instances": applied 24 vCPU, AWS default 0 | frame around the two values |
| `s4_cloudtrail_run_terminate.png` | CloudTrail event history for the s4 instance `i-0216f1a9d6ba71a14` (the language model): RunInstances 21:29:21 and TerminateInstances 21:50:52, 14 Dec (UTC+5) | "User name" covered; account alias covered; pointer painted over; frame around the two records |
| `s4_runinstances_f2.png` | the RunInstances record of s4: `instanceType` f2.6xlarge, the instance id | private DNS name (holds the private IP) and key-pair name covered; account alias covered; pointer painted over |
| `s4_afi_create.png` | the CreateFpgaImage record of the s4 AFI: `agfi-05420aa03c5406733` / `afi-0ebcc3d7f54e308b9` | S3 bucket names covered; account alias covered; pointer painted over |
| `afi_history.png` | every CreateFpgaImage call of the project (29 Nov – 14 Dec) | "User name" covered; account alias covered; pointer painted over |

The last four are shown in the video "PULSAR inside" (stage 21); `python scripts/aws_shots.py --s4 RAW_DIR`
makes them from the raw JPGs.

To redo them: `python scripts/aws_shots.py RAW_DIR` with `1.png` … `4.png` in the order of
`afi`, `cloudtrail_s3`, `billing_dec`, `f2_quota`. Before adding a new screenshot: hide access
keys, IAM user names and e-mail addresses. The account id may stay (it is in `docs/evidence/`
already).

---

**RU.** Слайды 6 и 7 презентации для инвесторов показывают эти файлы. Это опубликованные
версии: их сделал `scripts/aws_shots.py` из сырых скриншотов (в репозитории их нет), там же
перечислено всё, что с ними сделано: обрезка, закрытое имя пользователя IAM, рамки вокруг
главных строк, закрашенный курсор. `cloudtrail_s3.png` — история CloudTrail для машины s3
(время по UTC+5); `billing_dec.png` — счёт за декабрь, f2.6xlarge 2,978 ч, $5,90 до кредитов;
`afi.png` — список AFI в CloudShell, все приватные, рамка вокруг трёх AFI наших сессий;
`f2_quota.png` — квота на F2: 24 vCPU при значении по умолчанию 0. Для ролика «PULSAR
изнутри» (этап 21) добавлены четыре страницы CloudTrail сессии s4 (`s4_*.png`,
`afi_history.png`): закрыты имя пользователя IAM, частное DNS-имя с IP, имя ключа, имена
бакетов S3 и псевдоним аккаунта, закрашен курсор (`scripts/aws_shots.py --s4`). Перед добавлением нового
скриншота закройте ключи, имена пользователей IAM и почту; номер аккаунта можно оставить.
