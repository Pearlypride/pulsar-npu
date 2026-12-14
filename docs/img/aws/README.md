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
`f2_quota.png` — квота на F2: 24 vCPU при значении по умолчанию 0. Перед добавлением нового
скриншота закройте ключи, имена пользователей IAM и почту; номер аккаунта можно оставить.
