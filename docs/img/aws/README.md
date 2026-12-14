# AWS console screenshots for the investor deck

Slide 8 of the investor deck (`sw/pulsar/lab/static/investor.js`) shows these three files.
While a file is missing, the slide shows a dashed frame with its caption. PNG, about 16:10.

| file | what it shows |
|---|---|
| `afi.png` | EC2 → FPGA images (AFIs): the three PULSAR AFIs, private |
| `cloudtrail.png` | CloudTrail → Event history: RunInstances and TerminateInstances of the three F2 instances |
| `billing.png` | Billing / Cost Explorer: what the three F2 sessions cost |

Before adding a screenshot: hide access keys, IAM user names and e-mail addresses. The account
id may stay (it is in `docs/evidence/` already).

---

**RU.** Слайд 8 презентации для инвесторов показывает эти три файла; пока файла нет — рамка с
подписью. `afi.png` — EC2 → образы FPGA (три AFI, приватные); `cloudtrail.png` — CloudTrail →
история событий (RunInstances и TerminateInstances трёх машин F2); `billing.png` — Billing /
Cost Explorer (сколько стоили три сессии F2). Перед добавлением закройте ключи, имена
пользователей IAM и почту; номер аккаунта можно оставить — он уже есть в `docs/evidence/`.
