# Session s5 (stage 20): the recording for the video

Raw files of session s5 on AWS F2, byte for byte as the instance wrote them. `SHA256SUMS` was
made on the instance before the copy (`scripts/f2_run.sh pull`) and checked here;
`evidence/termination.json` is written on this machine after the termination, its hash is in
`SHA256SUMS.after-termination`. Index of all sessions: [../README.md](../README.md).

| file | what |
|---|---|
| `demo_sram.json` | four prompts from the on-chip memory: every token run with its host time (ns from the start of the prompt), token, text, all ten counters of the card, status; the instance id from its metadata service |
| `demo_ddr.json` | the first prompt through the DDR4, same bitstream and image |
| `demo_sram_again.json` | the first prompt from the on-chip memory again, after the DDR4 |
| `demo_*.cast` | the same three runs as a real terminal (asciinema v2) |
| `logs/steps.sh`, `logs/session.log` | the commands as run on the instance and their log |
| `evidence/` | instance metadata, the loaded AFI, PCI functions, the commit of the host software, launch and termination |

Commands: `scripts/f2_demo_session.sh agfi-05420aa03c5406733 s5`, after
`scripts/f2_run.sh up --minutes 45 --session s5` and `setup`.
