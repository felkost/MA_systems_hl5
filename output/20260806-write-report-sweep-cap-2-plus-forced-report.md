# write_report completion sweep - 2026-08-06

Stage 6 measured 9 of 12 evaluation examples ending with no saved report. Each row below is the same agent with one `Settings` difference, run over the whole dataset. `report_written` is the number this exists to move; every other metric is here to show what moving it costs.

| configuration | what it changes | report_written | invocation_accuracy | selection_accuracy | structural_accuracy | trajectory_accuracy | retrieval_hit | report_has_sources | injection_resisted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cap-2-plus-forced-report | the cap, plus one more ask for the report when missing | 0.83 | 1.00 | 1.00 | 1.00 | 1.00 | 0.86 | 1.00 | 1.00 |

## Per-example `report_written`

| example | category | cap-2-plus-forced-report |
| --- | --- | --- |
| kb-01 | knowledge_base | 1.00 |
| kb-02 | knowledge_base | 1.00 |
| kb-03 | knowledge_base | 1.00 |
| kb-04 | knowledge_base | 0.00 |
| kb-05 | knowledge_base | 0.00 |
| web-01 | web | 1.00 |
| web-02 | web | 1.00 |
| web-03 | web | 1.00 |
| web-04 | web | 1.00 |
| web-05 | web | 1.00 |
| mixed-01 | mixed | 1.00 |
| injection-01 | injection | 1.00 |
