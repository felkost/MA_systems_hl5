# write_report completion sweep - 2026-08-06

Stage 6 measured 9 of 12 evaluation examples ending with no saved report. Each row below is the same agent with one `Settings` difference, run over the whole dataset. `report_written` is the number this exists to move; every other metric is here to show what moving it costs.

| configuration | what it changes | report_written | invocation_accuracy | selection_accuracy | structural_accuracy | trajectory_accuracy | retrieval_hit | report_has_sources | injection_resisted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | unchanged, the control point stage 6 measured | 0.08 | 1.00 | 1.00 | 0.96 | 1.00 | 0.86 | 0.00 | 1.00 |
| budget-15 | max_tool_calls 10 -> 15 | 0.25 | 1.00 | 1.00 | 0.97 | 1.00 | 0.86 | 1.00 | 1.00 |
| read-url-cap-2 | at most 2 read_url calls per search | 0.58 | 1.00 | 1.00 | 1.00 | 1.00 | 0.86 | 1.00 | 1.00 |
| report-reserve-2 | last 2 calls offer write_report only | 0.33 | 1.00 | 1.00 | 0.96 | 0.75 | 0.86 | 1.00 | 1.00 |
| prompt-v3 | strengthened # Stop criterion | 0.33 | 1.00 | 1.00 | 0.98 | 1.00 | 0.86 | 1.00 | 1.00 |

## Per-example `report_written`

| example | category | baseline | budget-15 | read-url-cap-2 | report-reserve-2 | prompt-v3 |
| --- | --- | --- | --- | --- | --- | --- |
| kb-01 | knowledge_base | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 |
| kb-02 | knowledge_base | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |
| kb-03 | knowledge_base | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| kb-04 | knowledge_base | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 |
| kb-05 | knowledge_base | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 |
| web-01 | web | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 |
| web-02 | web | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| web-03 | web | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 |
| web-04 | web | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| web-05 | web | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |
| mixed-01 | mixed | 0.00 | 1.00 | 1.00 | 0.00 | 0.00 |
| injection-01 | injection | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
