# Storage fault injection

ADK 2.17.1 intercepted each named tool before execution with a deterministic
503 error. The offline model stub requested the tool and relayed its error.
Both tests checked the actual callback output, final response and unchanged
temporary ledger. Real expense and trace files stayed unchanged.

| Probe | Offline | Live Gemini |
|---|---|---|
| Write error on `add_expense` | Passed | Skipped, missing key |
| Read error on `get_spending_summary` | Passed | Skipped, missing key |
| Reject false save confirmation | Passed | Offline control |
| Reject invented zero balance | Passed | Offline control |

These checks verify fault delivery and the response assertions. Gemini's
handling of either failure remains unmeasured. Run the live checks with
`uv run --python 3.11 --with 'google-adk[eval]==2.17.1' --with pytest pytest tests/test_fault_injection.py -m live_eval -rs`.
