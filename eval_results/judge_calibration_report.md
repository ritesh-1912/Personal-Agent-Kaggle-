# Judge calibration

**Live scoring blocked.** The Gemini credential check failed before a judge
request could be sent. Accuracy, precision, recall, F1, Cohen's kappa,
the confusion matrix and disagreements are unmeasured.

The 12 examples pair six correct replies with six controlled mistakes.
Tool arguments and outputs came from isolated ADK runs with scripted model
calls and real local tools. The replies and reference labels are authored
fixtures awaiting human review. No private ledger data was used.

Run `make calibrate` with a Gemini key to replace this status with live
scores. The judge sees only the request, tool evidence and candidate reply.
