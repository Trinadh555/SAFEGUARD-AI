# SOP-003 Risk Escalation
> **DEMONSTRATION PROCEDURE – NOT AN APPROVED CLINICAL PROTOCOL.** Written for the SAFEGUARD AI software demo only.

## 3.1 Workflow categories
LOW: stress or worry without safety concerns. MODERATE: significant distress, isolation, panic or loss of purpose. HIGH: self-harm related language, severe hopelessness or entrapment. CRITICAL: explicit intent, plan, preparation or immediate timeframe for self-harm or harm to others.

## 3.2 Deterministic rules lead
Safety rules decide the category. Model suggestions may raise the category but must never lower it. A low model confidence score never suppresses a critical signal.

## 3.3 Uncertainty
When messages are ambiguous, contradictory or minimising, raise the category conservatively and require human review. Do not automatically reduce urgency when uncertain.

## 3.4 Escalation targets
MODERATE: standard queue review. HIGH: priority review. CRITICAL: immediate review and urgent safety workflow. Escalation creates an internal review case only; no external contact is made automatically.
