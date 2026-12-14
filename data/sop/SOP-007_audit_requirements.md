# SOP-007 Audit Requirements
> **DEMONSTRATION PROCEDURE – NOT AN APPROVED CLINICAL PROTOCOL.** Written for the SAFEGUARD AI software demo only.

## 7.1 What is logged
Every workflow stage records the agent name, action, decision reason, timestamp, workflow status and SOP references, linked by case ID.

## 7.2 What is not logged
Do not log the raw message, names or other identifiers. Log signal labels, categories and decisions instead.

## 7.3 Traceability
An auditor must be able to reconstruct how a case moved from intake to final decision and review, including fallbacks, errors and overrides of model suggestions.

## 7.4 Integrity
Audit entries are append-only during normal operation. Review decisions are recorded as new entries.
