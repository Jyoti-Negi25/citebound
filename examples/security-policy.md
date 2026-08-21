# Security Policy

## Access control

Production database credentials are rotated every 90 days. Access requires
hardware multi-factor authentication and is granted through the access request
workflow, never directly.

Service accounts are scoped to a single environment. A credential that works in
staging must not work in production.

## Incident response

A severity one incident must be acknowledged within fifteen minutes. The on-call
engineer opens an incident channel and names an incident commander before any
remediation begins.

Post-incident reviews are written within five working days and are blameless.

## Data retention

Application logs are retained for 90 days. Backups are retained for one year and
are restored-tested quarterly.
