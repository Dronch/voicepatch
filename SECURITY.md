# Security Policy

## Supported versions

VoicePatch is alpha software. Security fixes are provided only for the latest
published release; earlier releases do not receive backports.

| Version                  | Supported |
|--------------------------|-----------|
| Latest published release | Yes       |
| Earlier releases         | No        |

## Report a vulnerability

Report suspected vulnerabilities through
[GitHub private vulnerability reporting](https://github.com/Dronch/voicepatch/security/advisories/new).
Do not open a public issue or pull request containing vulnerability details.

Include enough information to reproduce and assess the issue:

- affected VoicePatch version or commit;
- affected component and embedded or standalone deployment mode;
- expected impact and a realistic attack scenario;
- minimal reproduction steps or proof of concept;
- known mitigations or workarounds;
- whether the issue has been disclosed anywhere else.

Redact credentials and unrelated user data. Do not submit raw tokens,
authentication headers, private keys, session or user identifiers, raw audio,
transcripts, full conversation content, or production data. Use synthetic data
and minimal logs whenever possible.

Reports are reviewed on a best-effort basis. The project does not promise a
fixed response or remediation time and does not currently operate a bug bounty
program. Please keep a report private while its impact and a coordinated
disclosure plan are being assessed.

## Non-security bugs

Use the [public issue tracker](https://github.com/Dronch/voicepatch/issues) for
ordinary defects that do not expose confidentiality, integrity, availability,
authentication, or authorization risks. If uncertain, report privately first.
