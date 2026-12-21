# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately through **GitHub private vulnerability
reporting**. Open the **Security** tab of this repository and choose **Report a
vulnerability** (`https://github.com/darg-labs/aumrie/security/advisories/new`).
Only maintainers can see the report. Do not put vulnerability details in public
issues, pull requests or discussions.

Please include the commit you tested, the component (`app/`, `aumrie/vlm`, ...),
steps to reproduce and the impact you expect. We acknowledge reports on the
advisory thread and credit you in the published advisory unless you prefer to
stay anonymous.

## Supported versions

aumrie is pre-alpha research software with no tagged releases. Fixes land on
`main`, so please reproduce on `main` before reporting.

## What to know before you deploy anything

- **Secrets come from the environment only.** VLM keys (`AUMRIE_VLM_API_KEY`)
  and S3 credentials (boto3's standard `AWS_*` variables or a profile) are
  never read from files in this repository. Never commit a `.env` file. The
  `.gitignore` excludes `.env*`.
- **The web app has no authentication.** It is a local demo. If you expose it
  beyond `127.0.0.1`, put it behind a reverse proxy with authentication and TLS.
  Anyone who can reach it can upload images, read every result, and post
  inventory events.
- **Uploads are untrusted input.** The app checks the extension, verifies that
  the file decodes as an image, caps the size (`AUMRIE_MAX_UPLOAD_MB`), and
  stores it under a random name. Model output is validated against the schema
  and rendered with autoescaping. The raw reply is shown as text, never as HTML.
- **Images leave the machine if you point the VLM at a hosted endpoint.** The
  default path is a local model. A fridge or kitchen photo can contain personal
  information, so decide deliberately before you send one to a third party.
- **Camera footage of people is personal data.** The interaction pipeline
  processes video of people's bodies (pose). Don't record or share door clips of
  anyone who hasn't agreed to it. The planned evaluation set has its own consent
  and licensing protocol (see `ROADMAP.md`).

## Scope

In scope: code, configuration, CI workflows and dependency pins in this
repository. Out of scope: vulnerabilities in upstream dependencies or model
weights (please report those upstream; we will still bump affected pins).
