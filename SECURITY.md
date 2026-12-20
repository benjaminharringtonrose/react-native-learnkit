# Security

Please report a security problem privately: open the repository's **Security** tab on GitHub
and choose **Report a vulnerability**. Don't file a public issue for it.

What the library promises about untrusted model files and inputs, and how that is tested, is
in the documentation's [Security](docs/security.md) page.

Fixes go into the latest release. Model files never need re-exporting for a security fix: the
checks are in the runtime.
