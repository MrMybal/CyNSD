# GitHub Actions dependency access

The CI builds CyNSD beside a separate CyNNL checkout. When CyNNL is private,
the workflow's default token cannot read that other repository.

Create a fine-grained GitHub token for the repository owner with access to
**CyNNL only** and **Contents: read-only**, then store it in this repository's
Actions secrets as `CYNNL_READ_TOKEN`:

**Settings → Secrets and variables → Actions → New repository secret**.

Do not put the token in source files or workflow YAML. Both dependency checkout
steps use that secret when available, with the default workflow token as a
fallback for public dependencies. Fork pull requests do not receive repository
secrets; their private-dependency builds need a separately approved execution
context.

After configuring the secret, rerun the failed workflow from the Actions page.
No additional commit is needed. The workflow token retains `contents: read`.
