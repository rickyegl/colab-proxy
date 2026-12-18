# colab-proxy

Lets Claude start a Colab runtime (an L4 GPU, say), run Colab CLI commands on
it and read the output, while your Colab sign-in stays in this repo's Actions
secrets and nowhere else.

```
Claude ──push requests/<id>/run.sh──▶ main ──▶ Actions job (signs in from the secret)
                                                    │  runs run.sh: colab new / exec / ssh / download / stop
Claude ◀──── outbox branch: results/<id>/ ◀─────────┘  output.log, exit_code, files/
```

## Setup from a phone (once)

1. Open <https://codespaces.new/rickyegl/colab-proxy> and tap
   **Create codespace**. Wait for the terminal at the bottom (a minute or two).
2. In the terminal, type `bin/phone-setup.sh` and press Enter.
3. Google's sign-in page opens in a new tab (tap **Open** if VS Code asks;
   the link is also in `SIGN-IN.md`, opened in the editor). Approve, copy the
   code Google shows, and paste it into `PASTE-CODE-HERE.txt` in the editor
   (it saves by itself) or into the terminal.
4. If it then shows a GitHub code: copy it, open
   <https://github.com/login/device>, paste it and approve.
5. When it says **Done**, delete the codespace at
   <https://github.com/codespaces>. The script has already removed the
   sign-in from it.

## Setup (once, on your own computer)

Needs macOS, Linux or WSL (the Colab CLI doesn't run on plain Windows), and
the GitHub CLI `gh` signed in to your account.

1. Install the Colab CLI with a file keyring, so the export in step 3 works
   the same everywhere:

   ```bash
   uv tool install google-colab-cli --with keyrings.alt
   # or: pipx install google-colab-cli && pipx inject google-colab-cli keyrings.alt
   export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring
   ```

2. Sign in. This opens Google's page; approve, and paste the code Google
   shows back into **your own** terminal:

   ```bash
   colab sessions
   ```

3. Put the sign-in into the secret without it ever showing on screen:

   ```bash
   gh repo clone rickyegl/colab-proxy && cd colab-proxy
   bin/export-token.sh | gh secret set COLAB_CLI_TOKEN --repo rickyegl/colab-proxy
   ```

   No `gh`? Use `bin/export-token.sh | pbcopy` (macOS) and paste it at
   Settings > Secrets and variables > Actions > New repository secret, named
   `COLAB_CLI_TOKEN`.

4. Optional: remove the copy on your computer with `colab logout`. That only
   deletes the local copy; the secret keeps working.

The secret name is **COLAB_CLI_TOKEN**. Its value is the JSON the Colab CLI
keeps in its keyring (an OAuth refresh token for Google's Cloud SDK client,
with the Colab scopes).

### Turning it off

- Delete the secret (Settings > Secrets and variables > Actions), or
- revoke it at <https://myaccount.google.com/permissions> ("Google Cloud SDK").
  That also signs out the Colab CLI and `gcloud` everywhere else they use the
  same grant.

### Stopping runtimes from your phone

Actions > **colab** > Run workflow, type `colab stop --all`, run. Any typed
script works the same way (`colab sessions`, `colab usage`).

## How it keeps the sign-in in GitHub

- Only the "Sign in from secret" step gets the secret. It writes it to the
  runner's own file keyring, which goes away with the runner when the job ends.
- Its parts (access and refresh token) are masked in the job log.
- Everything a request prints, and every file it returns, passes through
  `bin/redact.py`, which replaces the sign-in and the runtime tokens with
  `[REDACTED]` before anything is logged or committed.
- The session list carried between runs (`outbox:state/sessions.json`) has
  its tokens blanked; the CLI fetches fresh ones from Google when it needs
  them.

One limit to be plain about: anyone who can push to this repo can change a
workflow to read the secret. Keep push access to people (and apps) you'd
trust with your Colab account.

## Sending requests (for Claude)

```bash
client/ask.sh -c 'colab sessions && colab usage'              # check, spends nothing
client/ask.sh -t 10 -c 'colab new -s l4 --gpu L4'             # starts an L4: spends compute units
client/ask.sh -f train.py -t 60 -c 'colab exec -s l4 -f train.py'
client/ask.sh -c 'colab ssh -s l4 -- nvidia-smi'
client/ask.sh -c 'colab download -s l4 /content/out.csv "$OUT/out.csv"'
client/ask.sh -c 'colab stop -s l4'
client/ask.sh -r <id>                                         # an earlier result
```

A request is a folder `requests/<id>/` on main with a `run.sh` and any files
it needs. `run.sh` runs with bash on the runner, from its own folder, with
`colab` signed in:

- `$OUT` is a folder; files written there come back in
  `outbox:results/<id>/files/` (45 MB a file, 90 MB a request).
- `timeout_minutes` in the folder sets its time limit (default 30, and a job
  stops after about 5 hours 50 minutes in all).
- The result is `outbox:results/<id>/` with `status`, `output.log`,
  `exit_code` and `files/`.
- Requests run one at a time, oldest first. A request is never run twice:
  if a job is cut off, its request is marked `interrupted` and left alone, so
  a `colab new` can't start a second runtime by accident.

Tips:

- Name sessions (`-s l4`). Names carry over between runs. A runtime that's
  running with no saved name is picked up as `adopted-<last 6 of endpoint>`.
- Long training: start it in the background on the runtime
  (`colab ssh -s l4 -- 'nohup python train.py > /content/train.log 2>&1 &'`)
  and read the log in later requests, rather than holding a job open.
- Each request takes about a minute of Actions time before the command runs
  (installing the CLI). Private repos get 2,000 free Actions minutes a month
  on GitHub Free.

## Files

| Path | What it does |
|---|---|
| `.github/workflows/colab.yml` | the workflow: on pushes under `requests/` and on manual runs |
| `bin/install.sh` | installs a pinned `google-colab-cli` in a venv |
| `bin/restore-auth.sh` | secret → runner keyring, with masking |
| `bin/process.sh` | runs pending requests, pushes results to `outbox` |
| `bin/finish.sh` | marks requests a cut-off job didn't finish |
| `bin/redact.py` | strips tokens from output and files |
| `bin/state.py` | carries named sessions between runs, without tokens |
| `bin/export-token.sh` | on your computer: sign-in → `gh secret set` |
| `bin/phone-setup.sh`, `bin/phone_signin.py`, `.devcontainer/`, `.vscode/` | the same in one go, from a Codespace |
| `client/ask.sh` | sends a request and waits for its result |
