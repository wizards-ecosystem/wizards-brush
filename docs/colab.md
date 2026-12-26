# Colab

> This guide applies to Brush v0.5.0: use it to recover a Colab session started
> with that release. For the current setup, see
> [Remote GPU](remote-gpu.md#retired-cloud-rentals).

In v0.5.0, the `colab` provisioner starts a session host on your own Google Colab account,
connects to it and stops it, the same way the [Runpod](runpod.md) provisioner
does with a pod. It spends your Colab compute units for as long as the session
exists.

## Setting it up

Install the Colab CLI (`google-colab-cli`, command `colab`) and sign in once by
running `colab sessions`. The CLI keeps its own sign-in; the app holds no
Google credential. An OpenSSH client (`ssh`, `ssh-keygen`) is also required.

```bash
REMOTE_GPU_PROVISIONER=colab
COLAB_CLI=colab              # or a path to it
COLAB_GPU=L4                 # T4, L4 or A100
COLAB_HIGH_MEM=false
COLAB_QUANT=4bit
COLAB_SESSION=brush          # the session name the app creates
COLAB_IDLE_STOP_MINUTES=30   # 0 turns the idle stop off
```

Set `COLAB_QUANT=none` before starting a session to load models in bf16 on
Colab without changing this machine’s `LOCAL_QUANT`. The default `4bit` uses
NF4 for supported local models and allows the Qwen edit fallback. With
`none`, a Qwen edit that needs that fallback will fail its fit check.

A T4 standard runtime has 12 GB of RAM, which is too little for most models.

Under WSL, `COLAB_CLI` may name a Windows `colab.exe`. The app then runs it from
its own folder, where it finds its sign-in, and gives it Windows paths
(`C:/...`, or `//wsl.localhost/<distro>/...` for files inside WSL).

## Start

**Start GPU** in Models and hardware runs these steps; the control shows each one.

1. **Creating the session.** Refused when a session named `COLAB_SESSION` exists
   that this app did not start, and when Colab refuses the allocation (no
   capacity, or too many sessions on the account). The refusal names another
   GPU type to try. Nothing is left running.
2. **Uploading.** The files of this install are packed and sent with
   `colab upload`: in a git checkout, every tracked and untracked file that is
   not ignored, as it is on disk, so uncommitted changes are included (the
   control says so); in a release bundle, the files in `MANIFEST.sha256`.
   Every file `build_id()` hashes is always included, so the session reports
   the same build as this app. `.env`, `output/`, `.runtime/`, `.venv/` and
   `models/` are never sent. The repository is not cloned, so unreleased
   commits and forks work.
3. **Installing.** One SSH connection runs `make bootstrap && make install`
   on the session. About two minutes.
4. **Starting.** The same connection starts the app with `SESSION_HOST=true`,
   `WARM_UP=false`, a fresh random `API_TOKEN` and this install's model slots
   (`host_config.deploy_env()`). The token travels on the connection's input,
   never on a command line, and is stored here as the Remote GPU secret.
5. **Connecting.** A second SSH process forwards a free loopback port to the
   host's port 8000, and the app's Remote GPU URL is set to it. Start is done
   when `/api/host/health` answers through the forward.

The SSH key is the app's own (`.runtime/colab/id_ed25519`, mode 600), made on
first use. No public tunnel is opened.

A step that fails is named with the CLI's or the installer's own message,
secrets and local paths removed, and the session is stopped so it does not keep
spending. Weights download on first use, so the first job on each model is slow.

## Status, reconnect and stop

The control shows the hardware, the usage rate and the balance from
`colab usage` (never an assumed price), whether the forward is up, and when the
idle stop will happen.

A Colab runtime allows one SSH connection at a time, so the forward occupies
it: close it before you `ssh` into the session yourself. If the forward closes,
the control says so and **Reconnect** opens a new one. When the slot is still
held by the app's own previous connection, Reconnect replaces it with
`--force`. The forward ends when the app exits or stops the session.

**Stop** closes the forward, runs `colab stop -s <name>` and clears the Remote
GPU URL. It stops only the session the app created: it checks that the listed
session with that name has the id the app recorded, and never stops anything
else. Calling it twice is harmless. A stop the CLI does not confirm keeps the
session on screen as "stop not confirmed", like Runpod's.

## Spending

- **Idle stop.** The app stops the session it started after
  `COLAB_IDLE_STOP_MINUTES` with no remote job queued or running, logs it and
  shows the reason in the control until the next start. The clock starts when
  the session becomes ready, and again when the app restarts.
- **On exit.** With `REMOTE_GPU_STOP_ON_EXIT=true` (the default) a clean
  shutdown stops the session.
- A crash or a lost machine runs neither. Check `colab sessions` and stop it
  there.
