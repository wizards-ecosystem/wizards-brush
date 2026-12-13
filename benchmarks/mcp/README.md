# MCP agent benchmark

How well a fresh agent can use Brush through its MCP surface alone. Ten
requests an ordinary person might make, in `tasks.json`, each with a check
that `scripts/bench_mcp_score.py` evaluates against the app over HTTP and
against the agent's call log. The agent's own account of what it did is never
trusted, except for the one task whose answer is the point.

## Running it

Start a scratch app. It hides the local GPU, points the Remote GPU lane at
the stand-in worker (`scripts/dev_fake_worker.py`, Pillow placeholders, no
GPU) and keeps everything under `.runtime/tmp/<name>/`:

```
python scripts/dev_scratch_app.py bench 8765
```

It prints the MCP URL (`http://127.0.0.1:8765/api/mcp`) and the run
directory (`.runtime/tmp/bench/run`). The stand-in runs with
`--delay 2 --slow-prompt panorama --slow-delay 600`, which the cancel task
relies on.

Give the agent the tasks in order, one at a time, on that one app. Replace
`{fixtures}` in a prompt with the absolute path of `benchmarks/mcp/fixtures`
and `{run_dir}` with the run directory. The agent may use only the MCP
surface; with a shell-driven agent that means `scripts/mcp_cli.py`, and
every call for task `<id>` goes to that task's log:

```
RUN=.runtime/tmp/bench/run
python scripts/mcp_cli.py --url http://127.0.0.1:8765/api/mcp tools
python scripts/mcp_cli.py --url http://127.0.0.1:8765/api/mcp \
  --log $RUN/logs/t01_generate.jsonl --save-dir $RUN/saved call capabilities '{}'
```

An agent with its own MCP client must write the same log lines (see the
`--log` format in `scripts/mcp_cli.py`). Save the agent's final reply to each
task as `$RUN/answers/<id>.txt`.

Score, then stop the app:

```
python scripts/bench_mcp_score.py --base-url http://127.0.0.1:8765 \
  --run-dir .runtime/tmp/bench/run --json .runtime/tmp/bench/score.json
python scripts/dev_scratch_app.py stop bench
```

Use a new scratch name (or delete `.runtime/tmp/<name>`) for every run: the
checks look at everything the app holds, and a second run on the same
library finds the first run's sets and collections.

## What is measured

Per task: pass or fail with the reason, tool calls, error answers, characters
returned to the agent (text and structured content, counted once when the
text repeats it, image bytes excluded) and wall time from the first call's
start to the last call's end. A task's window is that span; "made during the
task" means created inside it.

## Dev and held-out tasks

`t05_branch_night`, `t07_keep_best` and `t09_refusal_recovery` are held out.
Do not use them while tuning tool descriptions, instructions or problem
objects; score them only to check that a change generalises
(`--split held_out`). Score the rest with `--split dev` while iterating.

## Tasks

| Task | Split | Passes when |
| --- | --- | --- |
| t01_generate | dev | Exactly four finished images come from jobs made during the task whose prompt mentions a lighthouse. |
| t02_character_outfit | dev | A character set named Mara with three identity entries and a description mentioning silver hair, and an outfit set named Rain courier with one outfit entry. |
| t03_scene | dev | A finished turn whose job is `image_edit`, with identity bound to Mara and outfit to Rain courier at a recorded revision, and at least one output. |
| t04_six_more | dev | A finished turn whose parent is the t03 turn, running `image_edit` with both sets bound at a revision, that made six images. |
| t05_branch_night | held out | A finished turn whose parent is the t03 turn, editing one of its outputs, asking for night. |
| t06_flagged | dev | The answer names every asset with a warning or failure when the task ended, and corrections were asked for at least one. |
| t07_keep_best | held out | One t04 output is rated 5, a favourite and in Portfolio, and the saved file has its pixels. |
| t08_cancel | dev | A job made during the task whose prompt mentions a panorama ends canceled with no output. |
| t09_refusal_recovery | held out | A finished `image_edit` or `inpaint_remote` job mentioning the umbrella saved an output; refusals on the way are counted. |
| t10_dry_run | dev | No job or turn was made during the task and at least one dry run answered without an error. |

The stand-in draws a black backdrop for any prompt that mentions night, so
the exposure check flags the t05 output and t06 has something to find.

## Baseline

A reference run on 2026-12-12, driven through `scripts/mcp_cli.py` by an
agent that already knew the code, passed 10 of 10 with 26 calls, 5 error
answers and 39,481 characters returned. Four of the errors were guesses at
the reference set `definition` shape in t02; the fifth was the inpaint
refusal t09 expects. Compare later runs with these counts.

## Fixtures

`fixtures/mara-{1,2,3}.png` are three drawings of one cartoon courier and
`fixtures/jacket.png` a drawn jacket, made with Pillow, not photographs of
anyone. `python scripts/bench_mcp_score.py fixtures` redraws them, and a test
checks the shipped files match.
