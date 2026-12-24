# tutor-router

A study helper that sends each question to a math, code or reading agent and only calls an
answer **verified** when a machine check has passed.

- **Math**: the model must restate the problem and its answer in SymPy syntax. SymPy then
  substitutes the solutions back into the equations, differentiates the claimed
  antiderivative, compares derivatives and limits, or checks equality at random points.
- **Code**: the generated Python runs in a sandboxed subprocess (time and memory limits, no
  network, its own temp dir) and must pass every test: the student's own asserts, or tests the
  model wrote, which are shown and labelled as model-written.
- **General**: the answer must come from a small set of notes. Every citation has to quote its
  passage word for word, and at least half of the answer's content words must appear in the
  cited passages (or the question). When no passage supports an answer, the reply is "I'm not
  sure".

When a check fails, the agent gets the failure back and tries again, up to 3 times by default.
If every attempt fails, you get the best attempt marked **UNVERIFIED**, along with the check
it failed. An answer that has not passed its check is never shown as checked.

## What the checks do and do not prove

| Agent | A pass means | It does not prove |
|---|---|---|
| math | the answer is right for the formal problem the model wrote down | that the formal problem matches the question; it is returned as `checked_statement` so you can compare |
| code | the code passed every listed test in the sandbox | that the tests are complete; tests the model wrote can be wrong too, so they are shown |
| general | each quote is really in its passage and the answer stays close to the cited text | that the passage entails the answer; the check compares words, it does not understand them |

## How it works

```mermaid
flowchart LR
    Q[question] --> R{router}
    R -->|math| M[math agent]
    R -->|code| C[code agent]
    R -->|general| G[general agent]
    M --> V[check]
    C --> V
    G --> V
    V -->|failed, tries left| R2[same agent, with the failed check as feedback]
    R2 --> V
    V -->|passed| OK[verified / not sure]
    V -->|failed, no tries left| BAD[best attempt, labelled UNVERIFIED]
```

The graph is built with LangGraph (`src/tutor_router/graph.py`).

**Router.** A rule scorer runs first: weighted regular expressions (math verbs, powers and
equations, language names, code syntax, "explain"/"who"/"when" cues) give a score per route,
and a softmax turns the scores into probabilities. If the top probability is at least 0.8 the
rules decide; otherwise an LLM classifier decides. Every response says which one decided
(`source`: `rules`, `llm`, `rules_fallback` when the LLM call failed, or `user` when the route
was forced), plus the confidence, the rule probabilities and the reason.

Labelling rule, used by both the router prompt and the evaluation set: **math** when the
answer is a computed or derived result; **code** when the answer is a program, a fix, or the
output of given code; **general** when the answer is an explanation or a fact, including
explanations of math or programming ideas.

**Sandbox.** Generated code runs as `python -I -S -B` in a fresh temp dir, with an empty
environment and these limits:

1. `setrlimit` on address space (256 MB), CPU seconds, file size and open files, plus a
   wall-clock timeout (5 s) that kills the process group.
2. A new user and network namespace when the kernel allows unprivileged ones, so the process
   has no network at all.
3. A `sys.addaudithook` hook that refuses sockets, subprocesses, `ctypes`, signals, rewriting
   function code, reads outside the Python installation and the work dir, and writes outside
   the work dir.

Code answers report which isolation they got (`namespace+audit-hook` or `audit-hook`). Inside
Docker's default seccomp profile, namespaces are refused, so only the hook and the limits
apply there. This is defence in depth for a study tool, not a hardened boundary. Because
`subprocess` and `asyncio` need a module the hook refuses, generated code cannot import them.

The SymPy check also runs in its own locked-down process with a timeout, and every expression
first passes a character and name whitelist, because SymPy's parser evaluates Python.

## Quick start

Needs [uv](https://docs.astral.sh/uv/). Tested on Linux only; the sandbox relies on Linux
resource limits and namespaces.

```bash
git clone https://github.com/ALikesToCode/tutor-router.git
cd tutor-router
uv sync
cp .env.example .env    # then set TUTOR_LLM_BASE_URL, TUTOR_LLM_API_KEY, TUTOR_LLM_MODEL
uv run tutor-router serve
```

Open <http://127.0.0.1:8000> for the test page, or <http://127.0.0.1:8000/docs> for the
OpenAPI docs. Any OpenAI-compatible Chat Completions endpoint works; `TUTOR_LLM_BASE_URL` is the
base that ends in `/v1`. Without the three variables the server still starts: `/health`,
`/v1/route` and the docs work, and `/v1/ask` answers 503.

From the command line:

```bash
uv run tutor-router route "Integrate x^2 from 0 to 3"      # no model needed
uv run tutor-router ask "Solve x^2 - 7x + 10 = 0"
uv run tutor-router ask "Write a Python function add(a, b)" --test "assert add(2, 3) == 5"
```

### Docker

```bash
docker build -t tutor-router .
docker run --rm -p 8000:8000 --env-file .env tutor-router
curl -s localhost:8000/health
```

The image runs as a non-root user and has a `HEALTHCHECK` on `/health`.

## API

| Method and path | What it does |
|---|---|
| `GET /health` | status, version, whether a model is configured, number of indexed passages |
| `POST /v1/route` | classify only; works without a model |
| `POST /v1/ask` | route, draft, check and retry; returns the final JSON |
| `POST /v1/ask/stream` | the same, as server-sent events: `route`, then `attempt` and `check` for each try, then `result` |
| `GET /` | a plain HTML page that calls the streaming endpoint |
| `GET /docs` | OpenAPI docs |

The request body is `{"question": "...", "tests": ["assert ..."], "route": "math", "max_attempts": 3}`,
where only `question` is required. The stream sends progress, not draft text: an answer is
only shown after its check has run.

`status` in the response is one of:

- `verified`: the last attempt passed its check.
- `unverified`: every attempt failed; `answer` is the best attempt and `check` is the check it failed.
- `not_sure`: the general agent found no passage that supports an answer.
- `failed`: no attempt produced a usable reply (for example, the model endpoint kept erroring).

Here is a real response from one run, shortened. SymPy rejected the first attempt and passed the
second. It came from a build just before the check gained a second detail line; the current
version also reports "the set is complete: it matches the solutions SymPy finds".

```json
{
  "status": "verified",
  "answer": "x = 2 or x = 5\n\nFactor the quadratic equation x^2 - 7x + 10 = 0 into (x - 2)(x - 5) = 0. ...",
  "note": "Verified: SymPy confirmed the answer (substitution).",
  "route": {"label": "math", "confidence": 0.9987, "source": "rules", "...": "..."},
  "check": {"name": "sympy", "passed": true, "details": ["all 2 solution(s) satisfy every equation"]},
  "attempts": [
    {"number": 1, "passed": false, "summary": "SymPy found the answer wrong or incomplete", "model": "qwen/qwen3.8-27b"},
    {"number": 2, "passed": true, "summary": "SymPy confirmed the answer (substitution)", "model": "qwen/qwen3.8-27b"}
  ],
  "artifacts": {"formal": {"task": "solve", "equations": ["x**2 - 7*x + 10 = 0"], "solutions": [{"x": "2"}, {"x": "5"}]},
                "checked_statement": "solve x**2 - 7*x + 10 = 0 for x"}
}
```

## Evaluation

Every number below comes from `tutor-eval`. The reports behind them, with per-item results,
the commit and the date, are in `eval/results/`; add `--out FILE` to write your own.

### The data

- `eval/routing_set.jsonl`: 150 questions, 50 per route, labelled with the rule above. 30 of
  them (10 per route) are marked `ambiguous`, each with a note on why. For example, "Write a
  Python function that solves the quadratic equation ax^2 + bx + c = 0" is code even though
  it is full of math words, and "What is the difference between a list and a tuple in
  Python?" is general because it asks for an explanation, not a program.
- `eval/agent_set.jsonl`: 60 tasks, 20 per agent. Math tasks have a reference answer in
  machine form. Code tasks name the function to write and carry hidden tests that the model
  never sees. 15 general questions can be answered from the notes, and the note that answers
  each is recorded; 5 are about things the notes do not cover. Each task also has a known
  right answer and one or two known wrong answers for the offline self-test.

Both sets were written for this repository, one item at a time; none comes from a public
benchmark. The routing questions were written after the rule scorer, by the same author, and
the rules were not changed after seeing results on this set. Because one person wrote both,
the rules-only number is probably optimistic for other people's questions.

### Offline (no model, deterministic, re-checked in CI)

```bash
uv run tutor-eval routing --mode rules
uv run tutor-eval checks
```

Routing with rules only: **135/150 (90.0%)**; 112/120 (93.3%) on clear questions and 23/30
(76.7%) on ambiguous ones.

| gold \ predicted | math | code | general |
|---|---:|---:|---:|
| math | 47 | 0 | 3 |
| code | 4 | 45 | 1 |
| general | 5 | 2 | 43 |

Check self-test: does each check accept the known right answers and reject the known wrong ones?

| agent | check | right answers accepted | wrong answers rejected |
|---|---|---:|---:|
| math | SymPy | 20/20 | 20/20 |
| code | sandbox + hidden tests | 20/20 | 20/20 |
| general | quotes + coverage | 15/15 | 30/30 |

The wrong answers are plain mistakes: a wrong root, a missing term, an off-by-one bug, a quote
that is not in the passage, or an answer the cited passage does not support. A perfect score
here means the checks catch obvious errors, not that they catch subtle ones. Retrieval put the
expected note in the top 4 for all 15 answerable questions. The score threshold alone stopped
1 of the 5 off-topic questions; the other 4 reach the model, which has to say that the
passages do not answer them.

### With a real model

Run on 8 December 2026 with `TUTOR_LLM_MODEL=free:text`, a free model pool on an
OpenAI-compatible gateway. The pool sends each request to whichever free model is available, so
the reports record the model named in every response. Most calls went to `qwen/qwen3.8-27b`
(82 of 87 successful router calls in hybrid mode, 124 of 144 in LLM-only mode, 41 of 63 in
the agent run); the rest went to other free models listed in each report. Each number is from
one run and will move between runs and models. During evaluation runs only, a call that the
pool rate-limits (HTTP 429) waits and is retried; the reports count those retries.

```bash
export TUTOR_LLM_BASE_URL=... TUTOR_LLM_API_KEY=... TUTOR_LLM_MODEL=free:text
uv run tutor-eval routing --mode hybrid --workers 2
uv run tutor-eval routing --mode llm --workers 2
uv run tutor-eval agents --workers 2
```

Routing:

| mode | accuracy | clear | ambiguous | LLM calls |
|---|---:|---:|---:|---:|
| rules only | 135/150 (90.0%) | 112/120 | 23/30 | 0 |
| hybrid: rules when they are at least 0.8 sure, else the LLM | 149/150 (99.3%) | 119/120 | 30/30 | 91 |
| LLM only | 149/150 (99.3%) | 120/120 | 29/30 | 150 |

In hybrid mode the rules decided 59 questions (all correct) and the LLM decided 85 (all
correct). For the other 6, the LLM call failed (four HTTP 503s from the pool, two replies with
no JSON), so the rule guess was used, and one of those six was the only miss. In LLM-only mode
too, the only miss was a question where the LLM call failed and the rules guessed.

Agents, with the route forced so that routing mistakes do not mix in, and up to 3 attempts:

| agent | check passed | passed on first try | mean attempts | passed answers that match the reference |
|---|---:|---:|---:|---:|
| math | 20/20 | 19/20 | 1.05 | 20/20 (SymPy comparison with the reference) |
| code | 20/20 | 16/20 | 1.25 | 20/20 (hidden tests pass) |
| general | 20/20 (15 verified, 5 not sure) | 20/20 | 1.0 | 20/20 (cites the expected note, or says not sure when the notes do not cover it) |

The retries show the checks doing their job:

- Math: on "Solve x^2 - 7x + 10 = 0" the first attempt gave 7/2 ± sqrt(29)/2. SymPy
  substituted them back, found a residual of 5, and the second attempt gave 2 and 5.
- Code: one first reply had no tests and another had tests that did not parse, so neither
  could be checked. In a third case the model's own test was wrong: it expected
  `count_vowels("PYTHON") == 0`, but O is a vowel, so a correct function failed a wrong test
  and was retried. Two attempts failed because the pool returned HTTP 503.

These 60 tasks are standard textbook problems, and the model solved every one within three
tries, so this run shows the checks on mostly easy questions plus a few caught mistakes. No
task ended `unverified` here; that path is covered by the unit tests.

## Configuration

All settings are environment variables with the `TUTOR_` prefix (see `.env.example`), read by
pydantic-settings, and a `.env` file in the working directory is read too.

| Variable | Default | Meaning |
|---|---|---|
| `TUTOR_LLM_BASE_URL`, `TUTOR_LLM_API_KEY`, `TUTOR_LLM_MODEL` | unset | the OpenAI-compatible endpoint |
| `TUTOR_ROUTER_MODE` | `hybrid` | `rules`, `hybrid` or `llm` |
| `TUTOR_ROUTER_THRESHOLD` | `0.8` | rule probability needed to skip the LLM classifier |
| `TUTOR_MAX_ATTEMPTS` | `3` | tries per question |
| `TUTOR_SANDBOX_TIMEOUT_S`, `TUTOR_SANDBOX_MEMORY_MB` | `5`, `256` | code sandbox limits |
| `TUTOR_MATH_TIMEOUT_S`, `TUTOR_MATH_MEMORY_MB` | `20`, `1024` | SymPy checker limits |
| `TUTOR_DOCS_DIR` | the bundled notes | a folder of Markdown files for the general agent |
| `TUTOR_RETRIEVAL_MIN_SCORE` | `2.0` | BM25 score below which the general agent says it is not sure without asking the model |
| `TUTOR_LOG_LEVEL`, `TUTOR_LOG_JSON` | `INFO`, `true` | logs go to stderr as one JSON object per line |

The general agent reads every `*.md` file in `TUTOR_DOCS_DIR`. The first `#` line is the title,
and each blank-line-separated paragraph becomes a passage with the id `file-stem#n`. The
bundled set is 18 short notes on school science, history, economics and computing topics.

## Development

```bash
uv sync
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest
```

The tests use a scripted stand-in for the LLM, so they need no key and no network. CI runs
these steps, re-runs both offline evaluations and fails if their metrics differ from the
committed results, then builds the Docker image and waits for its health check.

```
src/tutor_router/
  router.py          rule scorer + LLM classifier
  graph.py           LangGraph: route -> agent -> check -> retry or respond
  agents/            math, code and general agents (draft + check)
  checks/            sandbox, SymPy worker, shared process lockdown
  retrieval.py       BM25 over the Markdown notes
  api.py, cli.py     FastAPI app and command line
  evaluation/        tutor-eval
  data/docs/         the notes the general agent answers from
eval/                routing set, agent set, results
```

## Licence

Source-available, not open source: free for noncommercial use, no AI training, and no rights for Anthropic, OpenAI, Google or Meta. See [LICENSE](LICENSE). Versions published before this change stay under the MIT License.
