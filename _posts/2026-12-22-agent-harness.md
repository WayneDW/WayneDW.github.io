---
title: 'Inside the Agent Harness'
subtitle: A practical walkthrough for building a mini Codex from scratch.
date: 2026-12-22
permalink: /posts/agent-harness/
categories: [Agent]
---

An LLM only generates text. What turns it into a coding agent is the **harness**: the software that runs its tool calls, manages its context, and feeds the results back. Conceptually,

$$\begin{align}
\mathrm{Agent \approx LLM + Harness + Tools}.\notag
\end{align}$$

After studying [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) {% cite deepseek_harness_github %} and [OpenAI Codex](https://github.com/openai/codex) {% cite openai_codex_github %}, I gathered the five components that helped me most and rebuilt them as a mini Codex in Python:

| Module | DeepSeek Harness | Codex |
|---|---|---|
| [Agent Loop](#agent-loop) | [agent-loop](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/core/agent-loop/README.md) | [session/turn.rs](https://github.com/openai/codex/blob/main/codex-rs/core/src/session/turn.rs) |
| [Tool Engineering](#tool-engineering) | [tools](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/core/tools/README.md) | [tools/router.rs](https://github.com/openai/codex/blob/main/codex-rs/core/src/tools/router.rs) |
| [Context Engineering](#context-engineering) | [compaction](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/compaction/README.md) | [context_manager/history.rs](https://github.com/openai/codex/blob/main/codex-rs/core/src/context_manager/history.rs) |
| [Execution Environment](#execution-environment) | [tool-bash](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/shell/tool-bash/README.md) | [tools/orchestrator.rs](https://github.com/openai/codex/blob/main/codex-rs/core/src/tools/orchestrator.rs) |
| [Agent Skills](#agent-skills) | [skills](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/subsystems/skills.md) | [skill loading](https://developers.openai.com/codex/skills) |

The Python code is written for learning. It keeps the ideas and leaves out what a production harness needs around them, such as async I/O, timeouts and retries. It needs Python 3.12+ and PyYAML; the blocks build on each other in order.


## Agent Loop

A user turn usually takes several model calls. We use one toy repair throughout: `calc.py` defines `add(a, b)` but returns `a-b`, so its test fails.

```python
# step 0: run_tests()                                  → exit_code 1
# step 1: read_file(calc.py), read_file(test_calc.py)  → contents + revisions
# step 2: edit_file(a-b → a+b), run_tests()            → exit_code 0
# step 3: no tool call                                 → stop, verdict: passed
```

After each step, the harness appends the tool results to the conversation and calls the model again.

#### Message Protocol and Streaming

The model maps messages and tool definitions to a reply, which contains text, tool calls, or both. One reply may call the same tool several times, as in step 1, so each call carries an ID that links it to its result.

```python
def chat_model(client, model):
    def sample(messages, tools):
        stream = client.chat.completions.create(
            model=model, messages=messages, tools=tools, stream=True)
        return collect(stream)
    return sample
```

The reply is streamed, so that text can be displayed as it arrives. Tool arguments, however, come in fragments, e.g. `{"pa` and then `th": "calc.py"}`, and must be assembled before the call can run.

```python
def collect(stream):
    text, calls = "", {}
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta

        # 1. Gather and display the text.
        if delta.content:
            text += delta.content
            print(delta.content, end="", flush=True)

        # 2. Gather the tool calls (not executed yet).
        for part in delta.tool_calls or []:
            call = calls.setdefault(part.index, {"id": "", "name": "", "arguments": ""})
            call["id"] = part.id or call["id"]
            call["name"] += part.function.name or ""
            call["arguments"] += part.function.arguments or ""

    # 3. Assemble the complete reply.
    message = {"role": "assistant", "content": text}
    if calls:
        message["tool_calls"] = [
            {"id": c["id"], "type": "function",
             "function": {"name": c["name"], "arguments": c["arguments"]}}
            for c in calls.values()]
    return message
```

#### Loop and Termination

The loop calls the model, runs the requested tools, and repeats until the model stops asking for tools or reaches the step limit. Each step keeps a reply together with its tool results, so that compaction never separates them.

A model that stops is not necessarily a model that succeeded, so `verify` checks the workspace independently.

```python
def run_turn(task, sample, registry, context, verify, max_steps=12):
    steps = []   # one step = [assistant message, tool result, tool result, ...]
    for _ in range(max_steps):
        # 1. Call the model with the current context.
        message = sample(context.build(task, steps), registry.schemas())

        # 2. Run the requested tools and record the step.
        calls = message.get("tool_calls", [])
        steps.append([message] + registry.batch(calls))

        # 3. No tool call means that the model considers the task finished.
        if not calls:
            break

    # 4. Check the workspace, whatever the model claims.
    return message.get("content"), verify()
```

DeepSeek separates the [Agent handle](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/core/agent/README.md), which supports input, steering and cancellation, from the driver in `dsh-agent-loop`. In Codex, [regular.rs](https://github.com/openai/codex/blob/main/codex-rs/core/src/tasks/regular.rs) invokes the turn loop in [turn.rs](https://github.com/openai/codex/blob/main/codex-rs/core/src/session/turn.rs), where `needs_follow_up` decides whether another model request is needed, e.g. after tool results or new user input.


## Tool Engineering

A tool is a **schema**, which tells the LLM how to call it, plus a **handler**, which does the work. Keeping them separate lets us add tools without touching the agent loop.

#### Tool Selection

The LLM decides whether to call a tool, which one to use, and what arguments to pass. The description tells it when a tool is useful; the schema tells it what arguments the tool expects.

Our mini Codex has five tools, each implemented in a later section. The table below lists their closest counterparts in Codex and DeepSeek Harness, which also offer many others, such as web search and subagents.

| Mini Codex | Codex | DeepSeek Harness | Typical use |
|---|---|---|---|
| `read_file` | `exec_command` | `read` | Inspect the implementation or a failing test. |
| `edit_file` | `apply_patch` | `edit` | Apply a targeted change to a known file revision. |
| `run_tests` | `exec_command` | `bash` | Verify the current implementation. |
| `read_log` | – | – | Retrieve details omitted from a long tool output. |
| `load_skill` | `skills.read` | `skill` | Load instructions for a particular task. |

The choice appears in the reply as a tool name and its arguments. For example, to inspect `calc.py`, the model returns

```python
{"id": "call_1", "type": "function",
 "function": {"name": "read_file", "arguments": '{"path": "calc.py"}'}}
```

and the harness looks up `read_file` and runs `read_file(path="calc.py")`.

The harness controls the rest: which tools are available, whether a call is allowed, and which handler runs.

#### Function Calling: Schema and Registry

Type annotations already contain most of the schema. For `read_file(path: str)`, `path` is a required string, and the docstring becomes the description.

```python
import inspect   # read the signature of a Python function

TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}

def describe(fn):
    params = inspect.signature(fn).parameters.values()
    return {
        "name": fn.__name__,
        "description": fn.__doc__,
        "parameters": {
            "type": "object",
            "properties": {p.name: {"type": TYPES[p.annotation]} for p in params},
            "required": [p.name for p in params if p.default is p.empty],
        },
    }
```

The registry maps each name to its schema and handler. Any failure, such as an unknown tool or a wrong argument, is returned to the model as a tool result, so that it can correct itself.

```python
import json
from concurrent.futures import ThreadPoolExecutor   # run parallel tools
from itertools import groupby                       # group consecutive calls

class Registry:
    def __init__(self):
        self.tools = {}         # name -> (schema, handler)
        self.parallel = set()   # names of tools that may overlap

    # Register a tool: the schema is for the model, the function is for us.
    def add(self, fn, schema=None, parallel=False):
        schema = schema or describe(fn)
        self.tools[schema["name"]] = schema, fn
        if parallel:
            self.parallel.add(schema["name"])

    def schemas(self):
        return [{"type": "function", "function": schema}
                for schema, _ in self.tools.values()]

    def invoke(self, call):
        try:
            # ★★★ Look up the tool chosen by the model, then run it.
            _, fn = self.tools[call["function"]["name"]]
            result = fn(**json.loads(call["function"]["arguments"]))
        except Exception as error:   # let the model see it and retry
            result = {"error": repr(error)}
        return {"role": "tool", "tool_call_id": call["id"],
                "content": json.dumps(result)}
```

#### Parallel Tool Calls

Reads change nothing, so they can run in parallel; edits and tests must run one by one. In our mini Codex, `read_file` and `read_log` are parallel, while `edit_file`, `run_tests` and `load_skill` are serial. For example, given `read(A), read(B), edit(A), run_tests()`, the harness runs the two reads together, then the edit, then the tests. The results are returned in the order of the calls.

```python
    # class Registry (continued)
    def batch(self, calls):
        is_parallel = lambda call: call["function"]["name"] in self.parallel
        results = []
        # Group consecutive calls of the same kind: [read, read], [edit, test].
        for parallel, group in groupby(calls, key=is_parallel):
            if parallel:   # run together
                with ThreadPoolExecutor() as pool:
                    results += pool.map(self.invoke, group)
            else:          # run one by one
                results += map(self.invoke, group)
        return results
```

The model never sees the parallel flag. It lists several calls in one reply when none of them needs the result of another, and the harness decides how to run them by looking up each name:

```python
# From the harness: the names registered with parallel=True.
parallel = {"read_file", "read_log"}

# From the model: four calls in one reply ("type" is omitted).
calls = [
    {"id": "1", "function": {"name": "read_file", "arguments": '{"path": "A.py"}'}},
    {"id": "2", "function": {"name": "read_file", "arguments": '{"path": "B.py"}'}},
    {"id": "3", "function": {"name": "edit_file", "arguments": '{"path": "A.py", ...}'}},
    {"id": "4", "function": {"name": "run_tests", "arguments": '{}'}},
]

# Is the name in the parallel set?
[call["function"]["name"] in parallel for call in calls]
# → [True, True, False, False]
#    1 and 2 run together, then 3, then 4
```

Both harnesses default to serial execution. DeepSeek Harness ([batch.ts](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/core/tools/src/batch.ts)) batches up to 10 parallel calls, while Codex ([parallel.rs](https://github.com/openai/codex/blob/main/codex-rs/core/src/tools/parallel.rs)) uses a read-write lock and also allows concurrent shell commands.

#### Model Context Protocol (MCP)

[MCP](https://modelcontextprotocol.io/docs/learn/architecture) is a standard interface for discovering (`tools/list`) and invoking (`tools/call`) external tools, which can join the same registry as the local ones. Below, `client` stands for a simplified synchronous client, and only tools on an explicit allowlist are imported.

```python
def import_mcp(registry, client, approved):
    for tool in client.list_tools():
        if tool.name in approved:
            schema = {"name": tool.name, "description": tool.description,
                      "parameters": tool.inputSchema}
            registry.add(remote(client, tool.name), schema)

def remote(client, name):
    return lambda **arguments: client.call_tool(name, arguments)
```


## Context Engineering

The **history** records everything that happened; the **context** is the part, or a compressed version, sent to the next model call. As steps accumulate, tool outputs dominate the window. Two common remedies are truncation and compaction.

#### Truncation and Compaction

**Truncation** shortens a single long output. For a test log, we keep the head and tail, which often contain the command and the failing assertion. The full log stays readable through `read_log`.

```python
class Context:
    def __init__(self, rules, skills, budget=32000, limit=2000):
        self.rules, self.skills = rules, skills
        self.budget, self.limit = budget, limit   # in characters
        self.logs = {}

    def shorten(self, message):
        text = message.get("content", "")
        # Only truncate tool messages if the context is too long
        if message["role"] != "tool" or len(text) <= self.limit:
            return message
        log_id, half = message["tool_call_id"], self.limit // 2
        # Save the full log.
        self.logs[log_id] = text
        note = f"\n... shortened, see read_log({log_id!r}, start) ...\n"
        # Example: 10,000 characters, limit = 2,000
        # Original: [Head 1,000 | Middle 8,000 | Tail 1,000]
        # Context:  [Head 1,000 | read_log hint | Tail 1,000]
        # The full output remains accessible via read_log.
        return {**message, "content": text[:half] + note + text[-half:]}

    def read_log(self, log_id: str, start: int):
        """Read part of a shortened tool output, from a character offset."""
        return self.logs[log_id][start:start + self.limit // 2]
```

**Compaction** replaces older steps with a summary. Ours keeps the first 100 characters of each result, enough for a file revision or an exit code. Real harnesses usually ask an LLM to write the summary, which can also preserve the reasoning behind earlier decisions.

```python
    # class Context (continued)
    def summarize(self, steps):
        lines = ["Earlier steps:"]
        for message, *results in steps:
            for call, result in zip(message["tool_calls"], results):
                name = call["function"]["name"]
                # Record a compact tool execution log.
                lines.append(f"{name}: {result['content'][:100]}") 
        return "\n".join(lines)
```

To build the context, we keep the most recent steps in full, as many as the budget allows, and summarize the rest. The rules, task and loaded skills are always kept.

```python
    # class Context (continued)
    # Context = System Prompt + User Task + Loaded Skills
    #         + Summary of Older Steps + Recent Steps
    def build(self, task, steps):
        # 1. Always keep the rules, task and loaded skills.
        head = [{"role": "system", "content": self.rules + self.skills.index()},
                {"role": "user", "content": task}]
        for text in self.skills.active.values():
            head.append({"role": "user", "content": text})

        # 2. Add steps from the newest backwards until the budget is full.
        # Use character counts instead of token for simplicity, ignoring tool schemas.
        recent, used = [], len(json.dumps(head))
        for step in reversed(steps):
            step = [self.shorten(message) for message in step]
            used += len(json.dumps(step))
            if recent and used > self.budget:
                break
            recent.insert(0, step)

        # 3. Summarize the steps that did not fit.
        older = steps[:len(steps) - len(recent)]
        if older:
            head.append({"role": "user", "content": self.summarize(older)})
        return head + sum(recent, [])
```

DeepSeek separates the compaction trigger from the summarization itself ([compaction](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/compaction/README.md)). In Codex, [history.rs](https://github.com/openai/codex/blob/main/codex-rs/core/src/context_manager/history.rs) holds the history used by the turn loop.

#### Prompt Caching


Providers can reuse [KV cache](https://www.weideng.org/posts/inside_transformers/) across requests with identical prompt prefixes. Stable components (tools, rules, and task) should therefore come first and remain in a fixed order. Appending new steps preserves the cached prefix, while reordering tools, compacting history, or inserting skill instructions can invalidate it. See [Unrolling the Codex Agent Loop](https://openai.com/index/unrolling-the-codex-agent-loop/). for more details.


## Execution Environment

The execution environment sits behind every tool call. A tool says what to do; the environment decides where it runs, whether it may, and which file version the result refers to. Our `Workspace` is this layer, and its methods are the tools.

#### Workspace and Boundaries

Every file operation goes through one gate. `resolve` keeps paths inside the project, and `check_edit` allows writes only to approved files. This is not a sandbox: the tests still run arbitrary code.

```python
import subprocess                # run the tests in a separate process
import sys
from hashlib import sha256       # fingerprint file contents
from pathlib import Path

def digest(text):
    return sha256(text.encode()).hexdigest()[:12]

class Workspace:
    def __init__(self, root, editable):
        self.root = Path(root).resolve()
        self.editable = editable
        self.tested = None   # (snapshot, exit code) of the last test run

    # ★★ The shared gate: every file access passes through here.
    def resolve(self, path):
        target = (self.root / path).resolve()
        if not target.is_relative_to(self.root):
            raise PermissionError(f"Outside the workspace: {path}")
        return target

    def check_edit(self, path):
        self.resolve(path)
        if path not in self.editable:
            raise PermissionError(f"Not approved for editing: {path}")
```

#### Revisions

Each read returns a content hash as the file's revision. An edit must name that revision and match a unique piece of text, so a stale or ambiguous change is rejected.

```python
    # class Workspace (continued)
    def read_file(self, path: str):
        """Read a file. Returns its revision, which edit_file requires."""
        text = self.resolve(path).read_text()
        return {"revision": digest(text), "text": text}

    def edit_file(self, path: str, revision: str, old: str, new: str):
        """Replace a unique piece of text in a file at a known revision."""
        self.check_edit(path)                                   # boundary
        text = self.resolve(path).read_text()
        if digest(text) != revision:                            # revision
            raise ValueError("Stale revision, read the file again")
        if text.count(old) != 1:
            raise ValueError("The old text must match exactly once")
        text = text.replace(old, new)
        self.resolve(path).write_text(text)
        return {"revision": digest(text)}
```

#### Running Code and Verification

A passing test counts only for the version of the files it ran on. The workspace records a snapshot before `run_tests`, and `verify` checks it again at the end, so a later edit invalidates an earlier pass.

```python
    # class Workspace (continued)
    def snapshot(self):
        files = sorted(self.root.rglob("*.py"))
        return {str(f): digest(self.resolve(f).read_text()) for f in files}

    def run_tests(self):
        """Run the unit tests."""
        before = self.snapshot()
        # -B: skip the bytecode cache, so the test runs the current code.
        run = subprocess.run([sys.executable, "-B", "-m", "unittest"],
                             cwd=self.root, capture_output=True, text=True)
        self.tested = before, run.returncode
        return {"exit_code": run.returncode, "output": run.stdout + run.stderr}

    def verify(self):
        if self.tested is None:            # no test was run
            return "untested"
        snapshot, exit_code = self.tested
        if snapshot != self.snapshot():    # files changed after the test
            return "stale"
        return "passed" if exit_code == 0 else "failed"
```

#### Approval and Sandboxing

*Approval* decides whether an action is allowed; *sandboxing* limits what it can reach while running. Both belong to the environment, so every tool follows the same policy. Our `check_edit` is a minimal approval rule; a real harness asks the user before risky actions and enforces the sandbox through the operating system, e.g. Seatbelt on macOS or bubblewrap on Linux.

DeepSeek Harness checks each call in its [tool pipeline](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/core/tools/README.md) (allow, deny or ask) and sandboxes shells in a separate [package](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/sandbox/README.md). Codex's [ToolOrchestrator](https://github.com/openai/codex/blob/main/codex-rs/core/src/tools/orchestrator.rs) handles approval, sandboxing and retries. A sandbox denial should not be reported as a failed test: the test may never have run.


## Agent Skills

A tool schema says how to call a function; a **skill** says how to approach a class of tasks. It consists of instructions plus optional scripts and reference documents.

#### Skills in Codex and DeepSeek

**Codex: review-agent** The [review-agent sample](https://github.com/openai/codex/blob/main/codex-rs/skills/src/assets/samples/review-agent/SKILL.md) defines how to find and report defects. A condensed version (see the original for the full text):

```markdown
---
name: review-agent
description: Review a proposed change for regressions without editing the code.
---

# Review Agent

Review the requested change without modifying files, creating commits, or
delegating the review to another agent.

## Review the change

1. Read the applicable `AGENTS.md` instructions.
2. Inspect the whole diff and enough surrounding code to understand it.
3. Look for regressions in correctness, security, performance or maintainability.
4. Check the tests and call sites to confirm that each finding is real.

Flag an issue only if it was introduced by this change, can be demonstrated
from the code, and the author would probably fix it. Skip speculative concerns,
pre-existing problems and style nits.

## Write the result

List findings first, ordered by severity, one entry per issue:

`[P1] Finding title - path/to/file.py:line`

followed by a short paragraph on the affected scenario and why it is wrong.
Use `P0` for release blockers, `P1` for urgent defects, `P2` for ordinary
defects and `P3` for low-impact issues. If nothing qualifies, say `No findings.`
```

For example, replacing a cache key `(user_id, query)` with `query` passes a single-user test, but may leak one user's result to another. The skill steers the model toward such evidence, while the harness enforces read-only access separately.

**Codex: skill-installer** The [skill-installer sample](https://github.com/openai/codex/blob/main/codex-rs/skills/src/assets/samples/skill-installer/SKILL.md) combines instructions with Python scripts: the LLM decides whether to list or install, and the scripts do the work. The two have different side effects and need separate authorization.

**DeepSeek: office** The [Office package](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/skill/skill-office/README.md) shows progressive disclosure of tools: loading the skill also exposes three document tools at the next model request.

#### Skill Discovery and Progressive Disclosure

Sending every skill in full would waste context, since most are irrelevant to a given task. Instead, the model first sees only a catalog of names and descriptions, taken from the YAML front matter of each `SKILL.md` ([specification](https://agentskills.io/specification)), and loads the full instructions when needed. Once loaded, a skill stays in the context even if the original tool call is compacted away.

```python
import yaml   # parse the header of SKILL.md

class Skills:
    def __init__(self, root):
        self.descriptions, self.texts, self.active = {}, {}, {}
        for path in sorted(Path(root).glob("*/SKILL.md")):
            _, header, text = path.read_text().split("---", 2)
            meta = yaml.safe_load(header)
            self.descriptions[meta["name"]] = meta["description"]
            self.texts[meta["name"]] = text

    def index(self):
        return "\nAvailable skills:\n" + "\n".join(
            f"{name}: {text}" for name, text in self.descriptions.items())

    def load_skill(self, name: str):
        """Load the full instructions of a skill."""
        self.active[name] = self.texts[name]
        return {"loaded": name}
```

The three levels can be seen in the layout of a skill directory:

```text
skills/
└── office/
    ├── SKILL.md          # Level 1: name and description, always in the context
    │                     # Level 2: instructions, loaded by load_skill
    ├── references/       # Level 3: read only when needed
    │   ├── word.md
    │   ├── excel.md
    │   └── powerpoint.md
    └── scripts/          # Level 3: run only when needed
        └── convert.py
```

Our code covers the first two levels. The third works the same way: `SKILL.md` points to a reference or script, and the model reads or runs it only when the task needs it.

DeepSeek's [skill subsystem](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/subsystems/skills.md) separates discovery, the registry and the loading tool. Codex takes a related catalog-based approach ([docs](https://developers.openai.com/codex/skills)).


## Putting the Modules Together

The host supplies the model, workspace and skills, and decides which tools to register. For a read-only review, it simply leaves out `edit_file`.

```python
RULES = "Read a file before editing it. Run the tests after editing."

def solve(task, sample, workspace, skills):
    context = Context(RULES, skills)
    registry = Registry()
    registry.add(workspace.read_file, parallel=True)
    registry.add(workspace.edit_file)
    registry.add(workspace.run_tests)
    registry.add(context.read_log, parallel=True)
    registry.add(skills.load_skill)
    return run_turn(task, sample, registry, context, workspace.verify)
```



### Acknowledgments

I thank GPT/ Claude for helping me organize these notes, refine the examples, and test the code.


<br><br><br>

### Citation

{% raw %}
```bibtex
@misc{deng2026_agent_harness,
  title   ={{Inside the Agent Harness}},
  author  ={Wei Deng},
  journal ={A Sampler's Odyssey},
  year    ={2026},
  howpublished = {\url{https://www.weideng.org/posts/agent-harness/}}
}
```
{% endraw %}
