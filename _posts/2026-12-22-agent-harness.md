---
title: 'Inside the Agent Harness'
subtitle: Building a mini Codex from scratch.
date: 2026-12-22
permalink: /posts/agent-harness/
categories: [Agent]
---

An LLM only generates text. What turns it into a coding agent is the **harness**: the software that runs its tool calls, manages its context, and feeds the results back. Conceptually,

$$\begin{align}
\mathrm{Agent \approx LLM + Harness + Tools}.\notag
\end{align}$$

After studying [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) {% cite deepseek_harness_github %} and [OpenAI Codex](https://github.com/openai/codex) {% cite openai_codex_github %}, I gathered the components that helped me most and rebuilt them as a mini Codex in Python. The notes fall into four parts: [how an agent runs](#part-i-agent-fundamentals), [how it manages context and state](#part-ii-context-and-state-management), [how it plans and coordinates](#part-iii-planning-and-coordination), and [how we evaluate it](#part-iv-evaluation). The last column of the table lists other popular repositories for each topic.

| Module | DeepSeek Harness | Codex | Others |
|---|---|---|---|
| **Part I. Agent Fundamentals** | | | |
| [Agent Loop](#1-agent-loop) | [agent-loop](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/core/agent-loop/README.md) | [session/turn.rs](https://github.com/openai/codex/blob/main/codex-rs/core/src/session/turn.rs) | [OpenCode](https://github.com/anomalyco/opencode) · [Pi](https://github.com/earendil-works/pi) |
| [Tool Engineering](#2-tool-engineering) | [tools](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/core/tools/README.md) | [tools/router.rs](https://github.com/openai/codex/blob/main/codex-rs/core/src/tools/router.rs) | – |
| [Execution Environment](#3-execution-environment) | [tool-bash](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/shell/tool-bash/README.md) | [tools/orchestrator.rs](https://github.com/openai/codex/blob/main/codex-rs/core/src/tools/orchestrator.rs) | – |
| **Part II. Context and State Management** | | | |
| [Agent Skills](#4-agent-skills) | [skills](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/subsystems/skills.md) | [skill loading](https://developers.openai.com/codex/skills) | [Superpowers](https://github.com/obra/superpowers) · [Anthropic Skills](https://github.com/anthropics/skills) |
| [Context Engineering](#5-context-engineering) | [compaction](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/compaction/README.md) | [context_manager/history.rs](https://github.com/openai/codex/blob/main/codex-rs/core/src/context_manager/history.rs) | [RTK](https://github.com/rtk-ai/rtk) |
| [Session Management](#6-session-management-todo) | [session-persistence](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/session/session-persistence/README.md) | [rollout.rs](https://github.com/openai/codex/blob/main/codex-rs/core/src/rollout.rs) | [Pi](https://github.com/earendil-works/pi) |
| [Memory Management](#7-memory-management-todo) | – | [memories](https://github.com/openai/codex/blob/main/codex-rs/memories/README.md) | [Claude-Mem](https://github.com/thedotmack/claude-mem) · [Hindsight](https://github.com/hindsightai/hindsight) · [Mem0](https://github.com/mem0ai/mem0) · [MemPalace](https://github.com/MemPalace/mempalace) |
| **Part III. Planning and Coordination** | | | |
| [Planning and Task Management](#8-planning-and-task-management-todo) | [tool-todo](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/todo/tool-todo/README.md) | [plan_spec.rs](https://github.com/openai/codex/blob/main/codex-rs/core/src/tools/handlers/plan_spec.rs) | [Superpowers](https://github.com/obra/superpowers) · [Agency Agents](https://github.com/msitarzewski/agency-agents) · [DeerFlow](https://github.com/bytedance/deer-flow) |
| [Multi-Agent Orchestration](#9-multi-agent-orchestration-todo) | [subagent](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/subagent/README.md) | [multi_agents_spec.rs](https://github.com/openai/codex/blob/main/codex-rs/core/src/tools/handlers/multi_agents_spec.rs) | [Superpowers](https://github.com/obra/superpowers) · [MiroFish](https://github.com/666ghj/MiroFish) · [DeerFlow](https://github.com/bytedance/deer-flow) · [Ruflo](https://github.com/ruvnet/ruflo) · [MetaGPT](https://github.com/FoundationAgents/MetaGPT) · [CrewAI](https://github.com/crewAIInc/crewAI) · [AutoGen](https://github.com/microsoft/autogen) |
| **Part IV. Evaluation** | | | |
| [Evaluation and Observability](#10-evaluation-and-observability-todo) | [session-telemetry](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/session/session-telemetry/README.md) | [rollout-trace](https://github.com/openai/codex/blob/main/codex-rs/rollout-trace/README.md) | – |

The Python code is written for learning. It keeps the ideas and leaves out what a production harness needs around them, such as async I/O, timeouts and retries. It needs Python 3.12+ and PyYAML; the blocks build on each other in order.


## Part I. Agent Fundamentals


### 1. Agent Loop

A user turn usually takes several model calls. We use one toy repair throughout: `calc.py` defines `add(a, b)` but returns `a-b`, so its test fails.

```python
# step 0: run_tests()                                  → exit_code 1
# step 1: read_file(calc.py), read_file(test_calc.py)  → contents + revisions
# step 2: edit_file(a-b → a+b), run_tests()            → exit_code 0
# step 3: no tool call                                 → stop, verdict: passed
```

After each step, the harness appends the tool results to the conversation and calls the model again.

#### 1.1 Message Protocol and Streaming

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

#### 1.2 Loop and Termination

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


### 2. Tool Engineering

A tool is a **schema**, which tells the LLM how to call it, plus a **handler**, which does the work. Keeping them separate lets us add tools without touching the agent loop.

#### 2.1 Tool Selection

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

#### 2.2 Function Calling: Schema and Registry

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

#### 2.3 Parallel Tool Calls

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

#### 2.4 Model Context Protocol (MCP)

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


### 3. Execution Environment

The execution environment sits behind every tool call. A tool says what to do; the environment decides where it runs, whether it may, and which file version the result refers to. Our `Workspace` is this layer, and its methods are the tools.

#### 3.1 Workspace and Boundaries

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

#### 3.2 Revisions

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

#### 3.3 Running Code and Verification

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

#### 3.4 Approval and Sandboxing

*Approval* decides whether an action is allowed; *sandboxing* limits what it can reach while running. Both belong to the environment, so every tool follows the same policy. Our `check_edit` is a minimal approval rule; a real harness asks the user before risky actions and enforces the sandbox through the operating system, e.g. Seatbelt on macOS or bubblewrap on Linux.

DeepSeek Harness checks each call in its [tool pipeline](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/core/tools/README.md) (allow, deny or ask) and sandboxes shells in a separate [package](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/sandbox/README.md). Codex's [ToolOrchestrator](https://github.com/openai/codex/blob/main/codex-rs/core/src/tools/orchestrator.rs) handles approval, sandboxing and retries. A sandbox denial should not be reported as a failed test: the test may never have run.


## Part II. Context and State Management


### 4. Agent Skills

Suppose we ask our mini Codex to review a change to `test_calc.py`. The new test passes. Would you approve the change?

```diff
- self.assertEqual(add(2, 3), 5)
+ self.assertEqual(add(2, 0), 2)
```

Recall that our original implementation of `add` returned `a - b`. The old test caught the bug. The new one passes either way since `2 + 0 = 2 - 0`.

A tool schema tells the model how to call `read_file` or `run_tests`. How do we teach it to look for a regression like this whenever we ask for a code review?

#### 4.1 Anatomy of a Skill

A **skill** is a set of instructions for a class of tasks. Following the [Agent Skills specification](https://agentskills.io/specification), we put each skill in its own directory. The only required file is `SKILL.md`.

Here is a simplified version of Codex's [review-agent](https://github.com/openai/codex/blob/main/codex-rs/skills/src/assets/samples/review-agent/SKILL.md), adapted to our example.

```markdown
---
name: review-agent
description: Review a proposed code or test change for regressions without editing files.
---

# Review a change

1. Read the diff and inspect the affected code and tests.
2. For each suspected regression, find a concrete input that demonstrates it.
3. Report only issues introduced by the change, most severe first.
   Cite the changed line and explain the impact.

If nothing qualifies, say "No findings."
```

For the change above, the reviewer might write, “The new test passes even if we restore the subtraction bug. Keep a case with a nonzero second argument.”

The skill asks for a read-only review. The harness enforces that restriction separately. If we supply the diff in the prompt, the reviewer only needs `read_file`.

Skills can also include **scripts**, **references** and **assets**. For example, a skill for writing reports might contain the following files.

| File | Purpose |
|---|---|
| `report/SKILL.md` | Describe when to use the skill and how to write the report. |
| `report/references/style.md` | Explain the house style with examples. |
| `report/scripts/validate.py` | Check the generated document. |
| `report/assets/template.docx` | Provide a starting document. |

Codex's [skill-installer](https://github.com/openai/codex/blob/main/codex-rs/skills/src/assets/samples/skill-installer/SKILL.md) illustrates the division of work. The model decides whether the user wants to list or install skills. Separate Python scripts carry out the two operations.

#### 4.2 Skill Discovery and Progressive Disclosure

How much of a reporting skill should we send to the model when the user asks us to review `test_calc.py`? A name and a one-line description should suffice.

**Progressive disclosure** gives the model more detail as the task unfolds.

| Level | What the model sees | When |
|---|---|---|
| 1. Catalog | Names and descriptions of all skills | At the start of each request |
| 2. Instructions | The full `SKILL.md` of the selected skill | After `load_skill` |
| 3. Resources | A reference, template or script output | When a step needs it |

For example, Anthropic's [PDF skill](https://github.com/anthropics/skills/blob/main/skills/pdf/SKILL.md) covers text extraction directly in `SKILL.md`. For a request to fill out a form, it points the model to `FORMS.md`.

Our mini Codex implements the first two levels. We assume the skill files are trusted and well formed. For simplicity, we read every `SKILL.md` into memory at startup and send only the catalog to the model initially.

```python
from pathlib import Path
import yaml   # parse the header of SKILL.md

class Skills:
    def __init__(self, root):
        self.descriptions, self.texts, self.active = {}, {}, {}
        for path in sorted(Path(root).glob("*/SKILL.md")):
            # Split the YAML header from the Markdown instructions.
            lines = path.read_text(encoding="utf-8").splitlines()
            end = lines.index("---", 1)
            meta = yaml.safe_load("\n".join(lines[1:end]))
            name = meta["name"]
            self.descriptions[name] = meta["description"]
            self.texts[name] = "\n".join(lines[end + 1:]).strip()

    def index(self):
        # Level 1. Include the catalog in the system prompt.
        entries = [f"{name}: {desc}" for name, desc in self.descriptions.items()]
        return "\nAvailable skills:\n" + "\n".join(entries)

    def load_skill(self, name: str):
        """Load a skill from the catalog for the next model call."""
        # Level 2. Keep the instructions active across steps.
        self.active[name] = self.texts[name]
        return {"loaded": name}
```

**Skill triggering.** We expose the loader with `registry.add(skills.load_skill)`. Given the request *Review this change to the tests*, how does the model know which skill to load? It can see only the catalog. This is why we mention test changes in the description, even though the instructions already cover them.

```python
# Assume the example above is saved as skills/review-agent/SKILL.md.
# skills = Skills("skills")
# print(skills.index())              # The model sees the catalog.
# skills.load_skill("review-agent")  # Simulate the model's tool call.
# print(list(skills.active))         # ['review-agent']
```

Why does `load_skill` return only a confirmation? In Section 5, `Context.build` includes the contents of `skills.active` in each request. Even if we later summarize the step that loaded the skill, its instructions remain available.

DeepSeek's [skill registry](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/subsystems/skills.md) combines local and packaged skills into one catalog. Loading its [office skill](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/skill/skill-office/README.md) makes three document tools available on the next step. Our loader leaves the tool list unchanged.

#### 4.3 Skill Composition

Now suppose we ask the agent to *fix* the original bug in `calc.py`. How does it go from a failing assertion to a verified fix?

In [Superpowers](https://github.com/obra/superpowers), one skill can refer to another. Its debugging skill directs the agent to two other skills, one for reproducing the bug and one for verifying the fix. With the original test in place, a run might look like this.

| Skill | What the agent does | What it learns |
|---|---|---|
| [`systematic-debugging`](https://github.com/obra/superpowers/blob/main/skills/systematic-debugging/SKILL.md) | Trace the failure in `test_add` to `calc.py`. | `add(2, 3)` returns `-1` because the code subtracts. |
| [`test-driven-development`](https://github.com/obra/superpowers/blob/main/skills/test-driven-development/SKILL.md) | Confirm the existing test fails, then replace `a - b` with `a + b`. | The existing test already reproduces the bug. |
| [`verification-before-completion`](https://github.com/obra/superpowers/blob/main/skills/verification-before-completion/SKILL.md) | Run the tests again and inspect the result. | The test passes on the edited file. |

Do we need three agents? One agent loop suffices. In our implementation, mentioning a skill by name does not load it automatically. The model still needs to call `load_skill` for each one. Each call adds instructions to `self.active` while the agent keeps the same history.

#### 4.4 Skill Evaluation

Did `review-agent` help us catch the weaker test? We can split the question in two.

**Did the model load the right skill?** Start each request with a fresh `Skills` instance and inspect the tool calls. These two prompts mention the same file but ask for different things.

| User request | Expect `load_skill("review-agent")`? |
|---|---|
| Review the change to `test_calc.py` for regressions. | Yes |
| Explain how to run `test_calc.py` from the command line. | No |

**Did the review improve?** Run the same review in two fresh sessions. Call `skills.load_skill("review-agent")` in one before the first model call. In both sessions, give the model the same diff and only the `read_file` tool. This way, we control which session gets the instructions. Does the reviewer explain why the new test misses the subtraction bug?

Now reverse the diff. Changing `add(2, 0)` back to `add(2, 3)` restores coverage of this bug. A reviewer that flags both changes would catch the regression but also raise a false alarm. Over repeated runs, we can count both correct findings and false alarms.

Anthropic's [skill-creator](https://github.com/anthropics/skills/blob/main/skills/skill-creator/SKILL.md) tests triggering and compares runs with and without a skill. Superpowers' [writing-skills](https://github.com/obra/superpowers/blob/main/skills/writing-skills/SKILL.md) applies the same idea to writing instructions. First observe where the agent fails, then write the skill and rerun the case.


### 5. Context Engineering

Suppose we run 1,000 tests and only `test_add` fails. If the traceback appears halfway through the log, keeping the first and last 1,000 characters may hide the very line we need to fix `calc.py`.

The **history** records what happened. The **context** is what the model sees on its next call. How much of the log should we send? And after we fix the bug and rerun the tests, how much of the *previous* run do we still need?

#### 5.1 Tool Output Compression

**Filtering.** [RTK](https://github.com/rtk-ai/rtk) uses a [different filter for each command](https://www.rtk-ai.app/docs/resources/what-rtk-covers/). It keeps failures from `pytest`, groups `grep` matches by file, and removes duplicate lines from `docker logs`. We can do something similar for `run_tests` by looking for failed tests and assertions in the `unittest` output.

```python
class Context:
    def __init__(self, rules, skills, budget=32000, limit=2000):
        if limit < 2:
            raise ValueError("A log page must hold at least one character")
        self.rules, self.skills = rules, skills
        self.budget, self.limit = budget, limit  # in characters
        self.logs = {}

    def filter_tests(self, text):
        # 1. Parse the serialized tool result.
        result = json.loads(text)
        if "output" not in result or "exit_code" not in result:
            return text

        # 2. Extract failed tests and assertion errors.
        lines = result["output"].splitlines()
        errors = [line for line in lines
                  if line.startswith(("FAIL: ", "ERROR: ", "AssertionError:"))]
        
        # 3. Keep the original output if no errors are found.
        if not errors:
            return text
        
        # 4. Return the exit code and selected error messages.
        return "\n".join([f"exit_code={result['exit_code']}", *errors])
```

For the original bug, three lines tell us which test failed and what it observed.

```text
exit_code=1
FAIL: test_add (test_calc.TestCalc.test_add)
AssertionError: -1 != 5
```

**Truncation and retrieval.** We filter long test logs first. For other tools, or if the filtered log is still too long, we keep the head and tail. In either case, `read_log` lets us recover the original output one page at a time.

```python
    # class Context (continued)
    def shorten(self, message, name=None):
        text = message.get("content", "")
        if message["role"] != "tool" or name == "read_log" or len(text) <= self.limit:
            return message

        log_id = message["tool_call_id"]
        self.logs[log_id] = text  # save before filtering
        if name == "run_tests":
            text = self.filter_tests(text)

        hint = f"Full output: read_log({log_id!r}, start=0)"
        if len(text) > self.limit:
            # 10,000 chars → first 1,000 + hint + last 1,000
            half = self.limit // 2
            text = text[:half] + f"\n... {hint} ...\n" + text[-half:]
        else:
            text += "\n" + hint
        return {**message, "content": text}

    def read_log(self, log_id: str, start: int):
        """Retrieve part of the original tool output."""
        # For a 10,000-character log with limit=2,000,
        # read_log('abc', 1000) returns the original characters [1000:2000].
        return self.logs[log_id][start:start + self.limit // 2]
```

The offset refers to the original serialized result. Our log lives in memory for the lifetime of this `Context`. RTK's optional [proxy compression](https://www.rtk-ai.app/docs/proxy/compression/) uses a similar preview and retrieval mechanism.

#### 5.2 History Compaction and Context Construction

**Compaction.** Even short tool results accumulate over a long turn. Suppose we have six steps but only enough room for the three most recent ones. We summarize the first three and keep the remaining three. For simplicity, the summary retains the first 100 characters of each of the last eight tool results from the older steps.

```python
    # class Context (continued)
    # Context Construction (6 steps, cut=3)
    #
    # System Prompt       → Keep
    # User Task           → Keep
    # Loaded Skills       → Keep
    # S1, S2, S3          → Summarize
    # S4, S5, S6          → Keep
    def tool_names(self, message):
        return {call["id"]: call["function"]["name"]
                for call in message.get("tool_calls") or []}

    def summarize(self, steps):
        lines = []
        for message, *results in steps:
            names = self.tool_names(message)
            for result in results:
                name = names[result["tool_call_id"]]
                lines.append(f"{name}: {result['content'][:100]}")
        return "Earlier tool results (last 8):\n" + "\n".join(lines[-8:])
```

This summary is a short execution log. We could also ask an LLM to summarize why we tried a patch and what remains unresolved.

**Context construction.** We first try to fit all steps after shortening their tool outputs. If the request is too large, we move the oldest step into the summary and try again. Each model reply stays with all its tool results.

```python
    # class Context (continued)
    def build(self, task, steps):
        # Context = rules + skill catalog + task + active skills
        #         + summary of older steps + recent steps

        # 1. Build the fixed part of the request.
        head = [{"role": "system", "content": self.rules + self.skills.index()},
                {"role": "user", "content": task}]
        for text in self.skills.active.values():
            head.append({"role": "user", "content": text})

        # 2. Match each result to its tool by call ID.
        blocks = []
        for message, *results in steps:
            names = self.tool_names(message)
            # Shorten each tool result using its tool-specific filter.
            outputs = [self.shorten(r, names[r["tool_call_id"]]) for r in results]
            blocks.append([message, *outputs])

        # 3. Gradually compact older steps until the context fits.
        for cut in range(max(1, len(blocks))):
            messages = head.copy()
            # Summarize older steps.
            if cut:
                summary = self.summarize(blocks[:cut])
                messages.append({"role": "user", "content": summary})

            # Keep recent steps together with their tool results.
            for block in blocks[cut:]:
                messages.extend(block)

            # Stop once the context fits the budget.
            if len(json.dumps(messages)) <= self.budget:
                return messages
        raise ValueError("Context budget too small for the required messages")
```

For simplicity, we count characters in the serialized messages. A token budget also needs to account for tool schemas, message framing and space for the reply. We try each cut in turn since our example has only a few steps. If even the required messages exceed the budget, we raise an error.

DeepSeek Harness separates [when to compact from how to summarize](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/compaction/README.md). In Codex, [history.rs](https://github.com/openai/codex/blob/main/codex-rs/core/src/context_manager/history.rs) manages the conversation history used by the turn loop.

#### 5.3 Prompt Caching

Providers can reuse the [KV cache](https://www.weideng.org/posts/inside_transformers/) across requests that share an identical prompt prefix. How much of this prefix survives compaction? Let S1, S2, etc. denote steps and assume the tools and skills remain unchanged.

| Call | Shared prefix with the previous call | New suffix |
|---|---|---|
| 1 | – | Rules, Task, S1, S2 |
| 2 | Rules, Task, S1, S2 | S3 |
| 3 | Rules, Task | Summary(S1, S2), S3, S4 |

Call 2 simply appends S3 to the previous prompt. After compaction, Call 3 shares only the rules and task with Call 2. Although S3 remains unchanged, its preceding tokens have changed, so its KV states must be recomputed.

Cache-Stable Compression. Shortening the same tool output differently across model calls can invalidate the cached prefix. We therefore use a fixed truncation limit and preserve the original call ID in read_log. RTK follows a similar principle by requiring its proxy rules to be cache-stable.

Tool order matters too. In [Unrolling the Codex Agent Loop](https://openai.com/index/unrolling-the-codex-agent-loop/), the Codex team describes how listing the same MCP tools in different orders caused cache misses. 


### 6. Session Management

A **session** corresponds roughly to a chat in ChatGPT. *Session management* keeps track of the conversation, tool calls, and agent state across multiple user turns. 

Suppose our mini Codex has fixed `add` in `calc.py`. We then ask a follow-up question: *would the old implementation have passed the test if the second argument were zero?* We know what "the old implementation" refers to, but the agent may not. Each call to `run_turn` starts with an empty list of steps, and reading `calc.py` again shows only the new code.

#### 6.1 Turns and Sessions

We distinguish four terms:

| Term | Meaning |
|---|---|
| Model call | One call to the LLM. |
| Step | One model reply together with its tool results. |
| Turn | Everything from a user request to the agent's final answer. |
| Session | A sequence of related turns. |

A turn usually takes several steps, as in our running example:

```text
Session
└── Turn 1: Fix add in calc.py
    ├── Step 1: LLM → read_file  → file contents
    ├── Step 2: LLM → edit_file  → file updated
    ├── Step 3: LLM → run_tests  → passed
    └── Step 4: LLM → "Fixed."
└── Turn 2: Would the old code pass if b = 0?
    ├── Step 1: LLM → analyze the previous code
    └── Step 2: LLM → "Yes."
```

A session stores its turns in order, and each completed turn can be saved as one line of JSON.

```python
class Session:
    def __init__(self, path):
        self.path = Path(path)
        self.turns = []
        if self.path.exists():   # resume: reload the saved turns
            lines = self.path.read_text().splitlines()
            self.turns = [json.loads(line) for line in lines]

    def save(self, task, steps, verdict):
        turn = {"task": task, "steps": steps, "verdict": verdict}
        with self.path.open("a") as f:
            f.write(json.dumps(turn) + "\n")
        self.turns.append(turn)
```

#### 6.2 Resuming a Conversation

For the follow-up question, the most useful evidence is the earlier `read_file` result, since the final reply may simply say "Fixed." We therefore replay the previous turn, including its tool results, ahead of the new request.

```python
    # class Session (continued)
    def previous(self):
        if not self.turns:
            return []
        turn = self.turns[-1]
        messages = [{"role": "user", "content": turn["task"]}]
        for step in turn["steps"]:
            messages.extend(step)
        return messages
```

The file stores every turn. For simplicity, we replay only the last one and assume it fits in the context window. We also save only at turn boundaries, so a crash in the middle of a turn loses its unfinished steps. [LangGraph](https://langchain-ai.github.io/langgraph/) is a useful reference for checkpointing within a workflow.

One subtlety: resuming a conversation leaves the workspace untouched. Forking a session to try two different patches would also require two copies of the files.

Codex records each session as a [rollout](https://github.com/openai/codex/blob/main/codex-rs/core/src/rollout.rs), and DeepSeek Harness keeps sessions durable through [session persistence](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/session/session-persistence/README.md).

#### 6.3 Session Trees and Branching

So far, our session is a linear sequence of turns. Suppose we want to try two different fixes for the same bug. [Pi](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/session-format.md) organizes session entries as a tree, allowing multiple branches to coexist in a single JSONL file. Each entry stores its own ID and its parent's ID.

```python
class SessionTree:
    def __init__(self):
        self.entries = {}    # id -> (parent id, message)
        self.leaf = None     # the latest entry of the active branch

    def append(self, message):
        i = len(self.entries)
        self.entries[i] = (self.leaf, message)
        self.leaf = i
        return i

    def branch(self, entry_id):
        self.leaf = entry_id   # continue from an earlier entry

    def history(self):
        # Follow parent IDs from the current leaf back to the root.
        messages, i = [], self.leaf
        while i is not None:
            parent, message = self.entries[i]
            messages.append(message)
            i = parent
        return messages[::-1]
```

```python
# Session Tree
#
# [0] Inspect calc.py
#   └── [1] Identify the bug
#         ├── [2] Try patch A
#         └── [3] Try patch B (active)

session = SessionTree()
session.append("Inspect calc.py")
branch_point = session.append("Identify the bug")
session.append("Try patch A")
session.branch(branch_point)
session.append("Try patch B")

session.history() # Active path: 0 → 1 → 3
```

Branching changes the conversation history available to the model, while the underlying workspace remains unchanged.


### 7. Memory Management (TODO)

A week later, we start a new session in the same project. Should we replay the whole repair just to remember a useful test case? The two implementations agree whenever

$$\begin{align}
\mathrm{a + b = a - b \quad\Longleftrightarrow\quad b = 0}.\notag
\end{align}$$

The original traceback is of little use in a new session, but the observation that a test with $$\mathrm{b = 0}$$ misses this bug is worth keeping. This is the difference between a session and a memory: a session stores what happened, while a memory keeps what is worth carrying over.

#### 7.1 Writing and Retrieving Memories

We keep memories in a small project-local file, indexed by function name. The host supplies the key, e.g. `calc.add`, which makes it easy to see exactly what gets retrieved.

```python
class Memory:
    def __init__(self, path):
        self.path = Path(path)
        self.notes = json.loads(self.path.read_text()) if self.path.exists() else {}

    def remember(self, key, note):
        self.notes[key] = note   # replace the previous note for this key
        self.path.write_text(json.dumps(self.notes, indent=2))

    def recall(self, key):
        return self.notes.get(key, "")

# memory = Memory("project_memory.json")
# memory.remember("calc.add", "Both a+b and a-b give a when b=0. Try add(2, 3).")
```

#### 7.2 Memory Injection

The note enters the loop through the context. `Context.build` from Context Engineering prepares the system prompt, the current task and the recent steps, so we extend it to replay the previous turn and attach the retrieved note to the current task.

```python
class SessionContext(Context):
    def __init__(self, rules, skills, session, note):
        super().__init__(rules, skills)
        self.session, self.note = session, note
        self.steps = []

    def build(self, task, steps):
        self.steps = steps   # run_turn appends to this same list
        if self.note:
            task += "\n\nProject note (check against the current code): " + self.note
        messages = super().build(task, steps)
        messages[1:1] = self.session.previous()   # right after the system prompt
        return messages
```

A new session starts without conversation history, yet it can still retrieve the same project note. Here we choose what to remember by hand. Codex automates this with a [memory pipeline](https://github.com/openai/codex/blob/main/codex-rs/memories/README.md): when a session starts, it extracts memories from recent sessions in the background and consolidates them, and the model can later search and read them. [Mem0](https://github.com/mem0ai/mem0) is another reference for automatic extraction and retrieval.


## Part III. Planning and Coordination


### 8. Planning and Task Management (TODO)

Our original test checks `add(2, 3)`. Suppose we now want both a fix and a regression test. If we fix the code first and the new test passes, how do we know that the test would have caught the bug?

#### 8.1 Task Dependencies

We can run the new test against the old code first. The failure should come from the expected assertion, since a syntax error in the test would also give a nonzero exit code. Such ordering constraints form a plan.

```python
# Each task lists its prerequisites.
dependencies = {
    "inspect": set(),
    "write_test": {"inspect"},
    "reproduce": {"write_test"},
    "patch": {"reproduce"},
    "verify": {"patch"},
    "review": {"patch"},
}

class Plan:
    def __init__(self, dependencies):
        self.dependencies = dependencies
        self.done = set()

    def ready(self):
        return [task for task, deps in self.dependencies.items()
                if task not in self.done and deps <= self.done]

    def complete(self, task):
        if task not in self.ready():
            raise ValueError(f"Task is not ready: {task}")
        self.done.add(task)
```

A plan is most useful when the order is only partly specified. Once the patch is done, the review can inspect the diff while the tests run.

```python
# plan = Plan(dependencies)
# for task in ["inspect", "write_test", "reproduce", "patch"]:
#     plan.complete(task)      # the host has checked the evidence for each
# plan.ready()                 # ['verify', 'review']
```

#### 8.2 Replanning

Suppose the reviewer finds a second bug. A new patch invalidates both the test result and the review of the previous patch, so we reopen the affected tasks by following their dependencies.

```python
def reopen(plan, task):
    plan.done.discard(task)
    for child, deps in plan.dependencies.items():
        if task in deps and child in plan.done:
            reopen(plan, child)

# reopen(plan, "patch")
# plan.ready()                 # ['patch']
```

This example assumes that the dependencies form no cycle. The model can propose the tasks, and the harness computes which ones are ready. Codex lets the model maintain a plan with `update_plan`, and DeepSeek Harness provides a [todo list](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/todo/tool-todo/README.md) that survives across turns. [Beads](https://github.com/gastownhall/beads) takes the idea further with persistent issues and dependencies.


### 9. Multi-Agent Orchestration (TODO)

In Tool Engineering, we ran two `read_file` calls in parallel. What if we want two independent reviews of the same patch, one checking the arithmetic and the other looking for a missing test case? Each review may take several model calls.

#### 9.1 Subagents and Context Isolation

We already have most of the code. Each reviewer gets a fresh context, its own registry and a small step budget. It receives the patch and may read the surrounding code, but it has no editing tool.

```python
def review(focus, diff, sample, workspace, skill_root):
    tools = Registry()
    tools.add(workspace.read_file, parallel=True)
    context = Context("Review only. Support each finding with an example.",
                      Skills(skill_root))
    task = f"Check {focus}. Report any defect or say 'No findings.'\n{diff}"
    answer, _ = run_turn(task, sample, tools, context, lambda: None, max_steps=4)
    return answer or "Review incomplete."
```

Both reviewers can read the same workspace, as long as it stays unchanged during the review. For concurrent edits, each worker would need its own checkout.

#### 9.2 Parallel Execution and Result Aggregation

Each reviewer runs on its own thread. The pool waits for both to finish and returns their reports, matched to the checks by position.

```python
def review_patch(diff, make_sample, workspace, skill_root):
    checks = ["arithmetic correctness", "test coverage"]

    def worker(focus):
        return review(focus, diff, make_sample(), workspace, skill_root)

    with ThreadPoolExecutor(max_workers=2) as pool:
        return dict(zip(checks, pool.map(worker, checks)))
```

For the same patch, the first reviewer may confirm that `add(2, 3)` now returns 5, while the second points out that a test using only `add(2, 0)` would pass either way. Both observations are useful, so a majority vote would make little sense here.

The two reports go back to the caller, who keeps control of the task.

#### 9.3 Communication and Agent Swarms

Our two reviewers work independently and return their findings to the caller. For more complex tasks, agents may benefit from sharing intermediate results. A simple message board lets each agent publish findings and read messages from its peers.

```python
from threading import Lock

class MessageBoard:
    def __init__(self):
        self.messages = []
        self.lock = Lock()   # agents post from different threads

    def post(self, sender: str, text: str):
        """Publish a message to the shared board."""
        with self.lock:
            self.messages.append((sender, text))

    def read(self, start: int = 0):
        """Read the messages on the board, starting from an index."""
        with self.lock:
            return self.messages[start:]
```

Each agent reaches the same board through the `post` and `read` tools, while keeping its own context. The lock matters because the agents run in parallel, as in 9.2.

As the number of agents grows, broadcasting every message to every agent becomes expensive. Hugging Face's [Scaling Swarms to Thousands of Agents](https://huggingface.co/spaces/HuggingFaceSwarms/scaling-swarms) describes how 1,000 agents collaborated on a shared codebase through task-specific groups, separate channels and notifications.

Codex exposes subagents through tools such as `spawn_agent` and `wait_agent`, and DeepSeek Harness can start a [subagent](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/subagent/README.md) with a fresh context or with the prior conversation. The [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/handoffs/) also supports handoffs, where another agent takes over the conversation.


## Part IV. Evaluation


### 10. Evaluation and Observability (TODO)

Suppose two agents both fix `calc.py`. One reads the implementation and the test in the same step, while the other reads them in two consecutive steps. Both make two file reads, but the second needs one more model call. The final verdict alone does not show this difference.

#### 10.1 Tracing a Turn

By wrapping `sample`, we can record what the model requested at each step. The corresponding tool results can be recovered from the session through the call IDs.

```python
from time import perf_counter

class Trace:
    def __init__(self):
        self.events = []

    def wrap(self, sample):
        def traced(messages, tools):
            start = perf_counter()
            reply = sample(messages, tools)
            calls = reply.get("tool_calls", [])
            self.events.append({
                "seconds": perf_counter() - start,
                "calls": [(c["id"], c["function"]["name"]) for c in calls],
            })
            return reply
        return traced
```

Here `seconds` measures the model request, including streaming, so we time the whole turn separately to include tool execution. With parallel workers, adding up their individual running times can overestimate the wall-clock time.

#### 10.2 Evaluating a Harness

A simple experiment is to keep the model and the test suite fixed and vary the context budget. Does a shorter context save time, or does the model spend extra calls retrieving information that was just discarded?

```python
from statistics import mean

def evaluate(rows):
    return {
        "success_rate": mean(r["verdict"] == "passed" for r in rows),
        "model_calls": mean(len(r["events"]) for r in rows),
        "tool_calls": mean(sum(len(e["calls"]) for e in r["events"]) for r in rows),
        "seconds": mean(r["seconds"] for r in rows),
    }
```

For each budget, we start from the same broken checkout, reset the session and freeze the initial memories, and we count failed attempts as well. The metrics above cover the main agent. If we delegate reviews, the workers' calls and costs should be recorded separately.

Codex records traces through [OpenTelemetry](https://github.com/openai/codex/blob/main/codex-rs/otel/README.md), and DeepSeek Harness reports session activity through [telemetry](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/session/session-telemetry/README.md). [Langfuse](https://langfuse.com) is a useful reference for tracing, and [Harbor](https://github.com/harbor-framework/harbor) provides environments for evaluating agents and collecting rollouts for reinforcement learning.


## Putting the Modules Together

The original repair already comes with a failing test. We keep the test file read-only and use a shorter plan. The host checks the patch and runs the two reviews on the same revision. The reviews are advisory, so we report them separately from the test verdict.

```python
from difflib import unified_diff

RULES = "Read a file before editing it. Run the tests after editing."

def solve(task, sample, workspace, skills, session, memory, key, budget=32000):
    context = SessionContext(RULES, skills, session, memory.recall(key))
    context.budget = budget
    registry = Registry()
    registry.add(workspace.read_file, parallel=True)
    registry.add(workspace.edit_file)
    registry.add(workspace.run_tests)
    registry.add(context.read_log, parallel=True)
    registry.add(skills.load_skill)

    trace = Trace()
    start = perf_counter()
    answer, verdict = run_turn(task, trace.wrap(sample), registry,
                               context, workspace.verify)
    session.save(task, context.steps, verdict)
    return {"answer": answer, "verdict": verdict, "events": trace.events,
            "seconds": perf_counter() - start}

def repair(make_sample, workspace, skill_root, session, memory):
    plan = Plan({"patch": set(), "verify": {"patch"}, "review": {"patch"}})
    before = workspace.read_file("calc.py")["text"]
    row = solve("Fix add in calc.py and run the tests.", make_sample(),
                workspace, Skills(skill_root), session, memory, "calc.add")
    after = workspace.read_file("calc.py")["text"]
    if before != after:
        plan.complete("patch")
        if row["verdict"] == "passed":
            plan.complete("verify")
        diff = "".join(unified_diff(before.splitlines(True), after.splitlines(True),
                                    "old/calc.py", "new/calc.py"))
        row["reviews"] = review_patch(diff, make_sample, workspace, skill_root)
        if all(r != "Review incomplete." for r in row["reviews"].values()):
            plan.complete("review")
    row["pending"] = sorted(set(plan.dependencies) - plan.done)
    return row
```

For a clean run, `make_sample()` returns a fresh model interface for each agent. We keep the session and memory files outside the checkout, and only `calc.py` is editable through the registry.

```python
# Given a configured make_sample and a trusted checkout with a failing test.
# workspace = Workspace("project", editable={"calc.py"})
# row = repair(make_sample, workspace, "skills", Session("session.jsonl"), memory)
# print(row["verdict"], row["pending"])    # passed []
```

The next question is how much the harness contributes when the model is held fixed. With a fixed inference budget, should the next model call go to a longer trajectory, a second attempt, or an independent review?


### Acknowledgments

I thank GPT/ Claude/ Grok for helping me organize these notes, refine the examples/ the code.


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
