---
title: 'Inside the Agent Harness'
subtitle: Building a Mini Codex from Scratch.
date: 2026-12-22
permalink: /posts/agent-harness/
categories: [Agent]
---

An LLM only generates text. What turns it into a coding agent is the **harness**: the software that runs its tool calls, manages its context, and feeds the results back. Conceptually,

$$\begin{align}
\mathrm{Agent \approx LLM + Harness + Tools}.\notag
\end{align}$$

After studying [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) and [OpenAI Codex](https://github.com/openai/codex), I gathered the five components that helped me most and rebuilt them as a mini Codex in Python:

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

The LLM decides whether to call a tool, which one, and with what arguments. It relies on the description to know when a tool is useful and on the schema to know what it expects.

| Tool | Typical use |
|---|---|
| `read_file` | Inspect the implementation or a failing test. |
| `edit_file` | Apply a targeted change to a known file revision. |
| `run_tests` | Verify the current implementation. |
| `read_log` | Retrieve details omitted from a long tool output. |
| `load_skill` | Load instructions for a particular task. |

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
            _, fn = self.tools[call["function"]["name"]]
            result = fn(**json.loads(call["function"]["arguments"]))
        except Exception as error:   # let the model see it and retry
            result = {"error": repr(error)}
        return {"role": "tool", "tool_call_id": call["id"],
                "content": json.dumps(result)}
```

#### Parallel Tool Calls

Reads can overlap, but operations with side effects cannot. For `read(A), read(B), edit(A), run_tests()`, the two reads run concurrently, then the edit and the test run one after the other. The results stay in request order.

```python
    # class Registry (continued)
    def batch(self, calls):
        results = []
        can_overlap = lambda call: call["function"]["name"] in self.parallel
        # Split the calls into consecutive runs of parallel and serial tools.
        for overlap, group in groupby(calls, key=can_overlap):
            if overlap:   # read-only: run together
                with ThreadPoolExecutor() as pool:
                    results += pool.map(self.invoke, group)
            else:         # side effects: run one by one
                results += map(self.invoke, group)
        return results
```

In DeepSeek, `defineTool` declares both the interface and whether a tool may run in parallel. Codex splits the work into parsing ([router.rs](https://github.com/openai/codex/blob/main/codex-rs/core/src/tools/router.rs)), scheduling ([parallel.rs](https://github.com/openai/codex/blob/main/codex-rs/core/src/tools/parallel.rs)) and dispatch ([registry.rs](https://github.com/openai/codex/blob/main/codex-rs/core/src/tools/registry.rs)).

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
        if message["role"] != "tool" or len(text) <= self.limit:
            return message
        log_id, half = message["tool_call_id"], self.limit // 2
        self.logs[log_id] = text
        note = f"\n... shortened, see read_log({log_id!r}, start) ...\n"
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
                lines.append(f"{name}: {result['content'][:100]}")
        return "\n".join(lines)
```

To build the context, we keep the most recent steps in full, as many as the budget allows, and summarize the rest. The rules, task and loaded skills are always kept.

For simplicity, the size is measured in characters and ignores the tool schemas. A real budget counts tokens and reserves space for the reply.

```python
    # class Context (continued)
    def build(self, task, steps):
        # 1. Always keep the rules, task and loaded skills.
        head = [{"role": "system", "content": self.rules + self.skills.index()},
                {"role": "user", "content": task}]
        for text in self.skills.active.values():
            head.append({"role": "user", "content": text})

        # 2. Add steps from the newest backwards until the budget is full.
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

Providers can reuse computation for an identical prompt prefix, much like a [KV cache](https://www.weideng.org/posts/inside_transformers/) shared across requests. The stable parts, i.e. tools, rules and task, should therefore come first and in a fixed order: merely reordering the tool schemas breaks the prefix, even if the tools are the same. Appending a step preserves the prefix, while compaction or loading a skill changes it. The Codex team discusses this in [Unrolling the Codex Agent Loop](https://openai.com/index/unrolling-the-codex-agent-loop/).


## Execution Environment

**Approval** decides whether an action is allowed; **sandboxing** limits what it can reach while running. A coding agent must also track which file revision each test result belongs to.

#### File Reading and Editing

Each read returns a content hash that identifies the revision of the file. The path check below is *not* a sandbox: the tests still run arbitrary code, which needs separate isolation of the filesystem, network and credentials.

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

    def read_file(self, path: str):
        """Read a file. Returns its revision, which edit_file requires."""
        target = (self.root / path).resolve()
        if not target.is_relative_to(self.root):
            raise PermissionError(path)
        text = target.read_text()
        return {"revision": digest(text), "text": text}
```

An edit must name the revision it was based on and match a unique piece of text, so a stale patch is rejected. Only approved files can be edited; otherwise the agent could "fix" a failing test by changing the test.

```python
    # class Workspace (continued)
    def edit_file(self, path: str, revision: str, old: str, new: str):
        """Replace a unique piece of text in a file at a known revision."""
        # 1. Is this file approved for editing?
        if path not in self.editable:
            raise PermissionError(path)

        # 2. Has the file changed since the model read it?
        text = (self.root / path).read_text()
        if digest(text) != revision:
            raise ValueError("Stale revision, read the file again")

        # 3. Is the target text unambiguous?
        if text.count(old) != 1:
            raise ValueError("The old text must match exactly once")

        text = text.replace(old, new)
        (self.root / path).write_text(text)
        return {"revision": digest(text)}
```

#### Shell Execution and Verification

A passing test only counts for the revision it ran on. We fingerprint the files before the run and again at termination, so a later edit invalidates an earlier pass.

Our toy repair hides a subtle trap: changing `a-b` to `a+b` keeps the file size, and if the edit lands within the same second, Python may consider the cached bytecode still valid and test the *old* code. The `-B` flag avoids this by not writing the cache.

```python
    # class Workspace (continued)
    def snapshot(self):
        return {path: digest(path.read_text()) for path in self.root.rglob("*.py")}

    def run_tests(self):
        """Run the unit tests."""
        before = self.snapshot()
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

DeepSeek's [Bash tool](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/shell/tool-bash/README.md) starts a fresh shell for each call, so changing the working directory does not persist. Codex's [ToolOrchestrator](https://github.com/openai/codex/blob/main/codex-rs/core/src/tools/orchestrator.rs) coordinates approval, sandbox selection and retries. A failed assertion and a sandbox denial should be told apart: in the latter case, the test may never have run.


## Agent Skills

A tool schema says how to call a function; a **skill** says how to approach a class of tasks. It consists of instructions plus optional scripts and reference documents.

#### Skills in Codex and DeepSeek

**Codex: review-agent** The [review-agent sample](https://github.com/openai/codex/blob/main/codex-rs/skills/src/assets/samples/review-agent/SKILL.md) defines how to identify and report defects. A simplified version (not the original file):

```markdown
---
name: review-agent
description: Review a proposed change for regressions without editing the code.
---

- Read the diff and trace the affected callers.
- Show a concrete input for which the new behavior is wrong.
- Tie each finding to a changed line and explain the impact.
- Put the most severe finding first.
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

Reference documents go one level deeper: the skill mentions them, and the model reads them only when needed. We omit this level here.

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


### Takeaway

The loop itself is short. Most of the engineering goes into what surrounds it: returning errors the model can act on, keeping the context small without breaking call–result pairs, and trusting a test only for the revision it ran on.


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
