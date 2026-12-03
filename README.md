# AgentEOS-Bench

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue) [![License: BSD-2-Clause](https://img.shields.io/badge/license-BSD--2--Clause-green)](LICENSE)

Code and development instances for *AgentEOS-Bench: Benchmarking LLM Agents for Multi-Satellite Earth Observation Scheduling*.

AgentEOS-Bench measures how well LLM agents develop reusable schedulers for Earth observation satellites. A solver selects observations and assigns continuous start times. The evaluator independently checks visibility windows, visit limits, satellite transitions, and onboard energy and storage constraints, then scores the schedule.

![AgentEOS-Bench Platform](assets/agenteos-platform.png)

## What the benchmark measures

- Choose a built-in scenario or define your own, then set the task and satellite counts. The repository includes 30 development instances across six reference scales.
- The paper compares two search settings: function-level search changes a scoring rule inside a fixed scheduler, while solver-level development writes the entire `solve` program. The repository provides the full-solver evaluator, OR and PPO baselines, evolutionary and multi-agent LLM workflows (FunSearch, EoH, ReEvo, AgentAD), and the optional DSH workspace integration.
- The evaluator reports reward, feasibility, validation errors, and runtime. The dashboard can display schedules alongside candidate windows and orbital geometry.

## Installation

Use Python 3.11 or later. Run these commands from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

In PowerShell, use `py -3.11 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` instead of the first two commands. The requirements file installs the package in editable mode with the `solvers` and `official` extras. Install `python -m pip install -e ".[ppo]"` for PPO, `python -m pip install -e ".[dashboard]"` for the dashboard, or `python -m pip install -e ".[tracking]"` for optional experiment tracking.

## Quick start

Run the Greedy baseline without a model server or API key:

```bash
python -m eos evaluate --instance benchmark/instances/200-3/taskset_200-3_200_3_seed91000 --methods greedy --seed 0 --time-limit 60 --output-root results/greedy
python -m eos benchmark --config eos/experiments/configs/compare_baselines.yaml
```

The first command runs one case and writes its metrics and schedule under `results/greedy`. The second compares multiple planners on a bundled case. Use `python -m eos algorithms --all` to see the available methods.

### Evaluate your own solver

Save this interface example as `solution.py`. It schedules at most one observation and is not intended as a competitive baseline.

```python
def solve(problem, seed=0):
    state = problem.initial_state()
    candidates = problem.candidates()
    if candidates:
        placement = problem.place(state, candidates[0].candidate_id)
        if placement.accepted:
            state = placement.state
    return {
        "selected_candidate_ids": list(state.selected_candidate_ids),
        "start_times_s": dict(state.start_times_s),
    }
```

```bash
python sandbox/eos_dsh/evaluate.py solution.py
```

This command evaluates the solver on five `300-3` development instances and saves the source, metrics, and schedules under `results/frozen`. It does not require DeepSeek Harness (DSH). The [workspace task](sandbox/eos_dsh/task.md) and [plugin](sandbox/eos_dsh/plugin/) document the optional DSH integration, including its `/opt/experiment`, `/opt/sat-planner`, and `/opt/venv` container layout. Running that plugin requires a compatible DSH installation.

### Train and evaluate PPO

After installing the `ppo` extra, train a policy and compare its validation-selected checkpoint with Greedy:

```bash
python -m eos train-ppo --config eos/experiments/configs/train_ppo.yaml
python -m eos benchmark --config eos/experiments/configs/benchmark_ppo.yaml
```

### Inspect schedules

After installing the `dashboard` extra and running an evaluation, start the dashboard:

```bash
streamlit run eos/dashboard/app.py
```

Use the benchmark and playback views to inspect locally generated results. The 3D globe shows satellite tracks and targets, the 2D map shows ground tracks, and the timeline shows observation windows and scheduled intervals. The 3D view may fetch map assets from external services. The repository does not bundle the historical paper runs.

![Interactive Visualization](assets/interactive-visualization.png)

## Connecting online and local LLM APIs

### Create a design configuration

Save this shared template as `my_service.yaml`. Use one of the connection examples below to set the provider, endpoint, credential variable, and model ID. Set the temperature and budgets for the workflow you want to run. The values below are examples, not shared defaults for all methods.

```yaml
provider: openai_compatible
api_base_url: https://api.openai.com/v1
api_key_env: OPENAI_API_KEY
provider_options: {}
model: your-model-id
temperature: 0.2
max_tokens: null
max_llm_calls: 100
max_design_time_s: 3600
online_time_limit_s: 60
seed: 0
```

Run `python -m eos algorithms --all` and replace `your-workflow` with an entry marked `workflow`. Replace the example paths with separate training, validation, and test instances for your experiment. `resolve-config` combines the shared settings with the selected workflow's defaults and writes a complete config. Add `--set field=value` to override one setting.

```bash
python -m eos resolve-config \
  --workflow your-workflow \
  --config my_service.yaml \
  --training-instances benchmark/instances/300-3/train_uniform_300_3_seed61000 \
  --validation-instances benchmark/instances/300-3/train_uniform_300_3_seed61001 \
  --test-instances benchmark/instances/300-3/train_uniform_300_3_seed61002 \
  --output-root results/my_run \
  --resolved-output my_run.json
python -m eos design --config my_run.json
```

The backslashes are Bash line continuations. In PowerShell, put the first command on one line. Add `--print-config` to `design` to check the resolved settings without sending a request.

### Online APIs

For OpenAI or another service that exposes an OpenAI-compatible Chat Completions API, set these fields. For another provider such as DeepSeek, use the base URL, served model ID, and credential variable for that provider. The client appends `/chat/completions` if the URL does not already end with that path.

```yaml
provider: openai_compatible
api_base_url: https://api.openai.com/v1
api_key_env: OPENAI_API_KEY
model: your-cloud-model-id
```

Set the variable named by `api_key_env` in the shell that runs `design`. Replace `your-api-key` with your credential. Do not store the key in YAML or commit it to Git.

```bash
export OPENAI_API_KEY='your-api-key'
```

```powershell
$env:OPENAI_API_KEY = 'your-api-key'
```

The native Anthropic adapter uses the Messages API and the fields below. The hosted Messages API requires an explicit output limit, so it is not compatible with the uncapped template above. For an uncapped run, choose a compatible endpoint that accepts requests without an explicit output limit.

```yaml
provider: anthropic
api_base_url: https://api.anthropic.com
api_key_env: ANTHROPIC_API_KEY
model: your-claude-model-id
```

### Local APIs and inference

Start your OpenAI-compatible server, such as vLLM, SGLang, llama.cpp, LM Studio, or TabbyAPI. Use its actual address and the model ID it serves. Set the key variable as above. If your server does not check keys, a non-empty local placeholder is enough. Use a separate variable so the client does not send your cloud credential to the local server.

```yaml
provider: openai_compatible
api_base_url: http://127.0.0.1:8000/v1
api_key_env: LOCAL_LLM_API_KEY
model: your-served-model-id
```

For OpenAI-compatible servers, `provider_options.extra_body` adds request fields and `provider_options.headers` adds HTTP headers. Do not put credential values in those fields.

For Ollama's native API, start Ollama and make the model available first. Use the model tag shown by `ollama list` and omit any cloud key setting.

```yaml
provider: ollama
api_base_url: http://127.0.0.1:11434
model: your-ollama-model-tag
```

To run a model through Transformers without an HTTP server, install `python -m pip install -e ".[local-llm]"`, set `provider: transformers`, and set `model` to a Hugging Face model ID or local checkpoint path. Remove `api_base_url` and `api_key_env` from the template.

To replay saved replies without a model, set `provider: response_file` and `response_dir` to a directory containing `0001.txt`, `0002.txt`, and subsequent replies. An extension can also register a provider with `eos.base.llm.register_llm_provider` or the `eos.llm_providers` entry point.

## Datasets and custom scales

Choose the task count, satellite count, orbital planes, and seed for your experiment. The generator has eight built-in scenarios (`S1` through `S8`). Use a detailed scenario YAML to change target distributions and physical constraints as well as the scale. Use different seeds and keep development and test instances separate.

```bash
python -m eos scenarios
python -m eos generate --scenario S1 --task-count 400 --num-satellites 4 --num-planes 2 --seed 42 --output-root data/custom
python -m eos generate --config eos/experiments/configs/generate.yaml
python -m eos generate --scenario-config path/to/scenario.yaml --seed 42 --output-root data/custom
```

`--config` reads a generation recipe. `--scenario-config` reads the scenario parameters directly. Pass the generated instance directories to `evaluate`, `benchmark`, or the appropriate design split.

### Reference development tiers

The paper used the six example tiers below. Each has five frozen instances under `benchmark/instances/`. The task counts, satellite counts, and 60-second per-instance budget are reference settings, not limits on what you can generate or evaluate.

| Tier | Tasks | Satellites | Mean candidate windows | Development instances | Time limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| `200-3` | 200 | 3 | 505.4 | 5 | 60 s |
| `300-3` | 300 | 3 | 741.4 | 5 | 60 s |
| `500-4` | 500 | 4 | 1,658.8 | 5 | 60 s |
| `800-5` | 800 | 5 | 3,322.4 | 5 | 60 s |
| `1600-8` | 1,600 | 8 | 10,631.0 | 5 | 60 s |
| `2000-10` | 2,000 | 10 | 16,552.8 | 5 | 60 s |

The [manifest](benchmark/manifest.json) records each bundled instance's path, seed, counts, and SHA-256 checksum. The 90 unseen instances used in the paper are not part of this checkout.

```bash
python -m eos check-small-cases
python -m unittest tests.test_paper_physical_formulas
```

## Solver contract and scoring

`problem.snapshot` provides the instance, and `problem.candidates()` returns candidate records. Start with `problem.initial_state()`. Use `place()` or `edit()` to obtain a new state and check `accepted` before using it. `start_options()` and `feasible_candidates()` provide feasible choices, `remaining_time_s()` reports the time left, and `profit()` and `validate()` check the resulting plan.

Return `selected_candidate_ids` and `start_times_s`, with a start time in seconds for each selected candidate. Submitted solvers may import `math`, `random`, `time`, `heapq`, `bisect`, `collections`, `itertools`, `functools`, `operator`, `statistics`, and `copy`. Do not use external optimization libraries in submitted solvers or hard-code instance answers. These restrictions do not apply to bundled comparison planners such as the MILP baseline.

A timeout, execution error, or constraint violation scores zero on that instance. For the single-visit benchmark, normalized reward divides feasible reward by the total reward of tasks with candidate windows. It is not an optimality gap. The local runner uses import checks and a subprocess timeout, not an operating-system security sandbox. Only run solver code you trust locally.

## Repository layout

```text
assets/                Paper figures used in this README
benchmark/             Frozen development instances and their manifest
eos/
  adapters/gym/        Scheduling environments for reinforcement learning
  adapters/llm4ad/     LLM4AD code, sampling, and profiling interfaces
  algorithms/          AgentAD, ALNS, EoH, FunSearch, GA, Greedy, HillClimb, MILP, PPO, RandSample, ReEvo
  base/                Data models, algorithm registry, and model clients
  dashboard/           Streamlit results and schedule viewer
  environment/         Scenario generation and planning rules
  evaluation/          Solver execution, independent validation, and scoring
  experiments/         CLI commands and example configurations
sandbox/eos_dsh/       Custom-solver evaluator and optional DSH integration
tests/                 Offline physical-model checks
```

## Citation

```bibtex
@misc{yan2026agenteosbench,
  title  = {{AgentEOS-Bench}: Benchmarking {LLM} Agents for Multi-Satellite Earth Observation Scheduling},
  author = {Yan, Yu and Sun, Ran and Zhang, Chengxi and Wang, Jihe},
  year   = {2026}
}
```

## License

The primary project license is BSD-2-Clause; see [LICENSE](LICENSE). The bundled DeepMind FunSearch database (`eos/algorithms/funsearch/programs_database.py`) retains Apache-2.0; see [eos/algorithms/funsearch/LICENSE](eos/algorithms/funsearch/LICENSE), [NOTICE](NOTICE), and [third-party notices](THIRD_PARTY_NOTICES.md). Academic citation and contacting the LLM4AD team for commercial collaboration are voluntary, not license conditions.
