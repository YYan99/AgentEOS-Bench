"""AgentAD-style complete scheduling algorithm generation, test feedback, and iterative improvement workflow."""

from __future__ import annotations

import json
import hashlib
import math
from typing import List
from typing import Sequence

from eos.evaluation import evaluator
from eos.algorithms.agentad import evaluation as algorithm_evaluation
from eos.base.models import DesignTrace
from eos.environment.planning.features import FEATURE_NAMES
from eos.base.code import extract_algorithm_source, ALLOWED_IMPORTS
from eos.base.context import SearchAlgorithm
from eos.base.context import BudgetExceeded
from eos.base.context import DesignContext
from eos.base.context import DesignTask
from eos.base.context import WorkflowResult
from eos.algorithms.agentad.prompts import NULLABLE_FIELD_CONTRACT
from eos.algorithms.agentad.prompts import experiment_facts
from eos.algorithms.agentad.prompts import system_prompt
from eos.algorithms.agentad.prompts import version


def _evaluate(task, source, context, split, allowed_imports=("math",)):
    """Delegate candidate evaluation to the AgentAD evaluation adapter."""
    problems = task.training_problems if split == "train" else task.validation_problems
    return algorithm_evaluation.evaluate_agentad(
        problems or task.training_problems, source, seed=context.seed,
        timeout_s=context.budget.online_time_limit_s,
        check_time=context._check_time, record_evaluation=context.record_evaluation,
        allowed_imports=allowed_imports)


class AgentADAlgorithm(SearchAlgorithm):
    """Simulate algorithm optimization, programming, test repair, and documentation generation with staged role prompts."""

    name = "agentad"
    state_key = "agentad"

    @classmethod
    def from_config(cls, *, disabled_components="", **options):
        """Parse the comma-separated component selection in configuration."""
        components = tuple(item.strip() for item in disabled_components.split(',') if item.strip())
        return cls(disabled_components=components, **options)

    def __init__(
        self,
        paper_mode: bool = True,
        max_initial_algorithms: int = 3,
        max_optimization_rounds: int = 50,
        max_successful_enhancements: int = 10,
        max_test_attempts: int = 5,
        paper_experiment: str = "comparison",
        disabled_components: Sequence[str] = (),
    ):
        # Section 5 workflow statistics and Section 5.4 algorithm comparison use different budgets, must be selected separately.
        self.evaluation_source_sha256 = evaluator.source_fingerprints()
        self.paper_mode = bool(paper_mode)
        self.max_optimization_rounds = int(max_optimization_rounds)
        if self.max_optimization_rounds < 1:
            raise ValueError("Optimization rounds must be positive")
        self.prompt_protocol_version = "appendix_v3_restored"
        if paper_experiment not in {"comparison", "workflow_statistics"}:
            raise ValueError("Unknown AgentAD paper experiment type")
        self.paper_experiment = paper_experiment
        self.disabled_components = tuple(sorted(set(str(item).upper() for item in disabled_components)))
        if set(self.disabled_components) - {"AO", "CT", "PM", "MS", "CC"}:
            raise ValueError("Unknown AgentAD ablation component")
        self.max_initial_algorithms = max(1, int(max_initial_algorithms))
        self.max_successful_enhancements = max(1, int(max_successful_enhancements))
        self.max_test_attempts = max(1, int(max_test_attempts))

    def _search(self, task: DesignTask, context: DesignContext) -> WorkflowResult:
        history = context.checkpoint_state.get(self.state_key, {})
        history = dict(history) if isinstance(history, dict) else {}
        best_source = history.get("best_source")
        best_fitness = float(history["best_fitness"]) if history.get("best_fitness") is not None else float("-inf")
        best_metrics = history.get("best_metrics")
        failures: List[str] = list(history.get("failures", []))
        initial_attempts = int(history.get("initial_attempts", 0))
        successful_enhancements = int(history.get("successful_enhancements", 0))
        in_progress = history.get("in_progress")
        optimization_iterations = int(history.get("optimization_iterations", 0))
        unsuccessful_optimizations = int(history.get("unsuccessful_optimizations", 0))
        memory_stream = list(history.get("memory_stream", []))
        memory_summary = str(history.get("memory_summary", ""))
        summarized_messages = int(history.get("summarized_messages", 0))
        current_version = history.get("current_version") or version(best_source, best_metrics)
        rejected_versions = list(history.get("rejected_versions", []))
        round_batch = history.get("round_batch")
        facts = experiment_facts(task, context.budget, self.max_optimization_rounds)
        statistics_mode = self.paper_mode and self.paper_experiment == "workflow_statistics"
        call_limit = context.budget.max_llm_calls
        allowed_imports = ALLOWED_IMPORTS if self.paper_mode else ("math",)

        def save_state() -> None:
            context.checkpoint(self.state_key, {
                "best_source": best_source,
                "best_fitness": best_fitness if math.isfinite(best_fitness) else None,
                "best_metrics": best_metrics,
                "failures": failures,
                "initial_attempts": initial_attempts,
                "successful_enhancements": successful_enhancements,
                "in_progress": in_progress,
                "optimization_iterations": optimization_iterations,
                "unsuccessful_optimizations": unsuccessful_optimizations,
                "memory_stream": memory_stream,
                "memory_summary": memory_summary,
                "summarized_messages": summarized_messages,
                "paper_experiment": self.paper_experiment,
                "current_version": current_version,
                "rejected_versions": rejected_versions,
                "round_batch": round_batch,
            })

        def ask(stage, prompt):
            nonlocal memory_summary, summarized_messages
            if not self.paper_mode:
                return context.request(stage, prompt)
            versions = {"current_parent": round_batch["parent"] if round_batch else current_version,
                        "historical_best": version(best_source, best_metrics, "best"),
                        "recent_rejected": [{key: value for key, value in item.items() if key != "source"} for item in rejected_versions[-3:]]}
            # Each atomic dialogue saves PM instructions and assistant output; upon recovery, do not repeat completed role calls.
            cache = in_progress.setdefault("atomic_chats", {}) if isinstance(in_progress, dict) else {}
            key = stage + ":" + hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            chat = cache.setdefault(key, {})
            if "MS" not in self.disabled_components and len(memory_stream) - summarized_messages >= 8:
                memory_summary = context.request(
                    "memory_reflection", "Refine long-term decision memory, retaining algorithm structure, effective improvements, failure reasons, and unresolved issues for each stage, "
                    "Merge existing summaries, keep within 1500 words; do not fabricate test conclusions.\nExisting summary: %s\nNew dialogue: %s"
                    % (memory_summary, json.dumps(memory_stream[summarized_messages:], ensure_ascii=False)),
                    temperature=0.5, top_p=0.9,
                    system_prompt=system_prompt("memory_reflection", facts, versions),
                )
                summarized_messages = len(memory_stream)
                save_state()
            memory_context = json.dumps({"long_term": memory_summary, "recent": memory_stream[summarized_messages:]}, ensure_ascii=False)
            if "MS" in self.disabled_components:
                memory_context = "Memory stream has been disabled according to ablation settings."
            if "instruction" not in chat:
                chat["instruction"] = "PM has been disabled according to ablation settings, executing role tasks directly." if "PM" in self.disabled_components else context.request(
                    "project_manager",
                    "You are the Project Manager PM. Based on the following complete memory and current task, give executable instructions to the target agent, "
                    "Check previous failure reasons, clarify the current goal; do not complete the task on behalf of the agent.\nTarget agent: %s\nTask: %s\nMemory: %s"
                    % (stage, prompt, memory_context),
                    temperature=0.5, top_p=0.9,
                    system_prompt=system_prompt("project_manager", facts, versions),
                )
                save_state()
            if "response" not in chat:
                chat["response"] = context.request(
                    stage, prompt + "\nPM Instructions:" + chat["instruction"]
                    + "\nHistorical Memory:" + memory_context
                    + "\nFirst check past decisions and failure reasons, then complete the current responsibilities.",
                    temperature=0.5, top_p=0.9,
                    system_prompt=system_prompt(stage, facts, versions),
                )
                memory_stream.append({"role": stage, "instruction": chat["instruction"], "response": chat["response"]})
                save_state()
            return chat["response"]

        def finish_candidate(source, metrics):
            nonlocal round_batch, in_progress, current_version, optimization_iterations, unsuccessful_optimizations
            candidate = version(source, metrics, "evaluated" if metrics is not None else "invalid")
            if candidate is None:
                candidate = {"source_sha256": None, "source": "", "metrics": None, "status": "invalid"}
            candidate["direction"] = int(in_progress.get("direction", 0))
            if metrics is None or metrics["fitness"] < best_fitness:
                rejected_versions.append(candidate)
            if self.paper_mode and in_progress["phase"] != "initial":
                round_batch["candidates"].append(candidate)
                context.events.append({"type": "agentad_direction_finished", "generation": round_batch["generation"],
                    **{key: value for key, value in candidate.items() if key != "source"}})
                if len(round_batch["candidates"]) == 3:
                    valid = [item for item in round_batch["candidates"] if item["metrics"] is not None]
                    if valid:
                        current_version = max(valid, key=lambda item: item["metrics"]["fitness"])
                    optimization_iterations += 1
                    unsuccessful_optimizations = 0 if best_fitness > round_batch["starting_best"] else unsuccessful_optimizations + 1
                    context.events.append({"type": "agentad_round_finished", "generation": round_batch["generation"], "directions": 3})
                    round_batch = None
            elif metrics is not None:
                current_version = candidate
            in_progress = None
            save_state()

        # Save the response of the current stage, allowing continuation from the most recently completed agent stage after an API interruption.
        try:
            while context.calls < call_limit or in_progress or round_batch:
                if self.paper_mode and not statistics_mode and optimization_iterations >= self.max_optimization_rounds and not in_progress and not round_batch:
                    break
                if statistics_mode and not in_progress and not round_batch and (unsuccessful_optimizations >= self.max_test_attempts or (not best_source and initial_attempts >= self.max_initial_algorithms)):
                    break
                if self.paper_mode and "AO" in self.disabled_components and best_source and not in_progress:
                    break
                if statistics_mode and best_source and successful_enhancements >= self.max_successful_enhancements and not in_progress and not round_batch:
                    break
                if not isinstance(in_progress, dict):
                    if context.calls >= call_limit and not round_batch:
                        break
                    try:
                        is_paper_initial = self.paper_mode and (not best_source if not statistics_mode else initial_attempts < self.max_initial_algorithms)
                        if not is_paper_initial and not round_batch:
                            context.begin_generation("algorithm_programming")
                            if self.paper_mode:
                                round_batch = {"generation": context.generations, "parent": current_version,
                                    "starting_best": best_fitness, "plan": None, "candidates": []}
                    except BudgetExceeded:
                        break
                    in_progress = {
                        "generation": context.generations,
                        "idea": None,
                        "source_text": None,
                        "phase": (
                            "initial"
                            if self.paper_mode and (not best_source if not statistics_mode else initial_attempts < self.max_initial_algorithms)
                            else "optimization"
                        ),
                        "test_attempts": 0,
                        "direction": len(round_batch["candidates"]) + 1 if round_batch else 0,
                    }
                    save_state()

                generation = int(in_progress["generation"])
                phase = str(in_progress.get("phase", "optimization"))
                idea = in_progress.get("idea")
                if idea is None:
                    if best_source and phase != "initial":
                        parent = round_batch["parent"] if round_batch else version(best_source, best_metrics)
                        if not round_batch or round_batch["plan"] is None:
                            plan = ask(
                            "algorithm_optimizer",
                            ("As the Algorithm Optimizer agent, propose three distinct optimization directions for the same explicit parent. For Direction 1, Direction 2, and Direction 3, respectively, provide key code modifications, parameters, and validation rationale. The three directions will be generated and executed separately, not merged.\n" if self.paper_mode else "As the Algorithm Optimizer agent, propose one measurable improvement, providing only a brief objective.\n") +
                            "Parent version:\n%s" % json.dumps(parent, ensure_ascii=False),
                            )
                            if round_batch:
                                round_batch["plan"] = plan
                                save_state()
                        else:
                            plan = round_batch["plan"]
                        idea = plan + ("\nThis iteration implements only Direction %d; other directions are implemented by other independent candidates." % in_progress["direction"] if self.paper_mode else "")
                    else:
                        idea_prompt = (
                            "You are the Algorithm Designer (AD) agent of AgentAD. Please propose for Earth observation satellite scheduling "
                            "a complete heuristic that is executable, interpretable, and capable of handling window conflicts, attitude transitions, revisits, and resource constraints. "
                            "Independently select the algorithm category, operators, parameters, and combination method, explaining each step and how to implement it within the platform interface. "
                            "Do not assume inputs that are not provided; finally, provide only the design description."
                            if self.paper_mode else
                            "Design a concise, executable greedy strategy for continuous-time satellite task scheduling. "
                            "Only select and insert observations through the problem interface provided by the platform; focus on profit density, revisit margin, "
                            "and window urgency to propose a verifiable sorting approach. Do not propose MILP, external solvers, or non-existent interfaces. "
                            "Provide only a brief design idea; do not output code."
                        )
                        idea = ask("algorithm_designer", idea_prompt)
                    in_progress["idea"] = idea
                    save_state()

                source_text = in_progress.get("source_text")
                if source_text is None:
                    code_prompt = (
                        "As the Algorithm Programmer agent, please implement the following design, outputting concise executable Python source code and defining:\n"
                        "def solve(problem, seed=0):\n    ...\n"
                        "Problem interface: problem.initial_state() creates an empty state; "
                        "problem.feasible_candidates(state) returns currently insertable candidate_id; "
                        "problem.candidate_features(state, candidate_id) returns read-only features (available keys: %s); "
                        "problem.place(state, candidate_id) returns a PlacementResult; only when accepted is true, "
                        "update the state using placement.state; problem.to_schedule(state, method, seed) returns a Schedule.\n"
                        "Complete read-only data: problem.snapshot.tasks/satellites/candidates are raw data objects, "
                        "fields and real samples are defined in system experimental facts; problem.candidates() enumerates candidates. "
                        "state.selected_candidate_ids and state.start_times_s record the current schedule. "
                        "You can use problem.place(state, candidate_id, start_s=chosen_time) to select a specific start time within the window, "
                        "or problem.earliest_feasible_start(state.selected_candidate_ids, state.start_times_s, candidate_id) to query the earliest feasible time. "
                        "You can rebuild the schedule from initial_state by retaining candidates and their start times to implement removal/destroy-repair, "
                        "and re-insert other tasks; the interface does not restrict to greedy only, and you must not modify read-only instances or bypass independent validation.\n"
                        "Correct insertion syntax: placement = problem.place(state, candidate_id); "
                        "if placement.accepted: state = placement.state. "
                        "Do not assign the PlacementResult object itself to state."
                        + (("You may import: " + ", ".join(allowed_imports) + ". Define solve as the entrypoint; helper functions and iterative search are allowed. ")
                           if self.paper_mode else
                           "First sort candidates once, then insert sequentially. Only import math, define only solve, and do not exceed 40 lines.")
                        + "Do not call non-existent attributes."
                        + "The platform will execute in an independent Python process with a time limit, followed by an independent validator in the parent process.\n"
                        + "Design idea:\n%s"
                    ) % (", ".join(FEATURE_NAMES), idea)
                    code_prompt += "\n" + NULLABLE_FIELD_CONTRACT
                    if best_source:
                        parent = round_batch["parent"] if round_batch else version(best_source, best_metrics)
                        code_prompt += "\nThe unique evolutionary parent of this candidate (source code and metrics bound):\n%s\nPlease provide the complete code for this direction." % json.dumps(parent, ensure_ascii=False)
                    if self.paper_mode:
                        if "CC" not in self.disabled_components:
                            plan = ask("algorithm_programmer_plan", "Break down the algorithm into ordered implementation steps, functions, and validation points according to the code chain mechanism.\n" + str(idea))
                            code_prompt += "\nStep-by-step implementation plan:" + plan
                    source_text = ask("algorithm_programmer", code_prompt)
                    in_progress["source_text"] = source_text
                    save_state()

                # The original text sets 'abandon after test failure' to a maximum of five attempts; each attempt includes
                # code extraction, sandbox execution, and independent constraint validation; the repair request itself does not count as a successful test.
                test_attempts = int(in_progress.get("test_attempts", 0))
                current_source_text = str(source_text)
                source = in_progress.get("evaluated_source", "")
                metrics = in_progress.get("evaluated_metrics")
                while metrics is None:
                    test_attempts += 1
                    in_progress["test_attempts"] = test_attempts
                    save_state()
                    try:
                        source = extract_algorithm_source(current_source_text)
                        metrics = _evaluate(task, source, context, "train", allowed_imports)
                        if metrics["valid_rate"] < 1.0:
                            invalid_rows = [
                                row for row in metrics["instances"] if not row["valid"]
                            ]
                            feedback = [
                                "%s: %s" % (
                                    row["instance_id"],
                                    "; ".join(
                                        error.splitlines()[0]
                                        for error in row["errors"][:2]
                                    ) or "Schedule failed independent validation",
                                )
                                for row in invalid_rows
                            ]
                            raise ValueError(
                                "Candidate is invalid in training instances:" + " | ".join(feedback)
                            )
                        in_progress["evaluated_source"] = source
                        in_progress["evaluated_metrics"] = metrics
                        save_state()
                    except BudgetExceeded:
                        raise
                    except Exception as exc:
                        metrics = None
                        failures.append("Generation %d (test attempt %d): %s" % (
                            generation, test_attempts, exc
                        ))
                        if (
                            test_attempts >= self.max_test_attempts or (self.paper_mode and 'CT' in self.disabled_components) or context.calls >= context.budget.max_llm_calls or (context.elapsed_s >= context.budget.max_design_time_s)
                        ):
                            # The current candidate is defined as failed and abandoned in the original text; continue with subsequent initial candidates or
                            # optimization generations; existing best_source will not be overwritten by invalid candidates.
                            break
                        repair_prompt = (
                            "As the Code Tester and Debugger agent, please make minimal modifications to the following satellite scheduling algorithm."
                            + (("Define solve(problem, seed=0) as the entrypoint; preserve helper functions and the complete heuristic structure. Allowed imports: " + ", ".join(allowed_imports) + ". ")
                               if self.paper_mode else
                               "Define only solve(problem, seed=0), you may only import math, and do not exceed 40 lines.")
                            + "problem.place(state, id) returns a PlacementResult; the correct state update is:"
                            + "placement = problem.place(state, candidate_id); "
                            + "if placement.accepted: state = placement.state. "
                            + ("" if self.paper_mode else "First sort initial candidates then attempt place one by one; do not repeatedly scan candidates. ")
                            + "Finally return problem.to_schedule(state, method, seed)."
                            + "Do not add interfaces not provided by the platform; output only complete source code."
                            + "Error or validation feedback:\n%s\nSource code:\n%s"
                        ) % (str(exc), current_source_text)
                        repair_prompt += "\n" + NULLABLE_FIELD_CONTRACT
                        if self.paper_mode:
                            if "CC" not in self.disabled_components:
                                diagnosis = ask("code_tester", "Locate errors step by step, explain the reasons, and list repair steps, without modifying the algorithm objective.\n" + repair_prompt)
                                repair_prompt += "\nCT Diagnosis:" + diagnosis
                        repaired = ask("code_repair", repair_prompt)
                        current_source_text = repaired
                        in_progress["source_text"] = repaired
                        in_progress["repair_source_text"] = repaired
                        save_state()

                if metrics is None:
                    if self.paper_mode and phase == "initial":
                        initial_attempts += 1
                    finish_candidate(source, None)
                    continue

                # Compatible with the platform's original workflow: even if a candidate is temporarily illegal, its diagnostic artifacts are retained;
                # paper_mode only counts improvements that pass complete validation as 'successful improvements'.
                previous_best_metrics = best_metrics
                improved = metrics["fitness"] > best_fitness
                if improved:
                    best_source = source
                    best_fitness = metrics["fitness"]
                    best_metrics = metrics
                    if self.paper_mode and phase != "initial":
                        successful_enhancements += 1
                    save_state()
                if self.paper_mode and "CT" not in self.disabled_components:
                    assessment = ask("code_tester", "Review actual test results, compare with the current best, identify effective changes, and provide the basis for the next round of optimization. Do not speculate about unexecuted tests.\nSource code: %s\nResults: %s\nPrevious best: %s\nImproved historical best: %s" % (source, json.dumps(metrics, ensure_ascii=False), json.dumps(previous_best_metrics, ensure_ascii=False), improved))
                    memory_stream.append({"role": "evaluation", "metrics": metrics, "assessment": assessment})
                if self.paper_mode and phase == "initial":
                    initial_attempts += 1
                finish_candidate(source, metrics)
        except BudgetExceeded:
            save_state()

        if not best_source:
            # The paper workflow marks candidates that cannot pass independent testing as failed and ends this design,
            # rather than interrupting the entire batch processing due to exceptions. Save a diagnostic artifact to facilitate result aggregation
            # and distinguish between 'no legal artifact' and 'process crash' during experiment reproduction.
            diagnostic = context.save_artifact(
                "complete_algorithm",
                "# AgentAD did not generate an executable candidate\n",
                metadata={
                    "status": "invalid",
                    "failures": failures,
                    "paper_mode": self.paper_mode,
                    "initial_attempts": initial_attempts,
                    "successful_enhancements": successful_enhancements,
                },
                entrypoint="solve",
                status="invalid",
                input_schema={"type": "PlanningProblemPort", "version": 1},
                output_schema={"type": "Schedule", "version": 1},
            )
            return WorkflowResult(
                workflow=self.name,
                artifacts=(diagnostic,),
                trace=DesignTrace(workflow=self.name, seed=context.seed),
                metadata={

                    "candidate_count": 0,
                    "failures": failures,
                    "paper_mode": self.paper_mode,
                    "initial_attempts": initial_attempts,
                    "successful_enhancements": successful_enhancements,
                },
                status="invalid",
            )

        train_metrics = best_metrics
        validation_pending = False
        try:
            train_metrics = _evaluate(task, best_source, context, "train", allowed_imports)
            validation_metrics = _evaluate(task, best_source, context, "validation", allowed_imports)
        except BudgetExceeded:
            validation_pending = True
            validation_metrics = {
                "status": "budget_exhausted", "valid_rate": None,
                "fitness": None, "instances": [],
            }
        algorithm = context.save_artifact(
            "complete_algorithm",
            best_source,
            metadata={
                "fitness": train_metrics["fitness"],
                "valid_rate": train_metrics["valid_rate"],
                "online_time_limit_s": context.budget.online_time_limit_s if math.isfinite(context.budget.online_time_limit_s) else None,
                "allowed_imports": list(allowed_imports),
            },
            entrypoint="solve",
            status="validated" if train_metrics["valid_rate"] == 1.0 else "invalid",
            input_schema={"type": "PlanningProblemPort", "version": 1},
            output_schema={"type": "Schedule", "version": 1},
        )
        bundle_source = json.dumps({
            "bundle_version": 1,
            "solver": "generated_complete_algorithm",
            "algorithm_artifact": algorithm.artifact_id,
            "entrypoint": "solve",
            "independent_validator": "eos.environment.planning.rules.validate_schedule",
        }, ensure_ascii=False, sort_keys=True)
        bundle = context.save_artifact(
            "algorithm_bundle",
            bundle_source,
            metadata={
                "host_solver": "generated_complete_algorithm",
                "training": train_metrics,
                "validation": validation_metrics,
                "repair_feedback": failures,
            },
            parent_ids=[algorithm.artifact_id],
            entrypoint="solve",
            status=(
                "unvalidated" if validation_pending else
                "validated"
                if train_metrics["valid_rate"] == 1.0
                and validation_metrics["valid_rate"] == 1.0
                else "invalid"
            ),
            input_schema={"type": "PlanningProblemPort"},
            output_schema={"type": "validated Schedule"},
        )
        try:
            documentation = ask(
                "documentation",
                "Please write a English description of no more than 120 characters for this algorithm component, including design trade-offs and validation results.\n"
                "Source code:\n%s\nTraining metrics:\n%s\nValidation metrics:\n%s"
                % (best_source, json.dumps(train_metrics, ensure_ascii=False), json.dumps(validation_metrics, ensure_ascii=False)),
            )
        except BudgetExceeded:
            # The documentation agent is an optional final stage; if the algorithm has passed testing, executable artifacts must not be discarded because the documentation budget
            # is exhausted.
            documentation = "The candidate algorithm is retained with its measured training and validation results."
        context.events.append({"type": "algorithm_documentation", "text": documentation})
        trace = DesignTrace(workflow=self.name, seed=context.seed)
        valid_design = (
            train_metrics["valid_rate"] == 1.0
            and validation_metrics["valid_rate"] == 1.0
        )
        target_completed = (not self.paper_mode or "AO" in self.disabled_components or (
            successful_enhancements >= self.max_successful_enhancements if statistics_mode else
            optimization_iterations >= self.max_optimization_rounds and not round_batch and not in_progress))
        return WorkflowResult(
            workflow=self.name,
            artifacts=(algorithm, bundle),
            trace=trace,
            metadata={
                "training": train_metrics,
                "validation": validation_metrics,
                "failures": failures,
                "paper_experiment": self.paper_experiment,
                "optimization_iterations": optimization_iterations,
                "unsuccessful_optimizations": unsuccessful_optimizations,
                "completed_iterations": optimization_iterations,
                "direction_mapping": "The three appendix directions are tested separately; each set constitutes one round. The configured round limit is independent of LLM call and time budgets.",
                "paper_budget_completed": target_completed,
                "termination_reason": "paper_target_completed" if target_completed else "paper_failed_attempt_limit" if statistics_mode and unsuccessful_optimizations >= self.max_test_attempts else "configured_budget_exhausted",
                "initial_attempts": initial_attempts,
                "successful_enhancements": successful_enhancements,
                "memory_stream": memory_stream,
                "disabled_components": list(self.disabled_components),

                "invalid_reason": "At least one training or validation instance did not generate a legal schedule" if not valid_design and not validation_pending else "",
            },
            status=("budget_exhausted" if validation_pending else
                    ("complete" if target_completed else "budget_exhausted") if valid_design else "invalid"),
        )
