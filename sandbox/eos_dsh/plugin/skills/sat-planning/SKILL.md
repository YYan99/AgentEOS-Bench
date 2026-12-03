---
name: sat-planning
description: Construct EOS schedules and evaluate profit against resource bounds.
---

Read /opt/experiment/task.md and call sat_context once. Read relevant kernel code for the active constraints. Use instance fields for capacities, resources and candidates; the standalone solve must not import the plugin or read stored answers.

For this small integer-profit setting, make the FIRST solver a profit-indexed DP target selector followed by feasible scheduling. Store the minimum resource cost for each exact profit, update in descending profit order, and reconstruct selected tasks. Use duration as resource cost only when energy and storage are proportional to duration with consistent ratios. Otherwise use the actual resource fields.

sat_context supplies a score bound, not a selected task set. Running DP to construct task sets is useful; recomputing a bound solely to verify the supplied number is unnecessary. A perturbed-cost DP may provide another target set, but its optimum is not an upper bound on the original problem.

Try scheduling target tasks on their visible satellites, balancing resource loads and varying insertion order. For allowed start interval [l_i, u_i], duration d_i and gap g, use E_i = max(l_i, E_(i-1) + d_(i-1) + g_(i-1,i)) and L_i = min(u_i, L_(i+1) - d_i - g_(i,i+1)). The backward recurrence subtracts the current task duration. Move later observations within these envelopes when inserting.

Evaluate the first working solver with sat_evaluate before adding a full search framework. If tasks remain unscheduled, retain the best feasible schedule and add targeted assignment repair or destroy/repair search based on feedback. Modify a copy of current; replace current only on acceptance. Keep best separately. Use a sparse greedy start instead of full DP when its state space is too large.

Use sat_evaluate for formal evaluations; it calls the original evaluator and saves source snapshots. Auxiliary solves follow the same per-instance time limit. Optimize mean raw profit. Preserve the best evaluated source at /workspace/solution.py and report its saved_to, per-instance profit, gap and runtime.

Optimality evidence is a valid schedule matching a valid upper bound in sat_evaluate. Completing an internal target set alone proves feasibility, not optimality. Search failure does not prove a bound unattainable. Stop when all cases are certified by the evaluator or an explicitly supplied development budget is exhausted; do not invent a budget.
