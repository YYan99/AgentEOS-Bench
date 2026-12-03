"""Shared objective instructions used when constructing algorithm prompts."""

RAW_PROFIT_RULES = (
    "\nScoring objective: maximize mean raw profit across training instances. "
    "Each instance contributes the total profit reported by the independent validator, "
    "without normalization. Infeasible candidates cannot be selected as the best program."
)

NORMALIZED_PROFIT_RULES = (
    "\nScoring objective: maximize mean normalized profit across training instances. "
    "For each instance, divide validated total profit by "
    "sum(task.profit * int(task.revisit_count)) over tasks with candidate windows. "
    "If this denominator is nonpositive, the score is zero. "
    "This is not the fraction of completed tasks. Invalid executions receive zero "
    "instance reward; the workflow also tracks feasibility separately."
)
