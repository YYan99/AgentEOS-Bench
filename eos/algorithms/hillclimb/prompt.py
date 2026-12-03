"""Algorithm-specific improvement prompt for HillClimb."""


def improvement_prompt(task, best):
    """Request a strict training-profit improvement over the current incumbent."""
    return (
        task.description.strip() + "\nFollow the interface contract and execution limits in the system message.\n"
        "The current best complete scheduling program has mean normalized training reward %.8f.\n%s\n"
        "Improve this program to increase scheduling profit on training tasks. Output only one complete "
        "def solve(problem, seed=0): function. Put all required permitted imports and helper "
        "functions inside solve; the function-template sampler retains only its function body. "
        "The new program replaces the incumbent only if it is feasible on all training instances "
        "and strictly improves the mean reward."
        % (best["mean_reward"], best["source"])
    )
