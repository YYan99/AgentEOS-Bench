"""Algorithm-specific fixed prompt for independent sampling."""

from eos.environment.planning.task_spec import TEMPLATE


def sample_prompt(task):
    """Build the same prompt for every independent proposal."""
    return (
        "Algorithm design task: %s.\n%s\n"
        "Independently design a complete solve(problem, seed=0) scheduling program "
        "to maximize feasible schedule profit. Follow the interface contract in "
        "the system message. Output a complete executable Python program.\n"
        "Function template:\n%s"
        % (task.name, task.description, TEMPLATE)
    )
