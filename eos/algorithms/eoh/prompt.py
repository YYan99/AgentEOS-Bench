"""Build EoH prompts from the task and complete parent solvers."""


def _build_prompt(task_prompt, instruction, template_source, parents=()):
    sections = [task_prompt, instruction]
    for index, (description, source) in enumerate(parents, start=1):
        sections.append(f"Parent {index}: {description}\n```python\n{source}\n```")
    sections.append(
        "Respond with a one-sentence algorithm summary enclosed in braces. "
        "Then provide one fenced Python block containing the complete solver. "
        "Keep the entry point and return format shown below; replace the example body.\n"
        f"```python\n{template_source.strip()}\n```"
    )
    return "\n\n".join(sections)


def build_i1_prompt(task_prompt, template_source):
    return _build_prompt(task_prompt, "Design an initial scheduling solver from scratch.", template_source)


def build_e1_prompt(task_prompt, parents, template_source):
    return _build_prompt(task_prompt, "Use a solver structure distinct from those of the parents.",
                         template_source, parents)


def build_e2_prompt(task_prompt, parents, template_source):
    return _build_prompt(task_prompt, "Identify a design idea shared by the parents and use it in a structurally different solver.",
                         template_source, parents)


def build_m1_prompt(task_prompt, parent, template_source):
    return _build_prompt(task_prompt, "Change the structure of the parent solver to improve its schedules.",
                         template_source, (parent,))


def build_m2_prompt(task_prompt, parent, template_source):
    return _build_prompt(task_prompt, "Keep the parent solver's structure and tune its main parameters.",
                         template_source, (parent,))
