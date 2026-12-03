"""卫星调度任务的问题定义、类型契约、函数模板与训练场景摘要。"""
from __future__ import annotations

import inspect
import json
from dataclasses import asdict, fields
from typing import get_type_hints

from eos.base.code import ALLOWED_IMPORTS
from eos.base.models import Candidate, Task, Satellite, Instance, PlanningState, PlacementResult, Schedule, ValidationResult
from .problem import PlanningProblem
from .rules import task_visit_limit
from .features import FEATURE_NAMES

INTERFACE_EXAMPLE = '''def solve(problem, seed=0):
    state = problem.initial_state()
    candidates = problem.candidates()
    if candidates and problem.remaining_time_s() > 1.0:
        result = problem.place(state, candidates[0].candidate_id)
        if result.accepted:
            state = result.state
    return {"selected_candidate_ids": list(state.selected_candidate_ids),
            "start_times_s": dict(state.start_times_s)}
'''

TEMPLATE = '''import math
import random
import time

def solve(problem, seed=0):
    """输入为 PlanningProblem 和整数随机种子；输出候选编号列表及开始时间字典。"""
    return {"selected_candidate_ids": [], "start_times_s": {}}
'''

_INTERFACE_RULES = """
生成完整的 def solve(problem, seed=0):，从空排程自主构造并改进结果。
下面是实际接口契约；不得猜测其他方法、字段或省略必需参数。

【数据与状态】
problem 是 PlanningProblem 对象，不是字典，也不保存可变的“当前排程”。
problem.snapshot 是只读 Instance；不得修改它及其任务、候选、卫星。
problem.candidates() 返回 Candidate 对象序列，不是编号序列或字典序列。
Candidate 的基础字段为 candidate_id:int、task_id:str、satellite_id:str、
window_id:str、window_start_s:float、window_end_s:float、duration_s:float、
min_elevation_deg:float、max_off_nadir_deg:float。它没有 id、profit、earliest_start 字段。
一个任务可能有多个卫星/时间窗候选，candidate_id 与 task_id 不可混用。
tasks = problem.snapshot.task_by_id() 返回 task_id 到 Task 对象的字典。
tasks[c.task_id].profit 是任务收益；Task 还提供 task_id、release_s、deadline_s、
duration_s、revisit_count、latitude_deg、longitude_deg。
problem.snapshot.horizon_s 是规划时域（秒）。开始时间是连续秒数，可为浮点数。
state = problem.initial_state() 创建空 PlanningState，不需要导入或构造该类型。
state.selected_candidate_ids 是候选编号元组；state.start_times_s 是 {int: float} 映射。
不要直接修改 state 或其映射；通过以下方法获得新状态。

【查询和转换：参数名与顺序必须匹配】
problem.remaining_time_s() -> float：当前算法剩余运行秒数；循环中检查并提前返回。
problem.remaining_visits(state, task_id) -> int：任务尚可安排的访问次数。
problem.feasible_candidates(state) -> Sequence[int]：当前至少有一个可行开始时间的候选编号。
problem.start_options(state, candidate_id, preferred_start_s=None) -> Sequence[float]：
返回该候选在给定状态下的一组合法开始时间，无可行时间时为空；不是获取候选列表的方法。
返回值可能是不可变元组。若需打乱或修改，先 options = list(problem.start_options(state, candidate_id))，
再 rng.shuffle(options)；不能直接 shuffle 原始返回值。
problem.feasible_start_range(state, candidate_id) -> (lower, upper) 或 None：
返回包含最早可行时间的首个连续区间，不代表所有可行区间。
problem.candidate_features(state, candidate_id) -> dict[str, float]：
可用键包括 profit、duration_s、profit_per_second、window_length_s、window_slack_s、
remaining_visit_count、scheduled_visit_count；字段取值随状态计算。
problem.profit(state) -> float：检查合法性并返回总收益；非法状态会抛出异常。
problem.to_schedule(state, method, seed=0, status="ok", backend="") -> Schedule。
problem.validate(schedule) -> ValidationResult，包含 valid、errors、selected_profit。

【插入与局部编辑】
problem.place(state, candidate_id, start_s=None) -> PlacementResult：
start_s=None 时尝试最早可行开始时间；否则尝试指定的连续开始时间。
problem.edit(state, remove_ids=(), additions=(), fixed_state=None) -> PlacementResult：
remove_ids 是要移除的候选编号序列；additions 是 (candidate_id, start_s) 二元组序列。
注意：仅 place 的 start_s 支持 None。edit 的 additions 中开始时间必须是有限数值，不能传 None。
需要删除后自动寻找新时间时：先 removed = problem.edit(state, remove_ids=(old_id,))；
仅当 removed.accepted 时再 added = problem.place(removed.state, new_id)。
仅当 added.accepted 且收益满足你的接受条件时采用 added.state，否则保留原 state。
例如 result = problem.edit(state, remove_ids=(old_id,), additions=((new_id, new_start),))。
fixed_state 是可选的受保护 PlanningState，通常省略。
两种操作都不修改原状态，返回对象也不是布尔值或收益：
必须检查 result.accepted，仅成功时采用 state = result.state；result.errors 提供失败原因。
不能用 if result 判断成功，不能假定失败一定抛异常。保留旧 state 即可回退。
place/edit 会检查真实约束，不要仅靠时间重叠自行判定排程合法。

[Return format]
Return a schedule dictionary:
{"selected_candidate_ids": list(state.selected_candidate_ids),
 "start_times_s": dict(state.start_times_s)}。
start_times_s 必须是候选编号到时间的字典，不是时间列表；每个所选编号须有对应开始时间。
空排程用 [] 和 {}。不允许调用不存在的 problem.get_schedule() 或读取 problem.schedule。
The host workflow assigns the algorithm identity when recording results.
The scoring objective is specified separately by the workflow.
Compilation errors, execution errors, timeouts, or infeasible schedules are failures.

【执行限制】
允许导入的模块：{allowed_imports}。不得导入 eos、其他求解器或白名单之外的模块。
辅助函数放在 solve 内部，以便函数抽取时保留；导入也可放在 solve 内。
Python 全部内置函数、属性访问及方法调用均可用，不设置函数名或属性名黑名单。
例如 getattr、hasattr、setattr、delattr、vars、dir、globals、locals、eval、exec、compile、open、print 均可使用。
可直接访问对象属性、调用对象方法，也可将方法保存到变量后调用；双下划线属性不单独禁止。
这些调用仍遵循对象自身的 Python 语义：只读对象不能赋值，不存在的属性或方法不能凭空调用。
普通导入、__import__ 及动态执行中的导入均须遵守模块白名单。
print 输出不会影响排程结果解析。删除排程中的观测仍通过 problem.edit 操作。
局部容器、排序、循环和 random.Random(seed) 可用。不得修改时限或调用已有完整求解器。
可用 heapq 构造优先队列、collections 管理容器、itertools 组合迭代；也可用 sorted 或 list.sort。
耗时查询和嵌套循环内也要检查剩余时间，至少预留1秒返回，不要等剩余时间为0才退出。

【可执行的接口用法示例】
以下示例仅演示一次插入及返回，不是默认求解策略。
```python
""".replace("{allowed_imports}", "、".join(ALLOWED_IMPORTS)) + INTERFACE_EXAMPLE + "```\n"

PROBLEM_DESCRIPTION = """【问题定义：多卫星对地观测任务调度】
设计完整排程算法，在规定计算时间内最大化合法观测的总收益。
输入包含卫星、地面任务以及预先计算好的可见观测窗口，不需要重新计算轨道可见性。
每个 Candidate 表示一颗卫星对一个任务的一段可见窗口，不是固定开始时间的观测。
决策包括选哪些候选窗口，以及窗口内的具体连续开始时间；任务与候选不是一一对应。
不同卫星可以并行；同一卫星的观测必须满足占用和转换时间约束。
观测需满足窗口、任务释放/截止时间、规划时域、访问次数，以及实例实际启用的资源和能力约束。
任务收益可能在启用复杂约束时随开始时间衰减，以 problem.profit 和环境校验为准。
只安排部分任务是允许的；以可行收益为目标，而非强制安排全部任务。
从运行时数据读取规模与参数，不得把实例编号、固定排程或训练实例答案写入代码。
下面只提供训练实例摘要；独立验证和测试实例不参与提示词构造。
"""


def _type_text(annotation):
    """将真实类型转换为便于模型阅读的声明。"""
    if isinstance(annotation, type):
        return annotation.__name__
    return str(annotation).replace('typing.', '').replace('eos.base.models.', '')


def build_type_contract():
    """直接读取数据类字段和公开方法签名，防止文档与实现分离。"""
    lines = ['【类型声明：由环境提供，无需生成或导入这些类】',
             '以下类型注解仅用于说明；生成的 solve 不写类型注解。',
             'List/Dict/Tuple/Mapping/Sequence/Optional 为标准类型记法；Optional 表示可以为 None。',
             '时间字段 _s 的单位为秒，_deg 为度，_rad 为弧度，_m 为米，_mb 为MB，_wh 为Wh。',
             '```python']
    for cls in (Satellite, Task, Candidate, Instance, PlanningState, PlacementResult, Schedule, ValidationResult):
        lines.append('class ' + cls.__name__ + ':')
        hints = get_type_hints(cls)
        for field in fields(cls):
            lines.append('    ' + field.name + ': ' + _type_text(hints[field.name]))
        if cls is Instance:
            lines.extend(['    def task_by_id(self) -> Dict[str, Task]: ...',
                          '    def candidate_by_id(self) -> Dict[int, Candidate]: ...',
                          '    def satellite_by_id(self) -> Dict[str, Satellite]: ...'])
    lines.extend(['class PlanningProblem:', '    snapshot: Instance  # 只读属性'])
    for name in ('candidates', 'initial_state', 'remaining_time_s', 'remaining_visits',
                 'task_visit_counts', 'feasible_candidates', 'candidate_features',
                 'earliest_feasible_start', 'feasible_start_range', 'start_options',
                 'place', 'edit', 'profit', 'to_schedule', 'validate'):
        signature = str(inspect.signature(getattr(PlanningProblem, name), eval_str=True))
        signature = signature.replace('typing.', '').replace('eos.base.models.', '')
        # 实现返回 tuple；源码的宽泛注解在说明中具体化。
        if name == 'candidates':
            signature = '(self) -> Tuple[Candidate, ...]'
        lines.append('    def ' + name + signature + ': ...')
    lines.extend(['```', '【输出字典类型】',
                  'selected_candidate_ids: list[int]；start_times_s: dict[int, float]。',
                  '格式示例（编号和时间仅为说明，不能照抄为真实排程）：',
                  '{"selected_candidate_ids": [12, 35], "start_times_s": {12: 120.0, 35: 480.0}}'])
    return '\n'.join(lines)


def _range(values):
    values = list(values)
    return [min(values), max(values)] if values else '未提供'


def training_scene_summary(problem):
    """只从传入的训练实例读取实际数据，不推测缺失参数。"""
    instance = problem.snapshot
    config = instance.environment_config or {}
    resources = bool(config.get('enable_energy_constraints') or config.get('enable_storage_constraints'))
    summary = {
        '实例': instance.instance_id,
        '场景': config.get('scenario', config.get('profile', '未提供')),
        '随机种子': instance.seed,
        '任务数': len(instance.tasks), '卫星数': len(instance.satellites),
        '轨道面数': config.get('num_planes', '未提供'),
        '规划时域_秒': instance.horizon_s, '候选窗口数': len(instance.candidates),
        '有窗口的任务数': len({c.task_id for c in instance.candidates}),
        '任务分布': config.get('task_distribution', '未提供'),
        '实际纬度范围_度': _range(t.latitude_deg for t in instance.tasks),
        '实际经度范围_度': _range(t.longitude_deg for t in instance.tasks),
        '实际观测时长范围_秒': _range(t.duration_s for t in instance.tasks),
        '实际任务收益范围': _range(t.profit for t in instance.tasks),
        '实际访问次数上限范围': _range(task_visit_limit(instance, t) for t in instance.tasks),
        '准备时间_秒': instance.preparation_s,
        '转换模型': config.get('transition_model', '准备时间加可用指向角差/机动速率'),
        '机动速率_度每秒': config.get('transition_rate_deg_s', '未提供'),
        '最大离轴角_度': instance.max_off_nadir_deg,
        '最小仰角_度': instance.min_elevation_deg,
        'Energy constraints enabled': bool(config.get('enable_energy_constraints')),
        'Storage constraints enabled': bool(config.get('enable_storage_constraints')),
        '能力约束启用': bool(config.get('enable_capability_constraints', False)),
        'Forbidden windows enabled': bool(config.get('enable_forbidden_windows')),
        'Quality constraints enabled': bool(config.get('enable_quality_constraints')),
        'Time-dependent profit enabled': bool(config.get('enable_time_dependent_profit')),
        '卫星参数': [asdict(satellite) for satellite in instance.satellites],
        '输入数据片段': {
            '说明': '仅展示首个任务和窗口的结构，算法运行时可读取完整实例。',
            'task': asdict(instance.tasks[0]) if instance.tasks else None,
            'candidate': asdict(instance.candidates[0]) if instance.candidates else None,
        },
    }
    if resources:
        summary['资源配置'] = {key: config.get(key, '未提供') for key in (
            'energy_model', 'resource_reset_per_orbit', 'maneuver_energy_wh_per_degree',
            'transition_energy_wh', 'observation_energy_wh_per_s', 'observation_storage_mb_per_s')}
        summary['任务能耗范围_Wh'] = _range(t.energy_wh for t in instance.tasks if t.energy_wh is not None)
        summary['任务数据量范围_MB'] = _range(t.data_mb for t in instance.tasks if t.data_mb is not None)
    if config.get('enable_time_dependent_profit'):
        summary['Time-dependent profit parameters'] = {key: config.get(key, '未提供') for key in ('priority_decay_rate',)}
    if config.get('enable_forbidden_windows'):
        summary['Forbidden windows'] = instance.forbidden_windows
    return summary


def build_task_description(training_problems, online_time_limit_s):
    """组装共用问题定义和训练场景摘要，供实验入口传入 DesignTask。"""
    limit = online_time_limit_s if online_time_limit_s is not None else '未提供'
    return (PROBLEM_DESCRIPTION + '\n【训练场景摘要】\n'
            + json.dumps({'单份程序执行时限_秒': limit,
                          '训练实例': [training_scene_summary(p) for p in training_problems]},
                         ensure_ascii=False, indent=2))


COMPLETE_PROGRAM_RULES = (build_type_contract() + '\n' + _INTERFACE_RULES
                          + '\n【candidate_features 完整键名】\n' + '、'.join(FEATURE_NAMES))

