"""离线工作流测试共用的客户端与微型实例。"""
from dataclasses import replace
from eos.base.llm import LLMResponse
from eos.base.models import Candidate, Instance, Satellite, Task
from eos.environment.planning.problem import PlanningProblem

class FakeClient:
    def __init__(self, texts):
        self.texts = list(texts)
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        text = self.texts.pop(0)
        return LLMResponse(request, {"mock": True}, text, 0.001, {})


def tiny_problem(instance_id="model-tiny", seed=1, profit=8.0):
    instance = Instance(
        instance_id, "tiny", seed, "test", 100.0, 1.0, 6378137.0,
        3.986004418e14, 7.292115e-5, 0.0, 5.0, 30.0, 0.0,
        [Satellite("S1", 7000000.0, 0.0, 0.0, 0.0)],
        [Task("T1", 0.0, 0.0, 0.0, 100.0, 10.0, profit, "S1", 0.0)],
        [Candidate(1, "S1", "T1", "W1", 0.0, 20.0, 10.0, 90.0, 0.0)],
    )
    return PlanningProblem(instance)


def representative_instance():
    """构造资源量纲明确的 300 任务、3 卫星测试实例，不读取历史数据。"""
    base = tiny_problem().snapshot
    satellites = [replace(base.satellites[0], satellite_id='S%d' % i,
                          energy_capacity_wh=100.0, storage_capacity_mb=2000.0) for i in range(1, 4)]
    tasks = [replace(base.tasks[0], task_id='T%d' % i, anchor_satellite_id='S%d' % (i % 3 + 1),
                     energy_wh=1.0, data_mb=20.0) for i in range(300)]
    candidates = [replace(base.candidates[0], candidate_id=i + 1, task_id=t.task_id,
                          satellite_id=t.anchor_satellite_id, window_id='W%d' % i) for i, t in enumerate(tasks)]
    return replace(base, instance_id='synthetic-300-3', satellites=satellites, tasks=tasks,
                   candidates=candidates, environment_config={'enable_energy_constraints': True,
                   'enable_storage_constraints': True, 'resource_reset_per_orbit': True})


