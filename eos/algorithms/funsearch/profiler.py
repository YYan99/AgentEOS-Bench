"""FunSearch 的样本记录、数据库快照和续跑恢复。"""
from __future__ import annotations

import copy
import json
import os
import re
from threading import Lock
from typing import Optional

from eos.adapters.llm4ad.code import TextFunctionProgramConverter as tfpc, Function
from eos.adapters.llm4ad.profiler import ProfilerBase
from .programs_database import ProgramsDatabase


class FunSearchProfiler(ProfilerBase):

    def __init__(self,
                 log_dir: Optional[str] = None,
                 *,
                 initial_num_samples=0,
                 program_db_register_interval: int = 100,
                 log_style='complex',
                 create_random_path=True,
                 **kwargs):
        """记录 FunSearch 样本和岛数据库。

        log_dir 指定日志目录，initial_num_samples 指定起始样本序号，
        program_db_register_interval 指定数据库快照间隔，create_random_path 决定是否创建独立子目录。"""
        super().__init__(log_dir=log_dir,
                         initial_num_samples=initial_num_samples,
                         log_style=log_style,
                         create_random_path=create_random_path,
                         **kwargs)
        self._prog_db_order = 0
        if log_dir:
            self._prog_db_path = os.path.join(self._log_dir, 'prog_db')
            os.makedirs(self._prog_db_path, exist_ok=True)
        self._intv = program_db_register_interval
        self._db_lock = Lock()

    def register_program_db(self, program_db: ProgramsDatabase):
        """按岛和得分簇保存程序数据库，每个簇记录得分和函数源码。"""
        try:
            if (self._num_samples == 0 or
                    self._num_samples % self._intv != 0):
                return
            self._db_lock.acquire()
            self._prog_db_order += 1
            isld_list = []
            for island in program_db.islands:
                clus_list = []
                for k, v in island.clusters.items():
                    funcs = [str(f) for f in v.programs]
                    func_dic = {'score': k, 'functions': funcs}
                    clus_list.append(func_dic)
                isld_list.append(clus_list)

            path = os.path.join(self._prog_db_path, f'db_{self._prog_db_order}.json')
            with open(path, 'w') as f:
                json.dump(isld_list, f)
        finally:
            if self._db_lock.locked():
                self._db_lock.release()


def _get_latest_db_json(log_path: str):
    path = os.path.join(log_path, 'prog_db')
    orders = []
    for p in os.listdir(path):
        order = int(p.split('.')[0].split('_')[1])
        orders.append(order)
    max_o = max(orders)
    return os.path.join(path, f'db_{max_o}.json'), max_o


def _get_all_samples_and_scores(path, get_algorithm=False):
    file_dir = os.path.join(path, 'samples')
    # get all file directories
    all_files = os.listdir(file_dir)
    # filer `samples_*.json` files and ignore `samples_best.json`
    sample_files = [f for f in all_files if f.startswith('samples_') and f != 'samples_best.json']

    def extract_number(filename):
        # match the first number of the filename
        match = re.search(r'samples_(\d+)~', filename)
        if match:
            return int(match.group(1))
        return 0

    sorted_files = sorted(sample_files, key=extract_number)

    all_func = []
    all_score = []
    all_algorithm = []
    max_o = 0  # the max sample orders

    for file in sorted_files:
        file_path = os.path.join(file_dir, file)
        with open(file_path, 'r', encoding='utf-8') as f:
            samples = json.load(f)
            for sample in samples:
                func = sample['function']
                acc = sample['score'] if sample['score'] is not None else float('-inf')
                all_func.append(func)
                all_score.append(acc)
                all_algorithm.append(sample.get('algorithm', ''))
                max_o = sample['sample_order']

    if get_algorithm:
        return all_func, all_score, max_o, all_algorithm
    return all_func, all_score, max_o


def _resume_db(log_path: str, db_config, template, func_to_evol) -> ProgramsDatabase:
    # ======================================================================================================================
    # [
    #     [{'score': -300, 'functions': [xxx, xxx, xxx, ...]}, {'score': -200, 'functions': [xxx, xxx, xxx, ...]}, {...}],
    #     [{...}, {...}],
    # ]
    # ======================================================================================================================
    path, db_max_o = _get_latest_db_json(log_path)
    print(f'RESUME FunSearch: ProgramDB order: {db_max_o}.', flush=True)
    with open(path, 'r') as f:
        data = json.load(f)
    db = ProgramsDatabase(db_config, template, func_to_evol)
    for isld_id, island in enumerate(data):
        for cluster in island:
            score = cluster['score']
            funcs = cluster['functions']
            funcs = [tfpc.text_to_function(f) for f in funcs]
            for f in funcs:
                db.register_function(f, isld_id, score)
    return db


def _resume_text2func(f, s, template_func: Function):
    temp = copy.deepcopy(template_func)
    f = tfpc.text_to_function(f)
    if f is None:
        temp.body = '    pass'
        temp.score = None
        return temp
    else:
        f.score = s
        return f


def _resume_pf(log_path: str, pf: FunSearchProfiler, template_func: Function):
    from tqdm.auto import tqdm
    _, db_max_order = _get_latest_db_json(log_path)
    funcs, scores, sample_max_order = _get_all_samples_and_scores(log_path)
    print(f'RESUME FunSearch: Sample order: {sample_max_order}.', flush=True)
    pf._prog_db_order = db_max_order
    # pf.__class__._num_samples = sample_max_order
    for i in tqdm(range(len(funcs)), desc='Resume FunSearch Profiler'):  # noqa
        f, s = funcs[i], scores[i]  # noqa
        f = _resume_text2func(f, s, template_func)
        pf.register_function(f, resume_mode=True)


def resume_funsearch(fs):
    fs._resume_mode = True
    pf = fs._profiler  # noqa
    log_path = pf._log_dir  # noqa
    # resume program database
    template = tfpc.text_to_program(fs._template_program_str)  # noqa
    template_func = fs._function_to_evolve
    config = fs.db_config  # noqa
    func_to_evol = fs._function_to_evolve_name  # noqa
    db = _resume_db(log_path, config, template, func_to_evol)
    fs._database = db
    # resume profiler
    _resume_pf(log_path, pf, template_func)
    # resume funsearch
    _, _, sample_max_order = _get_all_samples_and_scores(log_path)
    fs._tot_sample_nums = sample_max_order
