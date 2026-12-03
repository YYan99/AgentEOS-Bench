"""Independent random proposals with bounded in-flight work and ordered commits."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import asdict
import hashlib
from pathlib import Path
import time

from eos.base.context import BudgetExceeded, WorkflowResult
from .candidates import _ScoredCandidate

from .parallel_evaluation import (
    _read, _write, _source, _transient, _evaluate_jobs, _result,
    _instance_event, _snapshot_jobs,
)


def design(workflow, task, context):
    state = context.checkpoint_state.get(workflow.state_key)
    if state and state.get('scheduler_version') != 1:
        raise ValueError('RandSample checkpoint version is incompatible; use a new run directory')
    state = state or {'scheduler_version': 1, 'candidates': [], 'jobs': [],
                      'completed': 0, 'validation': {}}
    candidates = []
    for saved in state['candidates']:
        item = dict(saved)
        artifact = _read(Path(context.output_dir) / 'artifacts' / (item['artifact_id'] + '.json'))
        item['per_instance'] = artifact['metadata'].get('per_instance', [])
        candidates.append(_ScoredCandidate(**item))
    jobs = state['jobs']
    root = Path(context.output_dir) / 'proposals'
    root.mkdir(exist_ok=True)
    prompt = workflow._prompt(task, 0, [])
    prompt_hash = hashlib.sha256(prompt.encode('utf-8')).hexdigest()

    def save():
        state['jobs'] = _snapshot_jobs(jobs)
        state['candidates'] = [{k: v for k, v in asdict(c).items() if k != 'per_instance'} for c in candidates]
        context.checkpoint(workflow.state_key, state)

    def accept_response(job, response):
        _write(job['source_path'], {'source': _source(workflow, response), 'response': response})
        job['status'] = 'evaluating'

    for job in jobs:
        if job['status'] == 'sampling':
            path = Path(context.output_dir) / 'requests' / ('%04d.json' % job['call_id'])
            record = _read(path) if path.exists() else {}
            if 'response' in record:
                accept_response(job, record['response'])
            else:
                job['status'] = 'ready' if job['attempt'] < 3 else 'failed'
                job['error'] = record.get('error', 'The interrupted request outcome is unknown')
    save()

    def commit(job):
        if job['status'] == 'failed':
            context._record_event({'type': 'sample_failed', 'workflow': workflow.name,
                'proposal_id': job['id'], 'generation': job['generation'], 'error': job.get('error', ''), 'at': time.time()})
            return
        reward, rate, rows, error = _result(job)
        if not error and rate < 1:
            error = '; '.join(row['error'] for row in rows if not row['valid']) or 'Instance validation failed'
        source = _read(job['source_path'])['source']
        digest = hashlib.sha256(source.encode('utf-8')).hexdigest()
        metrics = dict(mean_reward=reward, legality_rate=rate, per_instance=rows, error=error)
        context.record_evaluation(dict(workflow=workflow.name, split='train',
            generation=job['generation'], candidate_sha256=digest, valid=rate == 1 and not error, **metrics), reserved=True)
        existing = next((c for c in candidates if c.source_sha256 == digest), None)
        if existing is None:
            inputs, outputs = workflow._artifact_schema()
            artifact = context.save_artifact(workflow.artifact_kind, source, entrypoint='solve',
                status='evaluated' if rate == 1 and not error else 'invalid',
                input_schema=inputs, output_schema=outputs,
                metadata=dict(workflow=workflow.name, implementation_version='research_v2',
                    runtime=workflow._runtime_metadata(context), generation=job['generation'],
                    prompt_sha256=prompt_hash, call_id=job['call_id'], proposal_id=job['id'], **metrics))
            existing = _ScoredCandidate(source=source, source_sha256=digest,
                generation=job['generation'], artifact_id=artifact.artifact_id, **metrics)
            candidates.append(existing)
            reason = 'evaluated'
        else:
            reason = 'duplicate_source'
        context._record_event({'type': 'candidate_registration', 'workflow': workflow.name,
            'proposal_id': job['id'], 'generation': job['generation'], 'call': job['call_id'],
            'artifact_id': existing.artifact_id, 'score': reward, 'reason': reason, 'at': time.time()})

    futures, programs = {}, {}
    with ThreadPoolExecutor(max_workers=workflow.num_samplers) as samplers, \
            ThreadPoolExecutor(max_workers=workflow.num_instance_workers) as evaluators:
        while True:
            # Reserve one training evaluation per in-flight proposal and one call per unsent proposal.
            slots = min(workflow.max_inflight_candidates - len(jobs), context.budget.max_llm_calls - context.calls - sum((j['status'] == 'ready' for j in jobs)), context.budget.max_llm_calls - context.calls)
            changed = False
            for _ in range(max(0, int(slots))):
                if context.elapsed_s >= context.budget.max_design_time_s:
                    break
                try:
                    generation = context.begin_generation(workflow.name)
                except BudgetExceeded:
                    break
                directory = root / ('sample-%06d' % generation)
                directory.mkdir(exist_ok=True)
                changed = True
                jobs.append(dict(id='sample-%06d' % generation, generation=generation,
                    directory=str(directory), source_path=str(directory / 'source.json'),
                    status='ready', rows={}, attempt=0))
            if changed:
                save()
            free = workflow.num_samplers - sum(entry[0] == 'sample' for entry in futures.values())
            for job in jobs:
                if free <= 0:
                    break
                if job['status'] != 'ready' or time.time() < job.get('retry_at', 0):
                    continue
                try:
                    prepared = context.prepare_request(stage=workflow.name, prompt=prompt,
                        system_prompt=workflow.system_prompt, timeout_s=workflow.request_timeout_s)
                except BudgetExceeded:
                    break
                job.update(status='sampling', call_id=prepared['index'], attempt=job['attempt'] + 1)
                # Persist the call reservation and job identity before sending the request.
                save()
                futures[samplers.submit(context.client.complete, prepared['request'])] = ('sample', job, prepared)
                free -= 1
            changed = _evaluate_jobs(workflow, task, context, jobs, evaluators, futures, programs, 'train')
            while jobs and jobs[0]['status'] in ('evaluated', 'failed'):
                job = jobs[0]
                commit(job)
                changed = True
                jobs.pop(0)
                programs.pop(job['id'], None)
                state['completed'] += 1
            if changed:
                save()
            if not futures:
                can_sample = context.calls < context.budget.max_llm_calls and context.elapsed_s < context.budget.max_design_time_s
                if jobs and can_sample and any(j['status'] == 'ready' for j in jobs):
                    time.sleep(0.05)
                    continue
                if not jobs and can_sample and (context.calls < context.budget.max_llm_calls):
                    continue
                break
            done, _ = wait(futures, timeout=0.5, return_when=FIRST_COMPLETED)
            if not done:
                continue
            with context.checkpoint_transaction():
                for future in done:
                    kind, job, *extra = futures.pop(future)
                    if kind == 'sample':
                        prepared = extra[0]
                        try:
                            response = future.result()
                        except Exception as exc:
                            context.finish_request(prepared, error=exc)
                            retry = _transient(exc) and job['attempt'] < 3
                            job.update(status='ready' if retry else 'failed', error=str(exc),
                                retry_at=time.time() + min(2 ** job['attempt'], 8))
                            if retry:
                                context._record_event({'type': 'llm_retry', 'workflow': workflow.name,
                                    'proposal_id': job['id'], 'call': job['call_id'], 'attempt': job['attempt']})
                        else:
                            context.finish_request(prepared, response=response)
                            accept_response(job, response.text)
                    else:
                        index, path = extra
                        row = future.result()
                        job['running'].discard((job['id'], index))
                        if row is not None:
                            _write(path, row)
                            job['rows'][str(index)] = path
                            _instance_event(workflow, context, job, row)
                save()

        training_elapsed_s = context.elapsed_s
        context._record_event({'type': 'training_finished', 'elapsed_s': training_elapsed_s,
            'completed_generations': state['completed'], 'at': time.time()})
        validation_started = time.perf_counter()
        ranked = workflow._rank_candidates(candidates)
        if not ranked:
            return WorkflowResult(workflow.name, status='invalid', metadata=dict(
                candidate_count=0, completed_generations=state['completed'], best=None))
        best = ranked[0]
        validation = state['validation'].get(best.source_sha256)
        if task.validation_problems and validation is None and not jobs:
            if context.elapsed_s < context.budget.max_design_time_s:
                directory = Path(context.output_dir) / 'validation' / best.source_sha256
                directory.mkdir(parents=True, exist_ok=True)
                _write(directory / 'source.json', {'source': best.source})
                job = dict(id='validation-' + best.source_sha256, status='evaluating', rows={},
                    directory=str(directory), source_path=str(directory / 'source.json'))
                _evaluate_jobs(workflow, task, context, [job], evaluators, futures, programs, 'validation')
                while futures:
                    done, _ = wait(futures, return_when=FIRST_COMPLETED)
                    for future in done:
                        _, _, index, path = futures.pop(future)
                        row = future.result()
                        job['running'].discard((job['id'], index))
                        if row is not None:
                            _write(path, row)
                            job['rows'][str(index)] = path
                            _instance_event(workflow, context, job, row)
                _evaluate_jobs(workflow, task, context, [job], evaluators, futures, programs, 'validation')
                if job['status'] == 'evaluated':
                    reward, rate, rows, error = _result(job)
                    validation = dict(mean_reward=reward, legality_rate=rate, per_instance=rows, error=error)
                    with context.checkpoint_transaction():
                        context.record_evaluation(dict(workflow=workflow.name, split='validation',
                            candidate_sha256=best.source_sha256, **validation), reserved=True)
                        state['validation'][best.source_sha256] = validation
                        save()
        if task.validation_problems and validation is None:
            validation = {'status': 'budget_exhausted' if not jobs else 'pending_training'}
    complete = not jobs and context.calls >= context.budget.max_llm_calls
    valid = best.legality_rate == 1 and not best.error
    status = ('complete' if complete else 'budget_exhausted') if valid else 'invalid'
    inputs, outputs = workflow._artifact_schema()
    metadata = _read(Path(context.output_dir) / 'artifacts' / (best.artifact_id + '.json'))['metadata']
    metadata.update(selected_as_best=True, validation=validation)
    artifact = context.save_artifact(workflow.artifact_kind, best.source, entrypoint='solve',
        status='best' if valid else 'best_invalid', input_schema=inputs, output_schema=outputs,
        metadata=metadata)
    save()
    return WorkflowResult(workflow.name, artifacts=(artifact,), status=status, metadata=dict(
        status=status, configured_budget_completed=complete, candidate_count=len(candidates),
        completed_generations=state['completed'], started_generations=context.generations,
        training_elapsed_s=training_elapsed_s, validation_elapsed_s=time.perf_counter() - validation_started,
        termination_reason='configured_budget_completed' if complete else 'configured_budget_exhausted',
        training_instance_count=len(task.training_problems), validation=validation,
        best=dict(artifact_id=artifact.artifact_id, source_sha256=best.source_sha256,
            mean_reward=best.mean_reward, legality_rate=best.legality_rate, generation=best.generation,
            per_instance=best.per_instance),
        instance_execution_counts={split: sum(e.get('type') == 'instance_execution' and e.get('split') == split
            for e in context.events) for split in ('train', 'validation')}))
