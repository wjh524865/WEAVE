"""Verified affinity references with optional low-copy selection."""
from time import perf_counter
import numpy as np

from weave.migrator.affinity_reference import build_reference, copy_path, score
from weave.migrator.stages import PoolRetentionModel
from weave.migrator.pool_layout import embed_pool_assignment


def plan_affinity(
    problem,
    *,
    progress_callback=None,
):
    """Use one shared algorithm online and in frozen-snapshot audits."""
    started = perf_counter()
    config = problem.config
    diagnostic = {
        'candidate_segments': int(problem.movable.sum()),
        'candidate_host_share': float(problem.host[problem.movable].sum() / max(problem.host.sum(), 1)),
        'certified_host_share': float(problem.host[problem.certified].sum() / max(problem.host.sum(), 1)),
        'reference': None, 'subset': None,
        'score_constraint_mode': 'reference_total_affinity',
        'affinity_retention': config.affinity_retention,
        'selection_mode': 'minimum_copy',
    }

    def report(stage, **values):
        if progress_callback is not None:
            progress_callback({'stage': stage, **values})

    report('component_affinity_reference_started')
    try:
        reference, batches, path, reference_diag = build_reference(
            problem, config.reference_time_limit_seconds,
            config.reference_lp_time_limit_seconds,
            relative_gap=config.reference_relative_gap, progress_callback=progress_callback)
        valid, _, reasons = problem.validate(reference, ())
        if not valid or not path['complete']:
            raise ValueError('reference failed terminal/path validation: ' + ','.join(reasons))
    except (RuntimeError, ValueError) as exc:
        diagnostic.update(stop='reference_not_verified', error=str(exc), planner_seconds=perf_counter()-started)
        report('component_affinity_reference_failed', error=str(exc))
        return problem.origin.copy(), [], diagnostic, None
    return retain_reference(problem, reference, reference_diagnostic=reference_diag,
        reference_elapsed_seconds=perf_counter()-started, progress_callback=progress_callback)


def retention_score_floor(reference_score, eta):
    """Retain eta times the total reference affinity, including neutral residents."""
    if not np.isfinite(reference_score) or reference_score < 0:
        raise ValueError("reference score must be finite and nonnegative")
    if not np.isfinite(eta) or not 0 < eta <= 1:
        raise ValueError("affinity retention must be in (0, 1]")
    return eta * reference_score


def retain_reference(problem, reference, *, reference_diagnostic=None,
                     reference_elapsed_seconds=0.,
                     progress_callback=None):
    """Select low-copy actions from a checked reference, reusing all hard gates.

    The required affinity is a fraction of the complete reference score.
    """
    started=perf_counter()-reference_elapsed_seconds
    config=problem.config
    diagnostic={
        'candidate_segments':int(problem.movable.sum()),
        'candidate_host_share':float(problem.host[problem.movable].sum()/max(problem.host.sum(),1)),
        'certified_host_share':float(problem.host[problem.certified].sum()/max(problem.host.sum(),1)),
        'score_constraint_mode':'reference_total_affinity',
        'affinity_retention':config.affinity_retention,
        'reference':reference_diagnostic,'subset':None}
    def report(stage,**values):
        if progress_callback is not None:progress_callback({'stage':stage,**values})
    reference_diag=reference_diagnostic or {}
    diagnostic['reference'] = reference_diag
    reference_score = score(problem, reference)
    required = retention_score_floor(reference_score, config.affinity_retention)
    diagnostic.update(reference_score_pages=reference_score, required_score_pages=required)
    report('component_affinity_reference_completed', seconds=reference_diag.get('total_seconds',reference_elapsed_seconds),
           score_pages=reference_score, required_score_pages=required)
    origin_score = score(problem, problem.origin)
    if problem.validate(problem.origin, ())[0] and origin_score + 1e-8 >= required:
        diagnostic.update(stop='verified_total_affinity_plan', planner_seconds=perf_counter()-started,
            score_pages=origin_score,origin_score_pages=origin_score,retained_reference_score=origin_score/reference_score if reference_score else None,
            path=copy_path(problem,problem.origin,config.path_time_limit_seconds)[1],subset_accepted=True,
            subset={'solver_status':'zero_copy_origin_feasible','copy_lower_bound_pages':0.,'mip_gap':0.,'solver_seconds':0.})
        return problem.origin.copy(), [], diagnostic, reference
    tick=perf_counter();optimization_deadline=tick+config.subset_time_limit_seconds
    reference_credit=max(0.,config.reference_time_limit_seconds-(tick-started))
    # Unspent reference time is available to obtain the first executable plan.
    # Once one exists, further copy minimization uses only the normal slice.
    deadline=optimization_deadline+reference_credit
    model=PoolRetentionModel(problem,required)
    diagnostic['subset_compile_seconds']=model.diagnostic['compile_seconds']
    # Acquisition of the primary LP is part of obtaining the first plan too.
    # Preserve construction time, but do not discard the reference credit at
    # the first 20-second solver slice as the old caller did.
    remaining=max(0.,deadline-perf_counter())
    construction_reserve=min(config.subset_time_limit_seconds,remaining*.5)
    lp_deadline=deadline-construction_reserve
    report('component_pool_retention_started',variables=len(model.cost),
           nominal_seconds=config.subset_time_limit_seconds,reference_credit_seconds=reference_credit,
           primary_lp_budget_seconds=max(0.,lp_deadline-perf_counter()),construction_reserve_seconds=construction_reserve)
    relaxed=model.relaxation(lp_deadline,feasible_mapping=reference,progress_callback=progress_callback)
    sub=model.diagnostic;sub['layouts']=[];diagnostic['subset']=sub
    sub.update(nominal_seconds=config.subset_time_limit_seconds,reference_credit_seconds=reference_credit,
               first_plan_budget_seconds=config.subset_time_limit_seconds+reference_credit)
    chosen=None;chosen_cost=float('inf');chosen_batches=[];chosen_path=None
    if relaxed.success:
        primary=relaxed
        relaxed=model.interior_seed(primary,min(deadline,perf_counter()+config.solver_time_limit_seconds))
        report('component_pool_packing_seed_completed',**sub['packing_seeds'][-1])
        reference_copy=int(problem.live[reference!=problem.origin].sum())
        sub['packing_feedback']=[]
        while perf_counter()<deadline:
            failures=[]
            for width in (0,4,16,48):
                if perf_counter()>=deadline:break
                pool_decision,rec=model.recover(relaxed,width,min(deadline,perf_counter()+min(8,config.subset_time_limit_seconds*.15)))
                if pool_decision is None:continue
                report('component_pool_integer_completed',width=width,copy_pages=rec['pool_copy_pages'])
                # A failed packing must leave time for pool-level feedback,
                # rather than consume the entire remaining construction bank.
                layout_deadline=min(deadline,perf_counter()+min(config.solver_time_limit_seconds,
                    config.subset_time_limit_seconds*.5))
                try:
                    candidate,layout=embed_pool_assignment(problem,*pool_decision,layout_deadline)
                except (RuntimeError,ValueError) as exc:
                    layout={'width':width,'terminal_valid':False,'error':str(exc)}
                    sub['layouts'].append(layout);failures.append(layout)
                    report('component_pool_layout_rejected',**layout)
                    break
                layout['width']=width;sub['layouts'].append(layout)
                if candidate is None:
                    failures.append(layout)
                    report('component_pool_layout_rejected',width=width,seconds=layout.get('seconds'),
                           reasons=layout.get('rejection_reasons'),blocked_pools=layout.get('blocked_pools'))
                    # Spend the observed recourse cost on better pool supply,
                    # instead of enlarging an unproductive SSD integer kernel.
                    break
                valid,_,reasons=problem.validate(candidate,())
                if not valid or score(problem,candidate)+1e-6*model.hs<required:
                    layout['rejection_reasons']=reasons+['total_affinity_requirement'];continue
                try:
                    cb,cp,path_seconds=copy_path(problem,candidate,config.path_time_limit_seconds)
                    layout['path_seconds']=path_seconds
                except (RuntimeError,ValueError) as exc:
                    layout['path_error']=str(exc);continue
                cost=int(problem.live[candidate!=problem.origin].sum())
                if cost>reference_copy:
                    layout['rejection_reasons']=['copy_exceeds_reference'];continue
                if cost<chosen_cost:
                    chosen,chosen_cost,chosen_batches,chosen_path=candidate,cost,cb,cp
                    deadline=min(deadline,optimization_deadline)
                bound=sub.get('copy_lower_bound_pages')
                if bound is not None and (chosen_cost-bound)/max(chosen_cost,1)<=config.subset_relative_mip_gap:break
            if chosen is not None or perf_counter()>=deadline:break
            last=sub['packing_seeds'][-1]['search_copy_cap_pages']
            blocked=sorted({pool for failure in failures for pool in failure.get('blocked_pools',[])})
            if not blocked:blocked=list(range(problem.role_count+1))
            observed=min([f['actual_copy_pages'] for f in failures if 'actual_copy_pages' in f],default=0)
            packet=0
            for pool in blocked:
                rows=problem.movable & ((problem.coverage[:,pool]>=problem.minimum_compatibility) if pool<problem.role_count else True)
                if rows.any():packet+=int(problem.live[rows].max())*int(problem.pool_sizes[pool])
            cap=min(reference_copy,max(last+max(packet,1),observed))
            if cap<=last+1:break
            feedback={'blocked_pools':blocked,'search_copy_cap_pages':cap,'observed_partial_copy_pages':observed,
                'packet_copy_increment_pages':packet,
                'not_a_feasible_incumbent_or_resource_constraint':True}
            sub['packing_feedback'].append(feedback);report('component_pool_packing_feedback',**feedback)
            relaxed=model.interior_seed(primary,min(deadline,perf_counter()+config.solver_time_limit_seconds),
                search_copy_cap_pages=cap,packing_pools=blocked)
            report('component_pool_packing_seed_completed',**sub['packing_seeds'][-1])
            if 'room_per_SSD_fraction' not in sub['packing_seeds'][-1]:continue
    sub['solver_seconds']=perf_counter()-tick
    if chosen is None:
        failure_stage='pool_embedding' if relaxed.success else 'pool_relaxation'
        diagnostic.update(stop='pool_embedding_not_verified' if relaxed.success else 'pool_lp_not_verified',
            failure_stage=failure_stage,planner_seconds=perf_counter()-started,
            origin_score_pages=origin_score,subset_accepted=False)
        report('component_pool_retention_failed',seconds=sub['solver_seconds'],failure_stage=failure_stage,
            lp_status=sub.get('lp_status'),lp_status_code=sub.get('lp_status_code'),
            reference_lp_witness_verified=sub.get('reference_witness',{}).get('verified',False),
            remaining_seconds=max(0.,deadline-perf_counter()))
        # A benchmark is not permission to copy its entire layout after a
        # bounded low-copy recovery failed. The adapter keeps formation pending.
        return problem.origin.copy(),[],diagnostic,None
    realized=score(problem,chosen);bound=sub.get('copy_lower_bound_pages')
    sub['mip_gap']=max(0,(chosen_cost-bound)/max(chosen_cost,1)) if bound is not None else None
    diagnostic.update(stop='verified_total_affinity_plan',planner_seconds=perf_counter()-started,
        score_pages=realized,origin_score_pages=origin_score,retained_reference_score=realized/reference_score if reference_score else None,
        path=chosen_path,subset_accepted=True)
    report('component_pool_retention_completed',seconds=sub['solver_seconds'],copy_pages=chosen_cost,
        score_pages=realized,copy_lower_bound_pages=bound)
    return chosen,chosen_batches,diagnostic,reference
