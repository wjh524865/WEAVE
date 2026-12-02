"""High-affinity whole-Segment references with joint SSD resource recovery."""
from time import perf_counter
import numpy as np
from weave.migrator.waves import plan_copy_waves, validate_copy_waves
from weave.migrator.model import PlanningTimeExpired
from weave.migrator.reference import assign_pool_members, repair_live_balance


_MAX_DIVERSIFIED_SEED_LIVE_TOLERANCE = .05


def score(problem, mapping):
    coverage = problem.scoring_coverage
    return float(np.dot(problem.host, coverage[np.arange(len(mapping)), problem.pools[mapping]]))


def copy_path(problem, target, seconds=30):
    started=perf_counter(); diagnostics=[]
    batches, delayed=plan_copy_waves(origin=problem.origin,target=target,live=problem.live,
        planned=problem.planned,execution=problem.execution,peak_fraction=problem.config.copy_peak_fraction,
        deadline=started+seconds,diagnostics=diagnostics,solver_time_limit_seconds=min(seconds,20,problem.config.solver_time_limit_seconds))
    if delayed:raise RuntimeError(f"copy_path_blocked: {len(delayed)}")
    result=validate_copy_waves(batches=batches,origin=problem.origin,target=target,live=problem.live,
        planned=problem.planned,execution=problem.execution,copy_peak_fraction=problem.config.copy_peak_fraction)
    assert result['complete']
    return batches,result,perf_counter()-started


def repair_spread(problem, target, deadline):
    """Within-pool swaps repair domain occupancy without changing G."""
    target=target.copy();vol=problem.volume_codes;D=problem.disk_count
    h=np.bincount(target,weights=problem.host,minlength=D);v=np.bincount(target,weights=problem.live,minlength=D)
    hl,hh,vl,vh=problem.resource_bands();counts=np.zeros((vol.max()+1,D),dtype=np.int64)
    np.add.at(counts,(vol,target),1);repairs=0
    while problem.spread(target)+1e-12<problem.config.minimum_domain_spread and perf_counter()<deadline:
        progress=False
        for pool in range(problem.role_count+1):
            disks=np.flatnonzero(problem.pools==pool)
            eligible=problem.movable.copy()
            if pool<problem.role_count:eligible &= problem.coverage[:,pool]>=problem.minimum_compatibility
            by_disk={int(d):np.flatnonzero(eligible&(target==d)) for d in disks}
            for volume in np.flatnonzero((counts[:,disks]>0).sum(axis=1)<np.minimum(counts[:,disks].sum(axis=1),len(disks))):
                for source in disks[counts[volume,disks]>1]:
                    rows=by_disk[int(source)];rows=rows[vol[rows]==volume]
                    for destination in disks[counts[volume,disks]==0]:
                        donors=by_disk[int(destination)]
                        if not len(rows) or not len(donors):continue
                        for row in rows[:16]:
                            # Test all donor resources vectorially; no all-pairs scan.
                            sh=h[source]-problem.host[row]+problem.host[donors];dh=h[destination]+problem.host[row]-problem.host[donors]
                            sv=v[source]-problem.live[row]+problem.live[donors];dv=v[destination]+problem.live[row]-problem.live[donors]
                            other=vol[donors]
                            gain=1+(counts[other,source]==0)-(counts[other,destination]==1)
                            yes=(gain>0)&(sh>=hl[source])&(sh<=hh[source])&(dh>=hl[destination])&(dh<=hh[destination])&(sv>=vl[source])&(sv<=vh[source])&(dv>=vl[destination])&(dv<=vh[destination])
                            choices=np.flatnonzero(yes)
                            if not len(choices):continue
                            j=int(choices[np.argmin(problem.live[donors[choices]])]);donor=int(donors[j]);other=int(vol[donor])
                            target[row]=destination;target[donor]=source;h[source]=sh[j];h[destination]=dh[j];v[source]=sv[j];v[destination]=dv[j]
                            counts[volume,source]-=1;counts[volume,destination]+=1;counts[other,destination]-=1;counts[other,source]+=1
                            repairs+=2;progress=True;break
                        if progress:break
                    if progress:break
                if progress:break
            if progress:break
        if not progress:break
    return target,repairs


class SSDReferenceModel:
    """Sparse assignment LP; fixed background never becomes a variable.

    Every arc is an actual SSD destination, so a pool-feasible relaxation can
    no longer hide a per-device packing defect. Building/pricing is O(n D),
    rather than comparing pairs of Segments.
    """

    def __init__(
        self,
        problem,
        numeric_pool_margin=0.,
        *,
        active=None,
        fixed_mapping=None,
        lock_base_pool=False,
        constrained_disks=None,
    ):
        from weave.cluster.policies.migration.optimization_backend import coo_matrix
        self.problem=problem;self.active=np.flatnonzero(problem.movable) if active is None else np.asarray(active,dtype=int)
        self.base=problem.origin if fixed_mapping is None else np.asarray(fixed_mapping)
        if np.any(~problem.movable[self.active]):raise ValueError("fixed resident in resource neighborhood")
        n=len(self.active);D=problem.disk_count;P=problem.role_count+1
        self.hs=max(float(problem.host.sum()/D),1.);self.vs=max(float(problem.live.sum()/D),1.)
        cov=problem.scoring_coverage
        if lock_base_pool:
            # Pool supply has already made the only cross-role decision.  The
            # SSD embedding stage may rebalance a Segment within that chosen
            # pool, but must not silently undo the affinity/resource tradeoff
            # or recreate an N-by-D cross-pool assignment problem.
            chosen_pool=problem.pools[self.base[self.active]]
            allowed=problem.pools[None,:]==chosen_pool[:,None]
        else:
            allowed=cov[self.active[:,None],problem.pools[None,:]]>=problem.minimum_compatibility
            allowed[:,problem.pools==problem.role_count]=True
            # An incompatible current resident may stay only on its actual SSD.
            allowed[np.arange(n),problem.origin[self.active]]=True
        self.local,self.dest=np.nonzero(allowed);self.rows=self.active[self.local]
        j=np.arange(len(self.rows));pool=problem.pools[self.dest]
        self.eq=coo_matrix((np.ones(len(j)),(self.local,j)),shape=(n,len(j))).tocsr()
        self.resource=coo_matrix((np.r_[problem.host[self.rows]/self.hs,problem.live[self.rows]/self.vs,
                problem.host[self.rows]/self.hs,problem.live[self.rows]/self.vs],
            (np.r_[self.dest,D+self.dest,2*D+pool,2*D+P+pool],np.tile(j,4))),shape=(2*D+2*P,len(j))).tocsr()
        fixed=np.ones(len(problem.origin),bool);fixed[self.active]=False
        fh=np.bincount(self.base[fixed],weights=problem.host[fixed],minlength=D)
        fv=np.bincount(self.base[fixed],weights=problem.live[fixed],minlength=D)
        ph=np.bincount(problem.pools,weights=fh,minlength=P);pv=np.bincount(problem.pools,weights=fv,minlength=P)
        hl,hh,vl,vh=problem.resource_bands();pl,pu,ql,qu=problem.pool_bands()
        pl=pl+problem.pool_sizes*self.hs*numeric_pool_margin;pu=pu-problem.pool_sizes*self.hs*numeric_pool_margin
        ql=ql+problem.pool_sizes*self.vs*numeric_pool_margin;qu=qu-problem.pool_sizes*self.vs*numeric_pool_margin
        self.lower=np.r_[(hl-fh)/self.hs,(vl-fv)/self.vs,(pl-ph)/self.hs,(ql-pv)/self.vs]
        self.upper=np.r_[(hh-fh)/self.hs,(vh-fv)/self.vs,(pu-ph)/self.hs,(qu-pv)/self.vs]
        implied=(np.all(pl<=np.bincount(problem.pools,weights=hl,minlength=P)+1e-6)
            and np.all(pu>=np.bincount(problem.pools,weights=hh,minlength=P)-1e-6)
            and np.all(ql<=np.bincount(problem.pools,weights=vl,minlength=P)+1e-6)
            and np.all(qu>=np.bincount(problem.pools,weights=vh,minlength=P)-1e-6))
        if implied:
            self.resource=self.resource[:2*D];self.lower=self.lower[:2*D];self.upper=self.upper[:2*D]
        if constrained_disks is not None:
            if not lock_base_pool:
                raise ValueError('partial SSD constraints require a locked base pool')
            disks=np.asarray(constrained_disks,dtype=np.int64)
            selected=np.r_[disks,D+disks]
            self.resource=self.resource[selected]
            self.lower=self.lower[selected]
            self.upper=self.upper[selected]
        self.benefit=problem.host[self.rows]*cov[self.rows,pool]/self.hs
        self.cost=problem.live[self.rows]/self.vs*(self.dest!=problem.origin[self.rows])
        self.fixed_g=float(np.sum(problem.host[fixed]*cov[np.flatnonzero(fixed),problem.pools[self.base[fixed]]]))

    def relaxation(self, seconds, deadline):
        from weave.cluster.policies.migration.optimization_backend import linprog, vstack
        tick=perf_counter();n=len(self.active)
        ub=vstack((self.resource,-self.resource),format='csr');rhs=np.r_[self.upper,-self.lower]
        primary=linprog(-self.benefit,A_ub=ub,b_ub=rhs,A_eq=self.eq,b_eq=np.ones(n),bounds=(0,1),
            method='highs-ipm',options={'time_limit':min(seconds,max(.001,deadline-perf_counter()),self.problem.config.solver_time_limit_seconds)})
        diag={'segments':n,'arcs':len(self.rows),'matrix_nonzeros':self.resource.nnz+self.eq.nnz,
            'lp_status':primary.message,'lp_seconds':perf_counter()-tick,'formulation':'joint_SSD_G_neighborhood'}
        if not primary.success:raise RuntimeError(f'joint SSD G relaxation failed: {diag}')
        diag['lp_g_upper_bound_pages']=self.fixed_g-float(primary.fun)*self.hs
        return primary,diag

    def integer_candidate(self, relaxed, width, deadline, minimum_g=None):
        from weave.cluster.policies.migration.optimization_backend import Bounds, LinearConstraint, milp, vstack
        from scipy.sparse import csr_matrix
        p=self.problem;n=len(self.active);j=np.arange(len(self.rows));x=relaxed.x
        maxima=np.zeros(n);np.maximum.at(maxima,self.local,x)
        choice=np.full(n,len(j));np.minimum.at(choice,self.local[x>=maxima[self.local]-1e-12],j[x>=maxima[self.local]-1e-12])
        rounded=np.zeros(len(j));rounded[choice]=1
        fractional=np.unique(self.local[(x>1e-7)&(x<1-1e-7)])
        free=np.zeros(n,bool);free[fractional]=True
        seed=self.base.copy();seed[self.active]=self.dest[choice]
        if width:
            reduced=np.abs(relaxed.lower.marginals+relaxed.upper.marginals).copy();reduced[choice]=np.inf
            starts=np.r_[0,np.flatnonzero(np.diff(self.local))+1]
            regret=np.minimum.reduceat(reduced,starts)
            for disk in range(p.disk_count):
                members=np.flatnonzero((seed[self.active]==disk)|(p.origin[self.active]==disk))
                for weights in (p.host[self.active[members]],p.live[self.active[members]]):
                    order=np.argsort(weights,kind='stable');free[members[order[:width]]]=True;free[members[order[-width:]]]=True
                free[members[np.argsort(regret[members],kind='stable')[:width]]]=True
        variable=free[self.local];columns=np.flatnonzero(variable);constant=rounded.copy();constant[variable]=0
        record={'width':width,'fractional_segments':len(fractional),'free_segments':int(free.sum()),'variables':len(columns)}
        if not len(columns):return seed,record
        values=self.resource@constant
        matrix=vstack((self.eq[free][:,columns],self.resource[:,columns]),format='csr')
        lower=np.r_[np.ones(int(free.sum())),self.lower-values];upper=np.r_[np.ones(int(free.sum())),self.upper-values]
        if minimum_g is not None:
            constant_g=self.fixed_g+float(self.benefit@constant)*self.hs
            matrix=vstack((matrix,csr_matrix(self.benefit[columns][None,:])),format='csr')
            lower=np.r_[lower,(minimum_g-constant_g)/self.hs-1e-9];upper=np.r_[upper,np.inf]
        left=deadline-perf_counter()
        if left<=0:return None,{**record,'status':'shared_budget_exhausted'}
        tick=perf_counter();solved=milp(-self.benefit[columns],integrality=np.ones(len(columns)),bounds=Bounds(0,1),
            constraints=LinearConstraint(matrix,lower,upper),options={'time_limit':min(45,left,p.config.solver_time_limit_seconds),'mip_rel_gap':1e-5})
        record.update(seconds=perf_counter()-tick,status=solved.message)
        if solved.x is None:return None,record
        yes=solved.x>=.5;v=matrix@yes
        if np.any(v<lower-1e-7) or np.any(v>upper+1e-7):return None,{**record,'integer_resource_check':False}
        chosen=constant>.5;chosen[columns]=yes
        if not np.allclose(self.eq@chosen,1,atol=1e-9,rtol=0):return None,record
        candidate=self.base.copy();candidate[self.rows[chosen]]=self.dest[chosen]
        return candidate,record


def repair_pool_embeddings(problem, seed, deadline, lp_seconds, numeric_pool_margin=0.):
    """Repair only role pools whose greedy per-SSD embedding is invalid.

    Cross-role affinity/resource tradeoffs are already fixed by pool supply.
    Each remaining subproblem therefore contains one pool's Segments and SSDs;
    legal pools are left untouched and cannot inflate the integer model.
    """
    def violation(values,lower,upper,scale):
        return (np.maximum(lower-values,0.)+np.maximum(values-upper,0.))/scale

    def candidates(rows):
        if len(rows)<=256:return rows
        selected=[]
        host=problem.host[rows];live=problem.live[rows]
        features=(host,live,host/np.maximum(live,1),live/np.maximum(host,1))
        for values in features:
            order=np.argsort(values,kind='stable')
            selected.extend(rows[order[:32]]);selected.extend(rows[order[-32:]])
        return np.unique(selected)

    def swap_repair(mapping,disks,limit=256):
        mapping=mapping.copy();swaps=0
        hs=max(float(problem.host.sum()/D),1.);vs=max(float(problem.live.sum()/D),1.)
        H=np.bincount(mapping,weights=problem.host,minlength=D).astype(np.int64)
        V=np.bincount(mapping,weights=problem.live,minlength=D).astype(np.int64)
        for _ in range(limit):
            current=float(np.sum(violation(H[disks],hl[disks],hh[disks],hs))
                          +np.sum(violation(V[disks],vl[disks],vh[disks],vs)))
            if current<=1e-12:return mapping,swaps,current
            best=None
            for left_pos,left in enumerate(disks):
                left_rows=candidates(np.flatnonzero(problem.movable&(mapping==left)))
                if not len(left_rows):continue
                for right in disks[left_pos+1:]:
                    right_rows=candidates(np.flatnonzero(problem.movable&(mapping==right)))
                    if not len(right_rows):continue
                    new_lh=H[left]-problem.host[left_rows,None]+problem.host[right_rows][None,:]
                    new_rh=H[right]-problem.host[right_rows][None,:]+problem.host[left_rows,None]
                    new_lv=V[left]-problem.live[left_rows,None]+problem.live[right_rows][None,:]
                    new_rv=V[right]-problem.live[right_rows][None,:]+problem.live[left_rows,None]
                    after=(violation(new_lh,hl[left],hh[left],hs)
                           +violation(new_rh,hl[right],hh[right],hs)
                           +violation(new_lv,vl[left],vh[left],vs)
                           +violation(new_rv,vl[right],vh[right],vs))
                    before=(violation(H[left],hl[left],hh[left],hs)
                            +violation(H[right],hl[right],hh[right],hs)
                            +violation(V[left],vl[left],vh[left],vs)
                            +violation(V[right],vl[right],vh[right],vs))
                    gain=before-after;flat=int(np.argmax(gain));value=float(gain.flat[flat])
                    if value<=1e-12:continue
                    i,j=np.unravel_index(flat,gain.shape)
                    choice=(value,int(left_rows[i]),int(right_rows[j]),int(left),int(right))
                    if best is None or choice[:3]>best[:3]:best=choice
            if best is None:break
            _,left_row,right_row,left,right=best
            H[left]+=int(problem.host[right_row]-problem.host[left_row])
            H[right]+=int(problem.host[left_row]-problem.host[right_row])
            V[left]+=int(problem.live[right_row]-problem.live[left_row])
            V[right]+=int(problem.live[left_row]-problem.live[right_row])
            mapping[left_row]=right;mapping[right_row]=left;swaps+=1
            if perf_counter()>=deadline:break
        debt=float(np.sum(violation(H[disks],hl[disks],hh[disks],hs))
                   +np.sum(violation(V[disks],vl[disks],vh[disks],vs)))
        return mapping,swaps,debt

    result=seed.copy();records=[];D=problem.disk_count
    hl,hh,vl,vh=problem.resource_bands()
    for pool in range(problem.role_count+1):
        disks=np.flatnonzero(problem.pools==pool)
        if not len(disks):continue
        H=np.bincount(result,weights=problem.host,minlength=D)
        V=np.bincount(result,weights=problem.live,minlength=D)
        if (np.all((H[disks]>=hl[disks])&(H[disks]<=hh[disks]))
                and np.all((V[disks]>=vl[disks])&(V[disks]<=vh[disks]))):
            records.append({'pool':pool,'ssd_count':len(disks),'status':'already_valid'})
            continue
        active=np.flatnonzero(problem.movable&(problem.pools[result]==pool))
        record={'pool':pool,'ssd_count':len(disks),'segments':len(active),'attempts':[]}
        records.append(record)
        if not len(active):
            record['status']='invalid_fixed_pool';return None,records
        swapped,swap_count,swap_debt=swap_repair(result,disks)
        record.update(swap_count=swap_count,swap_residual_debt=swap_debt)
        swapped_h=np.bincount(swapped,weights=problem.host,minlength=D)
        swapped_v=np.bincount(swapped,weights=problem.live,minlength=D)
        if (np.all((swapped_h[disks]>=hl[disks])&(swapped_h[disks]<=hh[disks]))
                and np.all((swapped_v[disks]>=vl[disks])&(swapped_v[disks]<=vh[disks]))):
            result=swapped;record['status']='swap_repaired';continue
        result=swapped
        left=deadline-perf_counter()
        if left<=1:
            record['status']='shared_budget_exhausted';return None,records
        model=SSDReferenceModel(
            problem,
            numeric_pool_margin,
            active=active,
            fixed_mapping=result,
            lock_base_pool=True,
            constrained_disks=disks,
        )
        record['arcs']=len(model.rows)
        try:
            relaxed,lp=model.relaxation(min(lp_seconds,max(.001,left*.45)),deadline)
            record.update(lp)
        except RuntimeError as exc:
            record.update(status='relaxation_failed',error=str(exc));return None,records
        candidate=None
        for width in (0,1,2,4,8,12,32,64,128):
            if perf_counter()>=deadline:break
            trial,attempt=model.integer_candidate(relaxed,width,deadline)
            record['attempts'].append(attempt)
            if trial is None:continue
            trial_h=np.bincount(trial,weights=problem.host,minlength=D)
            trial_v=np.bincount(trial,weights=problem.live,minlength=D)
            if (np.all((trial_h[disks]>=hl[disks])&(trial_h[disks]<=hh[disks]))
                    and np.all((trial_v[disks]>=vl[disks])&(trial_v[disks]<=vh[disks]))):
                candidate=trial;break
        if candidate is None:
            record['status']='integer_repair_failed';return None,records
        result=candidate;record['status']='repaired'
    return result,records


def pool_assignment(problem, seconds=300, lp_seconds=60, *, numeric_pool_margin=0.):
    from weave.cluster.policies.migration.optimization_backend import Bounds, LinearConstraint, coo_matrix, linprog, milp, vstack
    from scipy.sparse import csr_matrix
    started=perf_counter();deadline=started+seconds;P=problem.role_count+1
    active=np.flatnonzero(problem.movable);n=len(active);origin_pool=problem.pools[problem.origin]
    allowed=np.column_stack((problem.coverage[active]>=problem.minimum_compatibility,np.ones(n,dtype=bool)))
    allowed[np.arange(n),origin_pool[active]]=True;allowed[:,problem.pool_sizes==0]=False
    local,dest=np.nonzero(allowed);rows=active[local];arcs=len(rows);cols=np.arange(arcs)
    eq=coo_matrix((np.ones(arcs),(local,cols)),shape=(n,arcs)).tocsr()
    hs=problem.host.sum()/problem.disk_count;vs=problem.live.sum()/problem.disk_count
    matrix=coo_matrix((np.r_[problem.host[rows]/hs,problem.live[rows]/vs],
        (np.r_[2*dest,2*dest+1],np.r_[cols,cols])),shape=(2*P,arcs)).tocsr()
    fixed=~problem.movable
    fh=np.bincount(origin_pool[fixed],weights=problem.host[fixed],minlength=P)
    fv=np.bincount(origin_pool[fixed],weights=problem.live[fixed],minlength=P)
    hl,hh,vl,vh=problem.pool_bands()
    # Integer repair accepts scaled numerical residuals. Keep its construction
    # slightly inside the original envelope; terminal validation stays exact.
    ht=problem.pool_write_tolerance-numeric_pool_margin;vt=problem.pool_live_tolerance-numeric_pool_margin
    if min(ht,vt)<0:raise ValueError('numeric pool margin exceeds tolerance')
    hl=hl+problem.pool_sizes*hs*numeric_pool_margin;hh=hh-problem.pool_sizes*hs*numeric_pool_margin
    vl=vl+problem.pool_sizes*vs*numeric_pool_margin;vh=vh-problem.pool_sizes*vs*numeric_pool_margin
    lower=np.column_stack(((hl-fh)/hs,(vl-fv)/vs)).ravel();upper=np.column_stack(((hh-fh)/hs,(vh-fv)/vs)).ravel()
    ub=vstack((matrix,-matrix),format='csr');rhs=np.r_[upper,-lower]
    cov=problem.scoring_coverage
    objective=-problem.host[rows]*cov[rows,dest]/hs
    attempts=[];solved=None
    for method in ('highs-ipm','highs-ds'):
        left=deadline-perf_counter()
        if left<=1e-3:break
        limit=min(lp_seconds,left,problem.config.solver_time_limit_seconds)
        tick=perf_counter()
        trial=linprog(objective,A_ub=ub,b_ub=rhs,A_eq=eq,b_eq=np.ones(n),bounds=(0,1),
            method=method,options={'time_limit':limit})
        attempts.append({'method':method,'time_limit_seconds':limit,
            'seconds':perf_counter()-tick,'status':trial.message})
        if trial.success:
            solved=trial;break
    diag={'segments':n,'arcs':arcs,'lp_status':attempts[-1]['status'] if attempts else 'budget exhausted',
        'lp_seconds':perf_counter()-started,'lp_attempts':attempts}
    if solved is None:raise RuntimeError(f"G reference LP: {diag}")
    fixed_g=float(np.dot(problem.host[fixed],cov[np.flatnonzero(fixed),origin_pool[fixed]]))
    diag['lp_g_upper_bound_pages']=fixed_g-float(solved.fun)*hs
    x=solved.x
    # Optimize copying only among numerically equivalent LP G values.
    copying=problem.live[rows]/vs*(dest!=origin_pool[rows])
    left=deadline-perf_counter()
    if left>1e-3:
        secondary=linprog(copying,A_ub=vstack((ub,csr_matrix(objective[None,:])),format='csr'),b_ub=np.r_[rhs,solved.fun+1e-8],
            A_eq=eq,b_eq=np.ones(n),bounds=(0,1),method='highs-ipm',
            options={'time_limit':min(lp_seconds,left,problem.config.solver_time_limit_seconds)})
        diag['secondary_status']=secondary.message
        if secondary.success:x=secondary.x
    else:
        diag['secondary_status']='skipped: pool reference budget exhausted'
    maximum=np.zeros(n);np.maximum.at(maximum,local,x)
    best=np.full(n,P);yes=x>=maximum[local]-1e-12;np.minimum.at(best,local[yes],dest[yes])
    # Restore whole-Segment decisions in this same G model. Rebuilding a
    # copy-only transport around the rounded seed loses the G objective and
    # limits repairs to small-copy members, which may lack H/V complements.
    chosen=np.full(n,arcs);np.minimum.at(chosen,local[yes],cols[yes]);rounded=np.zeros(arcs);rounded[chosen]=1
    fractional=np.unique(rows[(x>1e-7)&(x<1-1e-7)])
    fraction_local=np.unique(local[(x>1e-7)&(x<1-1e-7)])
    diagnostic_repairs=[];pools=None
    for width in (0,32,128,512,n):
        left=deadline-perf_counter()
        if left<=0:break
        free=np.zeros(n,bool);free[fraction_local]=True
        if width:
            # Both ends of H and V provide inexpensive rounding choices and
            # large resource complements, without a quadratic pair scan.
            for pool in range(P):
                candidates=np.flatnonzero((origin_pool[active]==pool)|(best==pool))
                for values in (problem.host[active[candidates]],problem.live[active[candidates]]):
                    order=np.argsort(values,kind='stable');free[candidates[order[:width]]]=True;free[candidates[order[-width:]]]=True
        variable=free[local];columns=cols[variable];constant=rounded.copy();constant[variable]=0
        if not len(columns):
            values=matrix@constant
            if np.all(values>=lower-1e-8) and np.all(values<=upper+1e-8):selected=constant>.5
            else:continue
        else:
            fixed_resources=matrix@constant;compiled=vstack((eq[free][:,columns],matrix[:,columns]),format='csr')
            tick=perf_counter();integer=milp(objective[columns],integrality=np.ones(len(columns)),bounds=Bounds(np.zeros(len(columns)),np.ones(len(columns))),
                constraints=LinearConstraint(compiled,np.r_[np.ones(int(free.sum())),lower-fixed_resources],np.r_[np.ones(int(free.sum())),upper-fixed_resources]),
                options={'time_limit':min(20,left,problem.config.solver_time_limit_seconds),'mip_rel_gap':.01})
            diagnostic_repairs.append({'width':width,'free_segments':int(free.sum()),'variables':len(columns),'seconds':perf_counter()-tick,'status':integer.message})
            if integer.x is None:continue
            selected=constant>.5;selected[columns]=integer.x>=.5
        if not np.allclose(eq@selected,1,atol=1e-9,rtol=0):continue
        values=matrix@selected
        if np.any(values<lower-1e-8) or np.any(values>upper+1e-8):continue
        pools=origin_pool.copy();pools[rows[selected]]=dest[selected];break
    if pools is None:raise RuntimeError(f"G integer feasibility repair failed: {diagnostic_repairs}")
    diag.update(integer_repairs=diagnostic_repairs,fractional_segments=len(fractional))
    return pools,diag


def resource_members(problem, seed, width):
    """Resource extremes plus low-G-loss complements, not copy-price pruning."""
    cov=problem.scoring_coverage
    current=problem.pools[seed];alternative=np.where(cov>=problem.minimum_compatibility,cov,-np.inf)
    alternative[:,-1]=problem.neutral_affinity;alternative[np.arange(len(seed)),current]=-np.inf
    regret=np.zeros(len(seed));np.multiply(problem.host,cov[np.arange(len(seed)),current]-alternative.max(axis=1),out=regret,where=problem.host>0)
    selected=set()
    for disk in range(problem.disk_count):
        members=np.flatnonzero(problem.movable&((seed==disk)|(problem.origin==disk)))
        for weights in (problem.host[members],problem.live[members]):
            order=np.argsort(weights,kind='stable');selected.update(members[order[:width]]);selected.update(members[order[-width:]])
        for weights in (regret[members]/np.maximum(problem.host[members],1),regret[members]/np.maximum(problem.live[members],1)):
            selected.update(members[np.argsort(weights,kind='stable')[:width]])
    return np.array(sorted(selected),dtype=int)


def close_resource_neighborhood(problem, seed, active, *, maximum_rounds=None):
    """Add the minimum obvious complements before solving a restricted SSD LP.

    A restricted model fixes every non-active Segment at its seed SSD.  It is
    therefore necessarily infeasible when that fixed background alone exceeds
    an SSD upper bound, or when the active compatible supply cannot fill an SSD
    lower bound.  Closing those two conditions is cheap and avoids repeatedly
    asking HiGHS to reject a neighborhood whose missing exchange partners are
    known from the resource residuals.

    The checks are only necessary conditions.  The LP, whole-layout validator,
    and copy-path validator remain the authoritative acceptance gates.
    """
    seed=np.asarray(seed,dtype=int);chosen=np.zeros(len(seed),dtype=bool)
    chosen[np.asarray(active,dtype=int)]=True;initial_count=int(chosen.sum())
    hl,hh,vl,vh=problem.resource_bands();D=problem.disk_count
    hs=max(float(problem.host.sum()/D),1.);vs=max(float(problem.live.sum()/D),1.)
    added_upper=added_supply=0;rounds=0

    def take(rows,need_h,need_v,priority):
        if not len(rows) or (need_h<=1e-7 and need_v<=1e-7):return np.empty(0,dtype=int)
        order=np.argsort(-priority,kind='stable');ordered=rows[order]
        enough=(np.cumsum(problem.host[ordered])>=max(0.,need_h)-1e-7)&(
            np.cumsum(problem.live[ordered])>=max(0.,need_v)-1e-7)
        where=np.flatnonzero(enough)
        return ordered[:(int(where[0])+1 if len(where) else len(ordered))]

    limit=problem.disk_count+1 if maximum_rounds is None else maximum_rounds
    converged=False
    for _ in range(limit):
        rounds+=1;changed=False;fixed=~chosen
        fixed_h=np.bincount(seed[fixed],weights=problem.host[fixed],minlength=D)
        fixed_v=np.bincount(seed[fixed],weights=problem.live[fixed],minlength=D)
        seed_h=np.bincount(seed,weights=problem.host,minlength=D)
        seed_v=np.bincount(seed,weights=problem.live,minlength=D)
        # Upper closure: enough residents must become variables for every
        # overfull fixed background to have a chance to shed its excess.
        for disk in range(D):
            need_h=max(0.,fixed_h[disk]-hh[disk]);need_v=max(0.,fixed_v[disk]-vh[disk])
            rows=np.flatnonzero(problem.movable&~chosen&(seed==disk))
            pressure_h=need_h/hs;pressure_v=need_v/vs
            priority=pressure_h*problem.host[rows]/hs+pressure_v*problem.live[rows]/vs
            add=take(rows,need_h,need_v,priority)
            if len(add):chosen[add]=True;added_upper+=len(add);changed=True
        if changed:
            fixed=~chosen
            fixed_h=np.bincount(seed[fixed],weights=problem.host[fixed],minlength=D)
            fixed_v=np.bincount(seed[fixed],weights=problem.live[fixed],minlength=D)

        # Lower closure: expose compatible inbound supply for every SSD.  Give
        # priority to candidates whose current seed SSD is itself overfull so
        # the same variable can close both sides of an exchange.
        for disk in range(D):
            pool=int(problem.pools[disk])
            compatible=np.ones(len(seed),dtype=bool) if pool==problem.role_count else (
                problem.coverage[:,pool]>=problem.minimum_compatibility)
            compatible |= problem.origin==disk
            available=chosen&compatible
            need_h=max(0.,hl[disk]-fixed_h[disk]-problem.host[available].sum())
            need_v=max(0.,vl[disk]-fixed_v[disk]-problem.live[available].sum())
            rows=np.flatnonzero(problem.movable&~chosen&compatible)
            source=seed[rows]
            source_pressure=np.maximum(seed_h[source]-hh[source],0)/hs+np.maximum(seed_v[source]-vh[source],0)/vs
            priority=(need_h/max(hs,1.))*problem.host[rows]/hs+(
                need_v/max(vs,1.))*problem.live[rows]/vs+source_pressure
            add=take(rows,need_h,need_v,priority)
            if len(add):chosen[add]=True;added_supply+=len(add);changed=True
        if not changed:converged=True;break

    fixed=~chosen
    fixed_h=np.bincount(seed[fixed],weights=problem.host[fixed],minlength=D)
    fixed_v=np.bincount(seed[fixed],weights=problem.live[fixed],minlength=D)
    lower_supply=True
    for disk in range(D):
        pool=int(problem.pools[disk])
        compatible=np.ones(len(seed),dtype=bool) if pool==problem.role_count else (
            problem.coverage[:,pool]>=problem.minimum_compatibility)
        compatible |= problem.origin==disk;available=chosen&compatible
        lower_supply &= (fixed_h[disk]+problem.host[available].sum()>=hl[disk]-1e-7
                         and fixed_v[disk]+problem.live[available].sum()>=vl[disk]-1e-7)
    return np.flatnonzero(chosen),{
        'initial_segments':initial_count,
        'closed_segments':int(chosen.sum()),
        'upper_closure_additions':int(added_upper),
        'inbound_closure_additions':int(added_supply),
        'closure_rounds':rounds,
        'closure_converged':converged,
        'fixed_upper_necessary':bool(np.all(fixed_h<=hh+1e-7)&np.all(fixed_v<=vh+1e-7)),
        'lower_supply_necessary':bool(lower_supply),
    }


def build_reference(problem, seconds=300, lp_seconds=60, *, numeric_pool_margin=0., relative_gap=.005, progress_callback=None):
    """Keep G primary in pool supply and bounded joint resource recovery."""
    if not 0<=relative_gap<1:raise ValueError('reference relative gap must be in [0, 1)')
    def report(stage, **values):
        if progress_callback is not None:progress_callback({'stage':stage, **values})
    started=perf_counter();deadline=started+seconds;best=None;best_g=-np.inf;batches=None;path=None;history=[]
    if problem.validate(problem.origin,())[0]:
        best=problem.origin.copy();best_g=score(problem,best);batches,path,_=copy_path(problem,best,min(30,seconds))
    if not problem.movable.any():
        if best is None:raise RuntimeError('no movable members and invalid resident resources')
        return best,batches,path,{'total_seconds':perf_counter()-started,'g_pages':best_g,'stages':[]}
    try:
        pool_seconds=min(seconds*.6,max(60.,3*lp_seconds))
        report('component_pool_supply_started',budget_seconds=pool_seconds,
            per_attempt_seconds=min(lp_seconds,problem.config.solver_time_limit_seconds))
        pools,diag=pool_assignment(problem,pool_seconds,lp_seconds,numeric_pool_margin=numeric_pool_margin)
        report('component_pool_supply_completed', seconds=perf_counter()-started, upper_score_pages=diag['lp_g_upper_bound_pages'])
    except (RuntimeError,ValueError) as exc:
        if best is None:raise
        return best,batches,path,{'total_seconds':perf_counter()-started,'g_pages':best_g,'stages':[],
            'relaxation_failure':str(exc),'retained_verified_origin':True}
    diag['formulation']='pool_G_supply_with_G_max_joint_SSD_recovery'
    # Packing tolerances choose only deterministic search seeds.  A tight hard
    # live band can make the exact greedy seed concentrate Volume witnesses in
    # the same few SSDs, after which a bounded joint neighborhood cannot expose
    # the otherwise feasible resource/service exchange.  Try one diversified
    # seed first, capped at 5%, while every LP/MILP and terminal validation still
    # uses problem.resource_bands(), i.e. the configured hard tolerance.
    hard_live_tolerance=problem.config.capacity_tolerance
    diversified=min(_MAX_DIVERSIFIED_SEED_LIVE_TOLERANCE,problem.config.write_tolerance)
    seed_tolerances=[]
    if diversified>hard_live_tolerance+1e-12:seed_tolerances.append(('diversified',diversified))
    seed_tolerances.append(('exact',hard_live_tolerance))
    packings=[];seed_records=[];seed_g=None
    # Pool supply may legitimately consume more than one solver slice on a
    # slower host.  Seed compilation is deterministic Python work over every
    # Segment and every SSD in its chosen pool, so a fixed 30-second slice is
    # not a sound feasibility boundary.  Share the remaining reference budget
    # across all seeds while reserving at most 60 seconds for exact SSD repair.
    remaining=max(0.,deadline-perf_counter())
    recovery_reserve=min(60.,remaining*.4)
    packing_deadline=deadline-recovery_reserve
    report('component_pool_packing_started',budget_seconds=max(0.,packing_deadline-perf_counter()),
        recovery_reserve_seconds=recovery_reserve,seed_count=len(seed_tolerances))
    try:
        for kind,seed_tolerance in seed_tolerances:
            record={'kind':kind,'live_tolerance':seed_tolerance,'hard_constraint_unchanged':True}
            tick=perf_counter()
            report('component_pool_packing_seed_started',kind=kind,
                remaining_seconds=max(0.,packing_deadline-tick))
            try:
                seed=assign_pool_members(segment_ids=problem.segment_ids,volume_ids=problem.volume_ids,origin=problem.origin,movable=problem.movable,
                    pools=pools,host=problem.host,live=problem.live,profiles=problem.profiles,role_columns=problem.role_columns,role_masks=problem.role_masks,
                    write_tolerance=problem.config.write_tolerance,live_tolerance=seed_tolerance,planned_limits=problem.planned,
                    deadline=packing_deadline,
                    # The reference is the affinity/resource target, not the
                    # low-copy answer.  Repacking every movable member inside its
                    # chosen pool prevents an overloaded incumbent SSD from being
                    # frozen merely because its Segments already have the right
                    # role.  The caller then either executes this checked reference
                    # in full or invokes U95 selection; reference construction must
                    # not silently preserve an overloaded incumbent SSD.
                    retain=np.zeros(len(problem.origin),dtype=bool))
            except PlanningTimeExpired as exc:
                record.update(status='assignment_budget_exhausted',assignment_seconds=perf_counter()-tick,error=str(exc))
                seed_records.append(record);report('component_pool_packing_seed_timeout',**record)
                break
            current_g=score(problem,seed)
            if seed_g is None:seed_g=current_g
            else:assert abs(current_g-seed_g)<=max(1e-5,abs(seed_g)*1e-12)
            resident_seed=seed.copy();packings.append((f'{kind}_resident_preserving',resident_seed))
            record['assignment_seconds']=perf_counter()-tick
            eligible=problem.movable.copy()
            for r in range(problem.role_count):eligible[(problem.pools[seed]==r)&(problem.coverage[:,r]<problem.minimum_compatibility)]=False
            tick=perf_counter()
            try:
                balanced,moves=repair_live_balance(mapping=seed,movable=eligible,host=problem.host,live=problem.live,
                    volume_ids=problem.volume_ids,role_columns=problem.role_columns,write_tolerance=problem.config.write_tolerance,
                    live_tolerance=seed_tolerance,deadline=packing_deadline)
            except PlanningTimeExpired as exc:
                record.update(status='live_repair_budget_exhausted',within_pool_live_seconds=perf_counter()-tick,error=str(exc))
                seed_records.append(record);report('component_pool_packing_seed_timeout',**record)
                break
            record.update(status='completed',within_pool_live_moves=moves,
                within_pool_live_seconds=perf_counter()-tick)
            seed_records.append(record);report('component_pool_packing_seed_completed',**record)
            assert abs(score(problem,balanced)-seed_g)<=max(1e-5,abs(seed_g)*1e-12)
            if not np.array_equal(balanced,resident_seed):packings.append((f'{kind}_within_pool_balanced',balanced.copy()))
    except (RuntimeError,ValueError) as exc:
        if best is None:raise
        return best,batches,path,{'total_seconds':perf_counter()-started,'g_pages':best_g,'stages':[],
            'packing_seed_failure':str(exc),'retained_verified_origin':True}
    if not packings and best is None:
        raise RuntimeError(f'pool packing produced no usable seed: {seed_records}')
    diag['packing_seed_repairs']=seed_records
    def accept(candidate, record):
        nonlocal best,best_g,batches,path
        raw=score(problem,candidate);record['g_before_service']=raw
        if not problem.metrics(candidate)['resource_valid']:record['accepted']=False;return
        candidate,repairs=repair_spread(problem,candidate,min(deadline,perf_counter()+20));g=score(problem,candidate)
        record.update(g_after_service=g,spread_repair_moves=repairs)
        assert abs(raw-g)<=max(1e-5,abs(g)*1e-12)
        valid,_,reasons=problem.validate(candidate,());record['rejections']=reasons
        if not valid or (best is not None and g<best_g-1e-5):record['accepted']=False;return
        try:cb,cp,pt=copy_path(problem,candidate,min(30,max(.001,deadline-perf_counter())))
        except (RuntimeError,ValueError) as exc:record.update(accepted=False,path_failure=str(exc));return
        better=best is None or g>best_g+1e-5 or (g>=best_g-1e-5 and problem.live[candidate!=problem.origin].sum()<problem.live[best!=problem.origin].sum())
        record.update(accepted=better,path_seconds=pt)
        if better:
            best,best_g,batches,path=candidate.copy(),g,cb,cp
            report('component_reference_incumbent_verified', score_pages=g, elapsed_seconds=perf_counter()-started)
    for name,seed in packings:accept(seed,{'stage':'compiled_pool_seed','packing':name})
    pool_repairs=[]
    if best is None:
        priority=sorted(packings,key=lambda item:(
            'exact' not in item[0],
            'within_pool_balanced' not in item[0],
            item[0],
        ))
        for name,seed in priority:
            if deadline-perf_counter()<=5:break
            repaired,records=repair_pool_embeddings(
                problem,
                seed,
                min(deadline,perf_counter()+60),
                min(lp_seconds,20),
                numeric_pool_margin,
            )
            record={'stage':'pool_local_SSD_embedding','packing':name,'pools':records}
            pool_repairs.append(record)
            if repaired is None:continue
            accept(repaired,record)
            if record.get('accepted'):break
    diag['pool_local_SSD_repairs']=pool_repairs
    # Grow a closed per-SSD neighborhood before falling back to one full
    # movable-population model.  The full fallback is tried only once because,
    # with every movable row active, packing seeds differ only on variables and
    # the fixed background is identical.
    queue=[(name,packing,width) for width in (4,12,32,64,128) for name,packing in packings]
    reserve_for_full=min(90.,max(30.,seconds*.30));seen=set()
    for outer,(name,seed,width) in enumerate(queue):
        upper=diag['lp_g_upper_bound_pages']
        if best is not None and (upper-best_g)/max(abs(upper-problem.neutral_score_baseline_pages),1.)<=relative_gap:break
        bounded_deadline=deadline-3 if best is not None else deadline-reserve_for_full
        left=bounded_deadline-perf_counter()
        if left<=5:break
        report('component_joint_reference_started', packing=name, resource_width=width, elapsed_seconds=perf_counter()-started)
        active,closure=close_resource_neighborhood(problem,seed,resource_members(problem,seed,width))
        identity=(name,active.tobytes())
        if identity in seen:continue
        seen.add(identity)
        stage={'packing':name,'resource_width':width,'neighborhood':'resource_deficit_closed',
            'closure':closure,'segments':len(active),'integer_repairs':[]};history.append(stage)
        if not closure['fixed_upper_necessary'] or not closure['lower_supply_necessary']:
            stage['error']='resource_closure_necessary_condition_failed';continue
        model=SSDReferenceModel(
            problem,
            numeric_pool_margin,
            active=active,
            fixed_mapping=seed,
            lock_base_pool=True,
        )
        stage['arcs']=len(model.rows)
        round_deadline=min(bounded_deadline,perf_counter()+max(5,(left-3)/(len(queue)-outer)))
        try:relaxed,lp=model.relaxation(min(lp_seconds,max(.001,(round_deadline-perf_counter())*.6)),round_deadline);stage.update(lp)
        except RuntimeError as exc:stage['error']=str(exc);continue
        for inner in (0,4,12):
            if perf_counter()>=round_deadline:break
            candidate,record=model.integer_candidate(relaxed,inner,round_deadline,best_g if best is not None else None)
            stage['integer_repairs'].append(record)
            if candidate is None:continue
            accept(candidate,record)
            if record.get('accepted'):break
    if best is None and deadline-perf_counter()>5:
        active=np.flatnonzero(problem.movable);model=SSDReferenceModel(
            problem,
            numeric_pool_margin,
            active=active,
            fixed_mapping=packings[0][1],
            lock_base_pool=True,
        )
        stage={'packing':'all_movable','resource_width':'all','neighborhood':'global_feasibility_fallback',
            'segments':len(active),'arcs':len(model.rows),'integer_repairs':[]};history.append(stage)
        report('component_joint_reference_started',packing='all_movable',resource_width='all',
            elapsed_seconds=perf_counter()-started)
        round_deadline=deadline-3
        try:
            relaxed,lp=model.relaxation(min(lp_seconds,max(.001,(round_deadline-perf_counter())*.55)),round_deadline);stage.update(lp)
            for inner in (0,4,12,32):
                if perf_counter()>=round_deadline:break
                candidate,record=model.integer_candidate(relaxed,inner,round_deadline)
                stage['integer_repairs'].append(record)
                if candidate is None:continue
                accept(candidate,record)
                if record.get('accepted'):break
        except RuntimeError as exc:stage['error']=str(exc)
    if best is None:raise RuntimeError(f'joint G integer recovery has no verified incumbent: {history}')
    diag.update(joint_resource_repairs=history,g_pages=best_g,total_seconds=perf_counter()-started,
        stages=[{'stage':'origin','g_pages':score(problem,problem.origin),'resource_valid':problem.metrics(problem.origin)['resource_valid']},
            {'stage':'pool_LP_upper','g_pages':diag['lp_g_upper_bound_pages']},{'stage':'compiled_pool_seed','g_pages':seed_g},
            {'stage':'verified_joint_G_reference','g_pages':best_g}],
        lp_gap_after_whole_segment_compilation=max(0.,(diag['lp_g_upper_bound_pages']-best_g)/max(diag['lp_g_upper_bound_pages']-score(problem,problem.origin),1.)),
        relative_G_optimality_gap=max(0.,(diag['lp_g_upper_bound_pages']-best_g)/max(abs(diag['lp_g_upper_bound_pages']),1.)),
        score_baseline_pages=problem.neutral_score_baseline_pages,
        relative_structural_optimality_gap=max(0.,(diag['lp_g_upper_bound_pages']-best_g)/max(abs(diag['lp_g_upper_bound_pages']-problem.neutral_score_baseline_pages),1.)),
        reference_relative_gap=relative_gap)
    return best,batches,path,diag
