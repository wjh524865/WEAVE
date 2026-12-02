"""Pool-level retention LP and bounded whole-Segment boundary recovery.

Stay means the exact current SSD. A move into the same pool is a separate,
charged option, so within-pool balancing is not hidden free work.
"""
from time import perf_counter
import numpy as np


class PoolRetentionModel:
    """No per-SSD destination binaries; pool supply and retained-source bounds."""
    def __init__(self, problem, required_score):
        from weave.cluster.policies.migration.optimization_backend import coo_matrix, vstack
        tick=perf_counter();p=self.problem=problem;self.required_score=float(required_score)
        self.active=np.flatnonzero(p.movable);n=len(self.active);P=p.role_count+1;D=p.disk_count
        self.hs=max(float(p.host.sum()/D),1.);self.vs=max(float(p.live.sum()/D),1.)
        cov=p.scoring_coverage
        old=p.pools[p.origin[self.active]]
        allowed=cov[self.active]>=p.minimum_compatibility;allowed[:,-1]=True
        allowed[:,p.pool_sizes==0]=False
        allowed[np.arange(n),old] &= p.pool_sizes[old]>1
        local,dest=np.nonzero(allowed)
        # Group options by segment; each group starts with its exact stay.
        local=np.r_[np.arange(n),local];dest=np.r_[old,dest];stay=np.r_[np.ones(n,bool),np.zeros(len(dest)-n,bool)]
        order=np.argsort(local,kind='stable');self.local=local[order];self.dest=dest[order];self.stay=stay[order]
        self.rows=self.active[self.local];j=np.arange(len(self.rows));self.starts=np.r_[0,np.flatnonzero(np.diff(self.local))+1]
        self.eq=coo_matrix((np.ones(len(j)),(self.local,j)),shape=(n,len(j))).tocsr()
        fixed=~p.movable
        fh=np.bincount(p.origin[fixed],weights=p.host[fixed],minlength=D)
        fv=np.bincount(p.origin[fixed],weights=p.live[fixed],minlength=D)
        ph=np.bincount(p.pools,weights=fh,minlength=P);pv=np.bincount(p.pools,weights=fv,minlength=P)
        pl,pu,ql,qu=p.pool_bands();hl,hh,vl,vh=p.resource_bands()
        stayj=j[self.stay];sr=p.origin[self.rows[self.stay]]
        self.benefit=p.host[self.rows]*cov[self.rows,self.dest]/self.hs
        self.fixed_score=float(np.dot(p.host[fixed],cov[np.flatnonzero(fixed),p.pools[p.origin[fixed]]]))
        self.matrix=coo_matrix((np.r_[p.host[self.rows]/self.hs,p.live[self.rows]/self.vs,
            p.host[self.rows[self.stay]]/self.hs,p.live[self.rows[self.stay]]/self.vs,self.benefit],
            (np.r_[self.dest,P+self.dest,2*P+sr,2*P+D+sr,np.full(len(j),2*P+2*D)],
             np.r_[j,j,stayj,stayj,j])),shape=(2*P+2*D+1,len(j))).tocsr()
        self.lower=np.r_[(pl-ph)/self.hs,(ql-pv)/self.vs,np.full(2*D,-np.inf),(required_score-self.fixed_score)/self.hs]
        self.upper=np.r_[(pu-ph)/self.hs,(qu-pv)/self.vs,(hh-fh)/self.hs,(vh-fv)/self.vs,np.inf]
        self.cost=p.live[self.rows]/self.vs*(~self.stay)
        self.diagnostic={'formulation':'pool_retention_with_exact_source_stay','segments':n,'variables':len(j),
            'coupling_constraints':len(self.lower),'matrix_nonzeros':self.matrix.nnz+self.eq.nnz,
            'compile_seconds':perf_counter()-tick,'per_SSD_destination_binaries':0,'integer_repairs':[]}

    def verify_reference_witness(self, mapping):
        """Encode a checked reference in this LP; never select it for execution."""
        p=self.problem;mapping=np.asarray(mapping)
        if mapping.shape!=p.origin.shape:raise ValueError('reference witness population mismatch')
        dest=p.pools[mapping[self.active]];stay=mapping[self.active]==p.origin[self.active]
        x=((self.dest==dest[self.local])&(self.stay==stay[self.local])).astype(float)
        if np.max(np.abs(self.eq@x-1),initial=0)>1e-10:
            raise ValueError('verified reference cannot be encoded in pool options')
        value=self.matrix@x;low=np.isfinite(self.lower);high=np.isfinite(self.upper)
        violation=max(float(np.max(self.lower[low]-value[low],initial=0)),
                      float(np.max(value[high]-self.upper[high],initial=0)))
        if violation>1e-8:raise ValueError('verified reference violates pool LP: '+str(violation))
        witness={'verified':True,'maximum_scaled_violation':violation,
            'copy_pages':int(p.live[mapping!=p.origin].sum()),'not_an_execution_fallback':True}
        self.diagnostic['reference_witness']=witness
        return witness

    def relaxation(self, deadline, *, feasible_mapping=None, progress_callback=None):
        from weave.cluster.policies.migration.optimization_backend import linprog, vstack
        tick=perf_counter();finite=np.isfinite(self.lower)
        high=np.isfinite(self.upper)
        upper=vstack((self.matrix[high],-self.matrix[finite]),format='csr');rhs=np.r_[self.upper[high],-self.lower[finite]]
        witness=self.verify_reference_witness(feasible_mapping) if feasible_mapping is not None else None
        if progress_callback is not None and witness:
            progress_callback({'stage':'component_pool_lp_witness_verified',**witness})
        # Preserve the original method preference, but give it useful time and
        # retry equivalent representations. A timeout never proves infeasibility.
        origin_score=self.fixed_score+float(self.benefit[self.stay].sum())*self.hs
        preferred=('highs-ds','highs-ipm') if origin_score<self.required_score else ('highs-ipm','highs-ds')
        methods=tuple((method,presolve) for presolve in (True,False) for method in preferred)
        attempts=[];result=None
        for number,(method,presolve) in enumerate(methods):
            remaining=deadline-perf_counter()
            if remaining<=0:break
            allowance=min(self.problem.config.solver_time_limit_seconds,
                remaining if number==len(methods)-1 else remaining*(.6 if number==0 else .5))
            if progress_callback is not None:
                progress_callback({'stage':'component_pool_lp_attempt_started','method':method,
                    'presolve':presolve,'time_limit_seconds':allowance,'remaining_seconds':remaining})
            begin=perf_counter()
            result=linprog(self.cost,A_ub=upper,b_ub=rhs,A_eq=self.eq,b_eq=np.ones(len(self.active)),
                bounds=(0,1),method=method,options={'time_limit':max(.001,allowance),'presolve':presolve})
            record={'method':method,'presolve':presolve,'time_limit_seconds':allowance,
                'seconds':perf_counter()-begin,'status_code':int(result.status),'status':result.message}
            attempts.append(record)
            if progress_callback is not None:progress_callback({'stage':'component_pool_lp_attempt_completed',**record})
            if result.success or (result.status in (2,3) and witness is None):break
        if result is None:
            from types import SimpleNamespace
            result=SimpleNamespace(success=False,status=1,message='pool_LP_budget_exhausted',x=None,fun=None)
        self.diagnostic.update(lp_seconds=perf_counter()-tick,lp_status=result.message,lp_attempts=attempts,
            lp_status_code=int(result.status),
            copy_lower_bound_pages=max(0,float(result.fun)*self.vs) if result.success else None)
        return result

    def interior_seed(self,relaxed,deadline,*,search_copy_cap_pages=None,packing_pools=None):
        """Use the existing copy gap as construction room, not a tighter gate.

        Aggregates at a pool bound require exact multidimensional partitions.
        A secondary LP starts within the requested copy gap. Failed embedding may
        feed a larger search allowance back to blocked pools; it is not an
        incumbent or a tighter resource gate. The original LP remains the bound.
        """
        from weave.cluster.policies.migration.optimization_backend import linprog, vstack
        from scipy.sparse import csr_matrix, hstack
        P=self.problem.role_count+1;finite=np.isfinite(self.lower);high=np.isfinite(self.upper)
        focus=np.ones(P) if packing_pools is None else np.isin(np.arange(P),packing_pools).astype(float)
        room=np.r_[np.tile(self.problem.pool_sizes*focus,2),np.zeros(len(self.lower)-2*P)]
        matrix=vstack((hstack((self.matrix[high],csr_matrix(room[high,None]))),
            hstack((-self.matrix[finite],csr_matrix(room[finite,None]))),
            csr_matrix(np.r_[self.cost,0][None,:])),format='csr')
        cap=float(relaxed.fun)*(1+self.problem.config.subset_relative_mip_gap)+1e-8
        if search_copy_cap_pages is not None:cap=max(cap,float(search_copy_cap_pages)/self.vs)
        rhs=np.r_[self.upper[high],-self.lower[finite],cap]
        tick=perf_counter()
        eq=hstack((self.eq,csr_matrix((len(self.active),1))),format='csr')
        objective=np.r_[np.zeros(len(self.cost)),-1.];attempts=[];result=None
        # Focused recovery keeps the original sparse equations: presolve can
        # spend its whole slice reconstructing degenerate stay/move columns.
        # Both representations describe exactly the same feasible polytope.
        modes=(True,False) if packing_pools is None else (False,True)
        for number,presolve in enumerate(modes):
            left=deadline-perf_counter()
            if left<=0:break
            begin=perf_counter()
            result=linprog(objective,A_ub=matrix,b_ub=rhs,A_eq=eq,b_eq=np.ones(len(self.active)),bounds=(0,1),
                method='highs-ipm',options={'time_limit':max(.001,min(
                    self.problem.config.solver_time_limit_seconds,left/(len(modes)-number))),
                    'presolve':presolve})
            attempts.append({'presolve':presolve,'seconds':perf_counter()-begin,'status':result.message})
            if result.success:break
        record={'status':result.message if result is not None else 'seed_budget_exhausted',
            'seconds':perf_counter()-tick,'search_copy_cap_pages':cap*self.vs,'attempts':attempts,
            'packing_pools':np.flatnonzero(focus).tolist(),'is_search_seed_not_constraint_change':True}
        self.diagnostic.setdefault('packing_seeds',[]).append(record)
        if result is None or not result.success:return relaxed
        record.update(room_per_SSD_fraction=float(result.x[-1]),copy_pages=float(self.cost@result.x[:-1])*self.vs)
        result.x=result.x[:-1];result.lower.marginals=result.lower.marginals[:-1];result.upper.marginals=result.upper.marginals[:-1]
        return result

    def recover(self, relaxed, width, deadline):
        """Integral rows stay fixed; only fractional/low-regret boundary rows branch."""
        from weave.cluster.policies.migration.optimization_backend import Bounds, LinearConstraint, milp, vstack
        p=self.problem;x=relaxed.x;n=len(self.active);j=np.arange(len(x))
        maximum=np.maximum.reduceat(x,self.starts)
        choices=np.full(n,len(j));yes=x>=maximum[self.local]-1e-10
        np.minimum.at(choices,self.local[yes],j[yes]);rounded=np.zeros(len(j));rounded[choices]=1
        fractional=np.unique(self.local[(x>1e-7)&(x<1-1e-7)])
        free=np.zeros(n,bool);free[fractional]=True
        if width:
            marginal=np.abs(relaxed.lower.marginals+relaxed.upper.marginals);marginal[choices]=np.inf
            regret=np.minimum.reduceat(marginal,self.starts)
            # Pool/source H and live extremes restore complements without opening
            # every resident. This is a search neighborhood, never a new gate.
            for groups in (p.pools[p.origin[self.active]],self.dest[choices],p.origin[self.active]):
                for group in np.unique(groups):
                    members=np.flatnonzero(groups==group)
                    free[members[np.argsort(regret[members],kind='stable')[:width]]]=True
                    for value in (p.host[self.active[members]],p.live[self.active[members]]):
                        order=np.argsort(value,kind='stable');free[members[order[:width]]]=True;free[members[order[-width:]]]=True
        variable=free[self.local];columns=np.flatnonzero(variable);constant=rounded.copy();constant[variable]=0
        record={'width':width,'fractional_segments':len(fractional),'free_segments':int(free.sum()),'binary_options':len(columns)}
        self.diagnostic['integer_repairs'].append(record)
        if len(columns):
            value=self.matrix@constant
            matrix=vstack((self.eq[free][:,columns],self.matrix[:,columns]),format='csr')
            low=np.r_[np.ones(free.sum()),self.lower-value];high=np.r_[np.ones(free.sum()),self.upper-value]
            tick=perf_counter()
            if tick>=deadline:return None,{**record,'status':'boundary_budget_exhausted'}
            result=milp(self.cost[columns],integrality=np.ones(len(columns)),bounds=Bounds(0,1),
                constraints=LinearConstraint(matrix,low,high),options={'time_limit':max(.001,min(deadline-tick,p.config.solver_time_limit_seconds)),
                    'mip_rel_gap':p.config.subset_relative_mip_gap})
            record.update(seconds=perf_counter()-tick,status=result.message)
            if result.x is None:return None,record
            rounded=constant;rounded[columns]=result.x>=.5
        value=self.matrix@rounded
        if np.any(value<self.lower-1e-8) or np.any(value>self.upper+1e-8):return None,{**record,'status':'integer_pool_check_failed'}
        if not np.allclose(self.eq@rounded,1,atol=1e-9,rtol=0):return None,{**record,'status':'assignment_check_failed'}
        yes=rounded>.5;pools=p.pools[p.origin].copy();retain=np.ones(len(p.origin),bool)
        pools[self.rows[yes]]=self.dest[yes];retain[self.rows[yes]]=self.stay[yes]
        record.update(pool_copy_pages=int(p.live[~retain].sum()),retained_segments=int(retain.sum()))
        return (pools,retain),record
