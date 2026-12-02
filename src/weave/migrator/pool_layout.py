"""Embed pool decisions on SSDs, releasing only charged local repair residents.

The pool memberships are fixed in this stage. Continuous packing chooses SSDs;
only its fractional boundary and a bounded resource neighborhood become binary.
Volume occupancy is computed from these actual members, not a reference split.
"""
from time import perf_counter
import numpy as np
from weave.migrator.reference import assign_pool_members
from weave.migrator.affinity_reference import repair_spread


class PoolLayoutModel:
    """One pool only; fixed background contributes to every bound and occupancy."""
    def __init__(self,p,pools,base,active,pool,required_occupancy):
        from weave.cluster.policies.migration.optimization_backend import coo_matrix, vstack
        self.problem=p;self.pool=pool;self.base=base.copy();self.active=np.asarray(active,dtype=int)
        self.disks=np.flatnonzero(p.pools==pool);q=len(self.disks);n=len(active)
        self.hs=max(p.host.sum()/p.disk_count,1);self.vs=max(p.live.sum()/p.disk_count,1)
        local,di=np.indices((n,q));self.local=local.ravel();di=di.ravel();self.dest=self.disks[di];self.rows=self.active[self.local]
        allowed=np.ones(len(self.rows),bool)
        if pool<p.role_count:allowed=(p.coverage[self.rows,pool]>=p.minimum_compatibility)|(self.dest==p.origin[self.rows])
        self.local=self.local[allowed];di=di[allowed];self.dest=self.dest[allowed];self.rows=self.rows[allowed]
        j=np.arange(len(self.rows));m=len(j)
        fixed=(pools==pool);fixed[self.active]=False
        H=np.bincount(base[fixed],weights=p.host[fixed],minlength=p.disk_count)[self.disks]
        V=np.bincount(base[fixed],weights=p.live[fixed],minlength=p.disk_count)[self.disks]
        codes=p.volume_codes;nv=int(codes.max())+1
        fixedcounts=np.zeros((nv,q),int);discindex=np.full(p.disk_count,-1);discindex[self.disks]=np.arange(q)
        np.add.at(fixedcounts,(codes[fixed],discindex[base[fixed]]),1)
        cell=codes[self.rows]*q+di
        cells=np.unique(cell[fixedcounts.ravel()[cell]==0]);nu=len(cells)
        lookup=np.full(nv*q,-1,int);lookup[cells]=np.arange(nu)
        occ=lookup[cell];withocc=occ>=0
        eq=coo_matrix((np.ones(m),(self.local,j)),shape=(n,m+nu)).tocsr()
        resource=coo_matrix((np.r_[p.host[self.rows]/self.hs,p.live[self.rows]/self.vs],
            (np.r_[di,q+di],np.tile(j,2))),shape=(2*q,m+nu)).tocsr()
        occupancy=coo_matrix((np.r_[-np.ones(withocc.sum()),np.ones(nu)],
            (np.r_[occ[withocc],np.arange(nu)],np.r_[j[withocc],m+np.arange(nu)])),shape=(nu,m+nu)).tocsr()
        service=coo_matrix((np.ones(nu),(np.zeros(nu),m+np.arange(nu))),shape=(1,m+nu)).tocsr()
        hl,hh,vl,vh=p.resource_bands()
        self.matrix=vstack((eq,resource,occupancy,service),format='csr')
        self.lower=np.r_[np.ones(n),(hl[self.disks]-H)/self.hs,(vl[self.disks]-V)/self.vs,
            np.full(nu,-np.inf),required_occupancy-np.count_nonzero(fixedcounts)]
        self.upper=np.r_[np.ones(n),(hh[self.disks]-H)/self.hs,(vh[self.disks]-V)/self.vs,np.zeros(nu),np.inf]
        self.cost=np.r_[p.live[self.rows]/self.vs*(self.dest!=p.origin[self.rows]),np.zeros(nu)]
        self.m=m;self.n=n;self.j=j
        self.starts=np.r_[0,np.cumsum(np.bincount(self.local,minlength=n))]

    def solve(self,deadline,width=4):
        from weave.cluster.policies.migration.optimization_backend import Bounds, LinearConstraint, linprog, milp, vstack
        tick=perf_counter();p=self.problem
        finite=np.isfinite(self.lower);high=np.isfinite(self.upper)
        result=linprog(self.cost,A_ub=vstack((self.matrix[high],-self.matrix[finite]),format='csr'),
            b_ub=np.r_[self.upper[high],-self.lower[finite]],bounds=(0,1),method='highs-ds',
            options={'time_limit':max(.001,min(10,deadline-tick))})
        record={'pool':self.pool,'active_segments':self.n,'SSD_destinations':len(self.disks),'arcs':self.m,
            'lp_status':result.message,'lp_seconds':perf_counter()-tick}
        if not result.success:return None,record
        x=result.x;maximum=np.zeros(self.n);np.maximum.at(maximum,self.local,x[:self.m])
        choice=np.full(self.n,self.m);yes=x[:self.m]>=maximum[self.local]-1e-10
        np.minimum.at(choice,self.local[yes],self.j[yes]);constant=np.zeros(len(x));constant[choice]=1
        fractional=np.unique(self.local[(x[:self.m]>1e-7)&(x[:self.m]<1-1e-7)])
        free=np.zeros(self.n,bool);free[fractional]=True
        seed=self.dest[choice]
        reduced=np.abs(result.lower.marginals[:self.m]+result.upper.marginals[:self.m]);reduced[choice]=np.inf
        regret=np.full(self.n,np.inf);np.minimum.at(regret,self.local,reduced)
        if width:
            for d in self.disks:
                members=np.flatnonzero((seed==d)|(self.base[self.active]==d))
                free[members[np.argsort(regret[members],kind='stable')[:width]]]=True
                for v in (p.host[self.active[members]],p.live[self.active[members]]):
                    order=np.argsort(v,kind='stable');free[members[order[:width]]]=True;free[members[order[-width:]]]=True
        # Occupancy witnesses remain continuous: integral placement implies
        # integer counts, hence u<=count and u<=1 certify the exact numerator.
        arcs=(x[:self.m]>1e-7)|(self.dest==self.base[self.rows])|(self.dest==p.origin[self.rows])
        # Price only a few alternative destinations for the boundary MIP. The
        # full continuous pool LP stays unrestricted; widening is search, never
        # an infeasibility certificate or a persistent per-Segment route.
        if width:
            for row in np.flatnonzero(free):
                js=np.arange(self.starts[row],self.starts[row+1])
                order=np.argsort(np.abs(result.lower.marginals[js]),kind='stable')
                arcs[js[order[:width]]]=True
        variable=np.r_[free[self.local]&arcs,np.ones(len(x)-self.m,bool)]
        columns=np.flatnonzero(variable);constant[np.r_[free[self.local],np.ones(len(x)-self.m,bool)]]=0
        record.update(fractional_segments=len(fractional),integer_segments=int(free.sum()),binary_options=int(variable[:self.m].sum()))
        if perf_counter()>=deadline:return None,{**record,'status':'packing_budget_exhausted'}
        values=self.matrix@constant;matrix=self.matrix[:,columns];lo=self.lower-values;hi=self.upper-values
        solved=milp(self.cost[columns],integrality=(columns<self.m).astype(int),bounds=Bounds(0,1),
            constraints=LinearConstraint(matrix,lo,hi),options={'time_limit':max(.001,min(12,deadline-perf_counter())),
                'mip_rel_gap':p.config.subset_relative_mip_gap})
        record.update(status=solved.message,seconds=perf_counter()-tick)
        if solved.x is None:return None,record
        constant[columns]=np.where(columns<self.m,np.rint(solved.x),solved.x)
        val=self.matrix@constant
        if np.any(val<self.lower-1e-7) or np.any(val>self.upper+1e-7):return None,{**record,'status':'integer_packing_check_failed'}
        target=self.base.copy();chosen=constant[:self.m]>.5;target[self.rows[chosen]]=self.dest[chosen]
        return target,record


def repair_pool_resources(p,target,pools,deadline):
    """Cheap direct transfers/swaps before opening an integer neighborhood.

    Each step strictly reduces normalized resource violation, stays within its
    selected pool and preserves the actual global Volume occupancy requirement.
    This is a constructive heuristic, not an infeasibility test.
    """
    target=target.copy();D=p.disk_count;P=p.role_count+1;codes=p.volume_codes
    hl,hh,vl,vh=p.resource_bands();hs=max(p.host.sum()/D,1.);vs=max(p.live.sum()/D,1.)
    H=np.bincount(target,weights=p.host,minlength=D);V=np.bincount(target,weights=p.live,minlength=D)
    counts=np.zeros((D,codes.max()+1),int);np.add.at(counts,(target,codes),1)
    cells,n=np.unique(codes*P+pools,return_counts=True)
    needed=int(np.ceil(p.config.minimum_domain_spread*np.minimum(n,p.pool_sizes[cells%P]).sum()-1e-9))
    occupied=np.count_nonzero(counts);steps=0
    eligible=p.movable.copy();special=pools<p.role_count
    eligible[special] &= p.coverage[np.flatnonzero(special),pools[special]]>=p.minimum_compatibility
    def violation(h,v,d):
        return np.maximum(hl[d]-h,0)/hs+np.maximum(h-hh[d],0)/hs+np.maximum(vl[d]-v,0)/vs+np.maximum(v-vh[d],0)/vs
    while perf_counter()<deadline:
        bad=violation(H,V,np.arange(D));targets=np.flatnonzero(bad>0)
        if not len(targets):break
        progress=False
        for d in targets[np.argsort(-bad[targets],kind='stable')]:
            donors=np.flatnonzero(eligible&(pools==p.pools[d])&(target!=d));src=target[donors];vol=codes[donors]
            sh=H[src]-p.host[donors];sv=V[src]-p.live[donors];dh=H[d]+p.host[donors];dv=V[d]+p.live[donors]
            benefit=bad[d]+bad[src]-violation(sh,sv,src)-violation(dh,dv,d)
            gain=(counts[d,vol]==0).astype(int)-(counts[src,vol]==1)
            yes=(benefit>1e-12)&(sh>=hl[src])&(sh<=np.maximum(H[src],hh[src]))&(sv>=vl[src])&(sv<=np.maximum(V[src],vh[src]))&(dh<=max(H[d],hh[d]))&(dv<=max(V[d],vh[d]))&(occupied+gain>=needed)
            j=np.flatnonzero(yes)
            if len(j):
                extra=p.live[donors[j]]*((d!=p.origin[donors[j]])-(target[donors[j]]!=p.origin[donors[j]]).astype(int))
                k=j[np.lexsort((donors[j],extra,-benefit[j]))[0]];row=donors[k];source=src[k];volume=vol[k]
                target[row]=d;H[source]=sh[k];V[source]=sv[k];H[d]=dh[k];V[d]=dv[k]
                counts[source,volume]-=1;counts[d,volume]+=1;occupied+=gain[k];steps+=1;progress=True;break
            local=np.flatnonzero(eligible&(target==d))
            if not len(local) or not len(donors):continue
            # Bounded extreme sets expose H/live complements in O(n log n),
            # followed by vector donor arithmetic; no all-Segment pair search.
            def boundary(rows,width):
                parts=[]
                for values in (p.host[rows],p.live[rows],p.host[rows]/np.maximum(p.live[rows],1)):
                    order=np.argsort(values,kind='stable');parts.extend((rows[order[:width]],rows[order[-width:]]))
                return np.unique(np.concatenate(parts))
            local=boundary(local,16);donors=boundary(donors,64);src=target[donors];vol=codes[donors]
            best=None
            for row in local:
                sh=H[src]-p.host[donors]+p.host[row];sv=V[src]-p.live[donors]+p.live[row]
                dh=H[d]+p.host[donors]-p.host[row];dv=V[d]+p.live[donors]-p.live[row]
                benefit=bad[d]+bad[src]-violation(sh,sv,src)-violation(dh,dv,d)
                a=codes[row];gain=(counts[src,a]==0).astype(int)-(counts[d,a]==1)+(counts[d,vol]==0)-(counts[src,vol]==1)
                gain=np.where(a==vol,0,gain)
                yes=(benefit>1e-12)&(sh>=hl[src])&(sh<=np.maximum(H[src],hh[src]))&(sv>=vl[src])&(sv<=np.maximum(V[src],vh[src]))&(dh<=max(H[d],hh[d]))&(dv<=max(V[d],vh[d]))&(occupied+gain>=needed)
                js=np.flatnonzero(yes)
                if not len(js):continue
                extra=p.live[row]*((src[js]!=p.origin[row]).astype(int)-int(d!=p.origin[row]))+p.live[donors[js]]*((d!=p.origin[donors[js]]).astype(int)-(src[js]!=p.origin[donors[js]]).astype(int))
                k=js[np.lexsort((donors[js],extra,-benefit[js]))[0]]
                key=(-benefit[k],extra[np.flatnonzero(js==k)[0]],int(row),int(donors[k]))
                if best is None or key<best[0]:best=(key,row,int(donors[k]),int(src[k]),sh[k],sv[k],dh[k],dv[k],int(gain[k]))
            if best is None:continue
            _,row,donor,source,sh,sv,dh,dv,gain=best;a=codes[row];b=codes[donor]
            target[row]=source;target[donor]=d;H[source]=sh;V[source]=sv;H[d]=dh;V[d]=dv
            counts[d,a]-=1;counts[source,a]+=1;counts[source,b]-=1;counts[d,b]+=1;occupied+=gain;steps+=2;progress=True;break
        if not progress:break
    return target,steps


def embed_pool_assignment(p,pools,retain,deadline):
    """Pack selected movers, then recover only obstructed pools locally."""
    tick=perf_counter();records=[]
    # This value ranks a constructive seed; it is not a resource contract.
    # With a very tight hard live band, the exact greedy ranking can consume
    # all per-SSD complements before Volume occupancy is repaired.  A bounded
    # diversified seed exposes those complements, while every repair model and
    # terminal validation below continues to use p.resource_bands().
    seed_live_tolerance=max(p.config.capacity_tolerance,min(.05,p.config.write_tolerance))
    target=assign_pool_members(segment_ids=p.segment_ids,volume_ids=p.volume_ids,origin=p.origin,
        movable=p.movable,pools=pools,host=p.host,live=p.live,profiles=p.profiles,role_columns=p.role_columns,
        role_masks=p.role_masks,write_tolerance=p.config.write_tolerance,live_tolerance=seed_live_tolerance,
        planned_limits=p.planned,deadline=deadline,retain=retain)
    if not np.array_equal(p.pools[target],pools):raise RuntimeError('packing changed pool membership')
    target,swaps=repair_pool_resources(p,target,pools,deadline)
    records.append({'constructive_resource_moves':swaps,'seed_live_tolerance':seed_live_tolerance,
        'hard_live_tolerance':p.config.capacity_tolerance,'hard_constraint_unchanged':True})
    hl,hh,vl,vh=p.resource_bands();P=p.role_count+1;codes=p.volume_codes;D=p.disk_count
    counts=np.bincount(codes*P+pools,minlength=(codes.max()+1)*P).reshape(-1,P)
    ideal=np.minimum(counts,p.pool_sizes).sum(axis=0);required=int(np.ceil(p.config.minimum_domain_spread*ideal.sum()-1e-9))
    for width in (4,16,48):
        for pool in range(P):
            if perf_counter()>=deadline:break
            H=np.bincount(target,weights=p.host,minlength=D);V=np.bincount(target,weights=p.live,minlength=D)
            disks=np.flatnonzero(p.pools==pool)
            unique=np.unique(codes*D+target);occupied=np.bincount(p.pools[unique%D],minlength=P)
            need=min(ideal[pool],max(0,required-(occupied.sum()-occupied[pool])))
            legal=np.all((H[disks]>=hl[disks])&(H[disks]<=hh[disks])&(V[disks]>=vl[disks])&(V[disks]<=vh[disks]))
            if legal and occupied[pool]>=need:continue
            eligible=p.movable&(pools==pool)
            if pool<p.role_count:eligible &= p.coverage[:,pool]>=p.minimum_compatibility
            active=np.zeros(len(p.origin),bool)
            # Release only bounded source/target resource extremes and duplicate
            # Volume residents. All added motion is charged in the final mapping.
            for d in disks:
                rows=np.flatnonzero(eligible&(target==d))
                for value in (p.host[rows],p.live[rows],p.live[rows]/np.maximum(p.host[rows],1)):
                    order=np.argsort(value,kind='stable');active[rows[order[:width]]]=True;active[rows[order[-width:]]]=True
            vc=np.bincount(codes*D+target,minlength=(codes.max()+1)*D)
            duplicate=np.flatnonzero(eligible&(vc[codes*D+target]>1))
            if occupied[pool]<need:
                # Each duplicate is a possible occupancy release; cap per volume,
                # rather than opening every row sharing that Volume.
                ordered=duplicate[np.argsort(codes[duplicate],kind='stable')]
                boundaries=np.flatnonzero(np.diff(codes[ordered]))+1
                for rows in np.split(ordered,boundaries):
                    active[rows[np.argsort(p.live[rows],kind='stable')[:width]]]=True
            rows=np.flatnonzero(active)
            if not len(rows):continue
            model=PoolLayoutModel(p,pools,target,rows,pool,need)
            candidate,rec=model.solve(deadline,width=0 if width==4 else min(4,width));records.append(rec)
            if candidate is not None:target=candidate
        valid,_,reasons=p.validate(target,())
        if valid:break
    if not p.validate(target,())[0] and perf_counter()<deadline:
        target,repairs=repair_spread(p,target,deadline);records.append({'spread_swaps':repairs})
    valid,facts,reasons=p.validate(target,())
    H=facts['host'];V=facts['live']
    bad=np.flatnonzero((H<hl)|(H>hh)|(V<vl)|(V>vh))
    blocked=np.unique(p.pools[bad]).tolist()
    if 'domain_spreading' in reasons:
        blocked=sorted(set(blocked)|{int(r['pool']) for r in records if 'pool' in r})
    return (target if valid else None),{'seconds':perf_counter()-tick,'repairs':records,'terminal_valid':valid,
        'rejection_reasons':reasons,'blocked_pools':blocked,'additional_repair_copy_pages':int(p.live[retain&(target!=p.origin)].sum()),
        'actual_copy_pages':int(p.live[target!=p.origin].sum()),'selected_pool_copy_pages':int(p.live[~retain].sum())}
