"""Assignment 3 Task 7: Gaussian marker localization error simulation.
Acceptance: 95th-percentile Euclidean TRE <= 3 mm.
True MRI and robot home frames coincide; all distances are in mm.
"""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from geometry import transform_point
from mri_to_robot_transform import M_ROBOT, mri_to_robot
from maximum_targeting_error import MAX_TRE_MM
from workspace import PROSTATE_RADIUS_MM, PROSTATE_OFFSET_MM, workspace_limits
from inverse_kinematics import inverse_kinematics, forward_kinematics

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data'
FIGURE_DIR = ROOT / 'figures'
PROSTATE_CENTER = np.array([0., -PROSTATE_OFFSET_MM, 55.])
RADIUS = PROSTATE_RADIUS_MM
TRE_LIMIT = float(MAX_TRE_MM)
SEARCH_SEED, SWEEP_SEED, VALIDATION_SEED = 3307, 3308, 3309
SEARCH_TRIALS, SWEEP_TRIALS, VALIDATION_TRIALS = 3000, 20000, 50000
GRID_RESOLUTIONS = (10., 5., 2.5)
LOCAL_RESOLUTIONS = (1., .5)
SIGMA_STEP, SIGMA_TOLERANCE = .1, .001
SEARCH_SIGMA = 1.

def standard_noise(n, seed):
    return np.random.default_rng(seed).standard_normal((n, 3, 3))

def registration_transforms(sigma, noise):
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError('Invalid sigma')
    noise = np.asarray(noise)
    if noise.ndim != 3 or noise.shape[1:] != (3,3):
        raise ValueError('Expected (n,3,3) noise')
    return np.array([mri_to_robot(M_ROBOT + sigma * e) for e in noise])

def targeting_errors(points, transforms):
    points = np.atleast_2d(points)
    delta = np.einsum('nij,pj->npi', transforms[:,:3,:3]-np.eye(3), points)
    return np.linalg.norm(delta + transforms[:,None,:3,3], axis=2)

def inside_workspace(points):
    return np.linalg.norm(np.asarray(points)-PROSTATE_CENTER, axis=-1) <= RADIUS+1e-9

def workspace_grid(step):
    if step <= 0: raise ValueError('Invalid spacing')
    a = np.arange(-RADIUS, RADIUS+1e-9, step)
    p = np.stack(np.meshgrid(a,a,a,indexing='ij'),axis=-1).reshape(-1,3)+PROSTATE_CENTER
    return p[inside_workspace(p)]

def sphere_surface(step):
    n = max(100, int(np.ceil(4*np.pi*RADIUS**2/step**2)))
    i = np.arange(n); z = 1-2*(i+.5)/n; phi = np.pi*(3-np.sqrt(5))*i
    r = np.sqrt(1-z*z)
    return PROSTATE_CENTER+RADIUS*np.column_stack((r*np.cos(phi),r*np.sin(phi),z))

def workspace_candidates(step):
    return np.vstack((workspace_grid(step),sphere_surface(step),PROSTATE_CENTER))

def local_candidates(point, step):
    a = np.arange(-3,4)*step
    p = np.stack(np.meshgrid(a,a,a,indexing='ij'),axis=-1).reshape(-1,3)+point-PROSTATE_CENTER
    p *= np.minimum(1,RADIUS/np.maximum(np.linalg.norm(p,axis=1),1e-15))[:,None]
    return np.vstack((point,p+PROSTATE_CENTER))

def check_target_reachability(point):
    if not inside_workspace(point): raise ValueError('Outside workspace')
    joints = inverse_kinematics(point)
    limits = workspace_limits(55.)
    for value,key in zip(joints,('translation_mm','rotation_deg','depth_mm')):
        lo,hi=limits[key]
        if not lo-1e-8 <= value <= hi+1e-8: raise ValueError(key)
    np.testing.assert_allclose(forward_kinematics(*joints),point,atol=1e-8,rtol=0)
    return joints

def workspace_scores(points, transforms):
    return np.concatenate([np.percentile(targeting_errors(points[i:i+64],transforms),95,axis=0) for i in range(0,len(points),64)])

def search_workspace(transforms):
    history=[]; extrema=None
    for stage,steps in [('global',GRID_RESOLUTIONS),('local',LOCAL_RESOLUTIONS)]:
        for step in steps:
            if stage=='global':
                p=workspace_candidates(step)
            else:
                p=np.vstack([local_candidates(x,step) for x in extrema])
            if extrema is not None: p=np.vstack((p,extrema))
            q=workspace_scores(p,transforms); ids=[np.argmin(q),np.argmax(q)]
            new=p[ids]; row={'stage':stage,'resolution_mm':step,'candidate_count':len(p)}
            for i,name in enumerate(('best','worst')):
                row.update({f'{name}_{axis}_mm':float(v) for axis,v in zip('xyz',new[i])})
                row[f'{name}_p95_mm']=float(q[ids[i]])
                if extrema is not None:
                    row[f'{name}_location_change_mm']=float(np.linalg.norm(new[i]-extrema[i]))
                    row[f'{name}_p95_change_mm']=abs(row[f'{name}_p95_mm']-history[-1][f'{name}_p95_mm'])
            history.append(row); extrema=new
            print(row,flush=True)
    for p in extrema: check_target_reachability(p)
    return extrema[0],extrema[1],history

def tre_statistics(e):
    return {'mean_tre_mm':float(np.mean(e)),'median_tre_mm':float(np.median(e)), 'rms_tre_mm':float(np.sqrt(np.mean(e**2))), 'p95_tre_mm':float(np.percentile(e,95)), 'max_observed_tre_mm':float(np.max(e)), 'success_probability':float(np.mean(e<=TRE_LIMIT))}

def evaluate_sigma(sigma,points,noise):
    e=targeting_errors(points,registration_transforms(sigma,noise)); row={'sigma_mm':float(sigma),'trials':len(noise)}
    for i,name in enumerate(('best','worst')):
        row.update({f'{name}_{k}':v for k,v in tre_statistics(e[:,i]).items()})
        row[f'{name}_pass']=row[f'{name}_p95_tre_mm']<=TRE_LIMIT
    row['both_pass']=row['best_pass'] and row['worst_pass']
    return row

def gaussian_sweep(points,noise):
    rows=[]; failures={}
    for i in range(int(10/SIGMA_STEP)+1):
        row=evaluate_sigma(round(i*SIGMA_STEP,10),points,noise); rows.append(row)
        print('Sweep',row['sigma_mm'],row['best_p95_tre_mm'],row['worst_p95_tre_mm'],flush=True)
        for k in ('best','worst','both'):
            if not row[k+'_pass']: failures.setdefault(k,row['sigma_mm'])
        if len(failures)==3: return rows,failures
    raise RuntimeError('No threshold found within sweep')

def refine_boundary(points,noise,first_failure,criterion):
    lo=max(0,first_failure-SIGMA_STEP); hi=first_failure; key=criterion+'_pass'
    a=evaluate_sigma(lo,points,noise); b=evaluate_sigma(hi,points,noise); history=[a,b]
    if not a[key] or b[key]: raise RuntimeError('Invalid bracket')
    while hi-lo>SIGMA_TOLERANCE:
        mid=(lo+hi)/2; r=evaluate_sigma(mid,points,noise); history.append(r)
        if r[key]: lo,a=mid,r
        else: hi,b=mid,r
    return {'maximum_passing_sigma_mm':lo,'minimum_failing_sigma_mm':hi,'bracket_width_mm':hi-lo,'passing_result':a,'failing_result':b,'history':history}

def wilson_interval(k,n):
    p=k/n; z=1.95996398454; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return float(max(0,c-h)),float(min(1,c+h))

def validate_sigma(sigma,points,noise):
    e=targeting_errors(points,registration_transforms(sigma,noise)); out={'sigma_mm':sigma,'trials':len(noise)}
    for i,name in enumerate(('best','worst')):
        s=tre_statistics(e[:,i]); s['success_ci_lower'],s['success_ci_upper']=wilson_interval(np.sum(e[:,i]<=TRE_LIMIT),len(e)); s['pass']=s['p95_tre_mm']<=TRE_LIMIT; out[name]=s
    out['both_pass']=out['best']['pass'] and out['worst']['pass']; return out

def validate_workspace(sigma,points,noise):
    p=np.vstack((workspace_candidates(GRID_RESOLUTIONS[-1]),points)); q=workspace_scores(p,registration_transforms(sigma,noise)); i,j=np.argmin(q),np.argmax(q)
    return {'sigma_mm':sigma,'trials':len(noise),'candidate_count':len(p),'best_target_mm':p[i].tolist(),'worst_target_mm':p[j].tolist(),'best_p95_tre_mm':float(q[i]),'worst_p95_tre_mm':float(q[j]),'sampled_workspace_pass':bool(q[j]<=TRE_LIMIT)}

def write_csv(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False))

def plot_results(rows,history,points,transforms,boundaries):
    for metric,filename,ylabel in [('p95_tre_mm','targeting_error_simulation.png','95th-percentile TRE (mm)'),('success_probability','targeting_success_probability.png','Probability of TRE <= 3 mm')]:
        fig,ax=plt.subplots(figsize=(8,5))
        for name in ('best','worst'):
            ax.plot([r['sigma_mm'] for r in rows],[r[name+'_'+metric] for r in rows],'o-',label=name)
            if metric=='p95_tre_mm': ax.plot([r['sigma_mm'] for r in rows],[r[name+'_mean_tre_mm'] for r in rows],'--',label=name+' mean')
        ax.axhline(TRE_LIMIT if metric=='p95_tre_mm' else .95,ls=':',color='red',label='Acceptance limit')
        ax.set(xlabel='Marker noise sigma (mm)',ylabel=ylabel,title='Task 7: '+ylabel); ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(FIGURE_DIR/filename,dpi=200); plt.close(fig)
    fig,ax=plt.subplots(); x=np.arange(len(history))
    for name in ('best','worst'): ax.plot(x,[r[name+'_p95_mm'] for r in history],'o-',label=name)
    ax.set_xticks(x,[f"{r['stage']}\n{r['resolution_mm']:g} mm" for r in history]); ax.set(ylabel='P95 TRE (mm)',title='Workspace resolution check'); ax.legend(); fig.tight_layout(); fig.savefig(FIGURE_DIR/'targeting_error_convergence.png',dpi=200); plt.close(fig)
    p=workspace_grid(5); q=workspace_scores(p,transforms); fig=plt.figure(); ax=fig.add_subplot(projection='3d'); sc=ax.scatter(*p.T,c=q,s=10); fig.colorbar(sc,ax=ax,label='P95 TRE (mm)',shrink=.7)
    for name,point in zip(('Best','Worst'),points): ax.scatter(*point,marker='*',s=130,label=name)
    ax.scatter(*M_ROBOT.T,marker='^',label='Markers'); ax.set(xlabel='x (mm)',ylabel='y (mm)',zlabel='z (mm)',title='Workspace TRE at sigma = 1 mm'); ax.legend(); fig.tight_layout(); fig.savefig(FIGURE_DIR/'targeting_error_workspace.png',dpi=200); plt.close(fig)

def run_verification():
    n=standard_noise(20,SEARCH_SEED); f=registration_transforms(0,n)
    np.testing.assert_allclose(targeting_errors(PROSTATE_CENTER,f),0,atol=1e-9)
    check_target_reachability(PROSTATE_CENTER)
    assert TRE_LIMIT==3

def main():
    DATA_DIR.mkdir(exist_ok=True); FIGURE_DIR.mkdir(exist_ok=True); run_verification()
    print('Acceptance: P95 Euclidean TRE <= 3 mm',flush=True)
    f=registration_transforms(SEARCH_SIGMA,standard_noise(SEARCH_TRIALS,SEARCH_SEED)); best,worst,h=search_workspace(f); points=np.array([best,worst]); noise=standard_noise(SWEEP_TRIALS,SWEEP_SEED)
    rows,fail=gaussian_sweep(points,noise); b={k:refine_boundary(points,noise,v,k) for k,v in fail.items()}; lo=b['both']['maximum_passing_sigma_mm']; hi=b['both']['minimum_failing_sigma_mm']
    vn=standard_noise(VALIDATION_TRIALS,VALIDATION_SEED); validation={}; validated=None
    for name,sigma in [('zero',0.),('passing_boundary',lo),('failing_boundary',hi),('five_percent_margin',.95*lo)]:
        v=validate_sigma(sigma,points,vn); validation[name]=v
        if name in ('passing_boundary','five_percent_margin'):
            v['workspace']=validate_workspace(sigma,points,vn[:SEARCH_TRIALS]);
            if validated is None and v['both_pass'] and v['workspace']['sampled_workspace_pass']: validated=sigma
    summary={'criterion':'95th-percentile Euclidean TRE <= 3 mm','best_target_mm':best.tolist(),'worst_target_mm':worst.tolist(),'estimated_maximum_sigma_mm':lo,'first_failing_sigma_mm':hi,'validated_candidate_sigma_mm':validated,'boundaries':b,'resolution_history':h,'validation':validation,'seeds':[SEARCH_SEED,SWEEP_SEED,VALIDATION_SEED],'limitations':['Finite spatial sampling and Monte Carlo trials','Numerical bracket is not a confidence interval','Marker noise only; ideal motion','Extrema may vary with sigma']}
    write_csv(DATA_DIR/'task7_workspace_search.csv',h); write_csv(DATA_DIR/'task7_sigma_sweep.csv',rows); write_csv(DATA_DIR/'task7_boundary_refinement.csv',[{'criterion':k,**r} for k,v in b.items() for r in v['history']]); write_csv(DATA_DIR/'task7_validation.csv',[{'case':k,'location':name,'sigma_mm':v['sigma_mm'],**v[name]} for k,v in validation.items() for name in ('best','worst')]); write_json(DATA_DIR/'task7_summary.json',summary); plot_results(rows,h,points,f,b)
    print(json.dumps({k:summary[k] for k in ('best_target_mm','worst_target_mm','estimated_maximum_sigma_mm','first_failing_sigma_mm','validated_candidate_sigma_mm')},indent=2))

if __name__=='__main__': main()
