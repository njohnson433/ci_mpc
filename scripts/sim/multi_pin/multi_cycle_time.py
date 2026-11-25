import sys,time,math,numpy as np
sys.path[:0]=["/home/njohnson/franka_ros2_ws/src/ci_mpc/scripts/sim/multi_pin","/home/njohnson/franka_ros2_ws/src/ci_mpc/ci_mpc_planner","/home/njohnson/franka_ros2_ws/src/ci_mpc/scripts/isaac"]
import push_c3plus as pc
from ci_mpc_planner.c3plus.c3plus import C3Options
from ci_mpc_planner.c3plus.controller import ControllerParams, SamplingC3
from ci_mpc_planner.c3plus.lcs import IPE,IPO,IQ,NX,ObjectGeometry,PlannerParams,quat_yaw
from ci_mpc_planner.c3plus.objects import make_object
def make(scope,stay,workers=4):
    cp=dict(n_samples_c3=4,g_scale=0.1,radius_lim=(0.28,0.78),pos_tol=0.005,ang_tol=0.2,repos_speed=0.1,yaw_symmetry=2*math.pi,w_Q=8000.0,w_Q_pos=5000.0,repos_height=0.04,progress_loops=64,progress_drop=0.1,buffer_distance=0.010,sample_clearance=0.008,sample_parts=(0,),z_push=0.008,seed=1,eval_workers=workers,multi_scope=scope,extra_stay=stay)
    cp.update(pc.DECLUTTER_CP)
    pp=PlannerParams(m_obj=0.0226,inertia=None,mu_ee=0.2,mu_ground=0.46,ee_radius=0.00307); pp.n_obstacle=0
    pp.quasi_dynamic,pp.ground_model,pp.ls_v_nom=True,"limit_surface",0.1
    o=C3Options(N=pc.DECLUTTER_N,admm_iter=8,rho_scale=1.73); o.x_from_rollout=True
    g=ObjectGeometry(make_object("pin",0.0226),pp.n_ground)
    c=SamplingC3(g,pp,o,ControllerParams(**cp)); c.set_extras([ObjectGeometry(make_object("pin",0.0226),pp.n_ground) for _ in range(2)])
    c.reset_goal(np.array([0.45,-0.04]),0.0); c.mode="c3"; o.u_xy_max,o.u_z_max=0.14*pp.dt,0.003
    return c,g
def main():
    for scope,stay in (("all",0.0),("current",0.0),("current",1.0)):
        c,g=make(scope,stay)
        x=np.zeros(NX+26); x[IQ]=quat_yaw(0.0); x[IPO]=[0.45,0.0,g.h]; x[IPE]=[0.4475,0.0085,0.008]
        for b,(px,py,yw) in enumerate(((0.47,-0.025,1.2),(0.42,-0.03,0.3))):
            o_=NX+13*b; x[o_:o_+4]=quat_yaw(yw); x[o_+4:o_+7]=[px,py,g.h]
        ts=[]
        for k in range(6):
            t0=time.time(); cmd=c.step(x,1.0+0.07*k); ts.append(1e3*(time.time()-t0))
        print(f"multi_scope {scope:7s} extra_stay {stay}: step ms {np.round(ts[1:],0)} median {np.median(ts[1:]):.0f}")
        c.pool.shutdown(wait=False,cancel_futures=True)

if __name__ == '__main__':
    main()
