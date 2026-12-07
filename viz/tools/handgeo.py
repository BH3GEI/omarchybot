"""print the hand's geoms in the gripper_frame_link (tcp) frame: what is drawn where (to design the orbit-view mount)"""
import sys,numpy as np,mujoco
m=mujoco.MjModel.from_binary_path(sys.argv[1]);d=mujoco.MjData(m);mujoco.mj_forward(m,d)
F=m.body('gripper_frame_link').id;Rf=d.xmat[F].reshape(3,3);pf=d.xpos[F]
L=lambda p:Rf.T@(p-pf)
for b in ('wrist_link','gripper_link','gripper_frame_link','rf_fixed_b','rf_moving_b','moving_jaw_so101_v1_link'):
    try:bid=m.body(b).id
    except KeyError:continue
    print('body',b,'origin(tcp frame)',np.round(L(d.xpos[bid])*1000,1))
    for g in range(m.ngeom):
        if m.geom_bodyid[g]!=bid:continue
        nm=m.geom(g).name;mesh=m.mesh(m.geom_dataid[g]).name if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH else ''
        c=L(d.geom_xpos[g]);R=Rf.T@d.geom_xmat[g].reshape(3,3)
        if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
            mid=m.geom_dataid[g];v=m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]];w=(R@v.T).T+c
        else:
            s=m.geom_size[g];w=np.array([c+R@(np.array([i,j,k])*s) for i in (-1,1) for j in (-1,1) for k in (-1,1)])
        print(f'  #{g:3d} {nm or mesh:28s} grp {m.geom_group[g]} con {m.geom_contype[g]}/{m.geom_conaffinity[g]} rgba {np.round(m.geom_rgba[g],2)} mat {m.geom_matid[g]} aabb mm',np.round(w.min(0)*1000,0),np.round(w.max(0)*1000,0))
