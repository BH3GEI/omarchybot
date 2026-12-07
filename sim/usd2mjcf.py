"""Convert a NVIDIA SimReady asset (OpenUSD, CC-BY-4.0) into a MuJoCo body fragment.

    .venv/bin/python usd2mjcf.py simready_raw/<asset>  [--mass KG]  -> assets/simready/<asset>/{*.obj,*.png,asset.json}

Each PhysicsRigidBodyAPI prim becomes one body: its meshes are written as OBJ (meters, body frame, with UVs),
the albedo texture is copied, and mass/COM come from the USD physics attributes (MuJoCo variant). Revolute and
prismatic USD joints become hinge/slide joints with limits. twin.py reads asset.json and builds the bodies.
"""
import json,shutil,sys,math,argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Gf

def xf(prim):
    m=UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default());return np.array(m).T  # column-vector 4x4

def tri(mesh):
    cnt=mesh.GetFaceVertexCountsAttr().Get();idx=np.array(mesh.GetFaceVertexIndicesAttr().Get());out=[];k=0
    for c in cnt:
        out+=[(k,k+j,k+j+1) for j in range(1,c-1)];k+=c
    return idx,np.array(out)   # corner -> vertex index, triangles as corner indices

def albedo(prim,root):
    mat=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if not mat:return None,None
    for p in Usd.PrimRange(mat.GetPrim()):
        sh=UsdShade.Shader(p)
        if not sh:continue
        for i in sh.GetInputs():
            v=i.Get();n=i.GetBaseName().lower()
            if isinstance(v,Gf.Vec3f) and ('diffuse' in n or 'albedo' in n or 'base_color' in n or 'basecolor' in n):col=list(v)
            else:col=None
            if hasattr(v,'resolvedPath') and ('diffuse' in n or 'albedo' in n or 'base' in n) and v.resolvedPath:return v.resolvedPath,None
            if col:return None,col
    return None,None

def main():
    ap=argparse.ArgumentParser();ap.add_argument('src');ap.add_argument('--out',default='assets/simready');a=ap.parse_args()
    src=Path(a.src);name=src.name;usd=next((src/'simready_usd').glob('sm_*.usd*'))
    st=Usd.Stage.Open(str(usd));vs=st.GetDefaultPrim().GetVariantSets()
    for n in vs.GetNames():vs.GetVariantSet(n).SetVariantSelection('Enabled' if n=='MuJoCo' else 'Disabled')
    up=UsdGeom.GetStageUpAxis(st);mpu=UsdGeom.GetStageMetersPerUnit(st)
    assert up=='Z',up
    out=Path(a.out)/name;shutil.rmtree(out,ignore_errors=True);out.mkdir(parents=True)
    bodies={};joints=[]
    prims=list(Usd.PrimRange(st.GetPseudoRoot(),Usd.TraverseInstanceProxies()))
    rb=[p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    for b in rb:
        T=xf(b);T[:3,3]*=mpu;Ti=np.linalg.inv(T);parts=[];mass=0.0;com=np.zeros(3)
        for p in Usd.PrimRange(b,Usd.TraverseInstanceProxies()):
            if p.GetTypeName()!='Mesh':continue
            m=UsdGeom.Mesh(p);P=np.array(m.GetPointsAttr().Get(),float)
            W=xf(p);W[:3,3]*=mpu;Pw=(W[:3,:3]@P.T).T*mpu+W[:3,3];Pb=(Ti[:3,:3]@Pw.T).T+Ti[:3,3]
            corner,tris=tri(m)
            st_pv=UsdGeom.PrimvarsAPI(p).GetPrimvar('st')
            uv=None
            if st_pv and st_pv.HasValue():
                uvv=np.array(st_pv.ComputeFlattened(),float);interp=st_pv.GetInterpolation()
                uv=uvv if interp=='faceVarying' else (uvv[corner] if interp=='vertex' else None)
            fn=f'{p.GetName()}_{len(parts)}.obj'
            with open(out/fn,'w') as f:
                # one OBJ vertex per face corner keeps faceVarying UVs exact; MuJoCo merges as needed
                for c in range(len(corner)):f.write('v %.6f %.6f %.6f\n'%tuple(Pb[corner[c]]))
                if uv is not None:
                    for c in range(len(corner)):f.write('vt %.6f %.6f\n'%tuple(uv[c]))
                for t in tris:
                    t=t+1;f.write(('f %d/%d %d/%d %d/%d\n'%(t[0],t[0],t[1],t[1],t[2],t[2])) if uv is not None else ('f %d %d %d\n'%tuple(t)))
            tex,col=albedo(p,src)
            if tex:shutil.copy(tex,out/Path(tex).name);tex=Path(tex).name
            ma=p.GetAttribute('physics:mass').Get() or 0.0
            cm=p.GetAttribute('physics:centerOfMass').Get()
            if ma>0 and cm is not None:
                cw=(W[:3,:3]@np.array(cm,float))*mpu+W[:3,3];cb=Ti[:3,:3]@cw+Ti[:3,3];com=(com*mass+cb*ma)/(mass+ma);mass+=ma
            parts.append({'mesh':fn,'texture':tex,'rgb':col})
        bodies[str(b.GetPath())]={'name':b.GetName(),'pos':T[:3,3].tolist(),'R':T[:3,:3].tolist(),'mass':mass,'com':com.tolist(),'parts':parts}
    owner=lambda path:next((k for k in sorted(bodies,key=len,reverse=True) if str(path).startswith(k)),None)
    for p in prims:
        t=p.GetTypeName()
        if t not in('PhysicsRevoluteJoint','PhysicsPrismaticJoint'):continue
        g=lambda n:p.GetAttribute(n).Get()
        b0=owner(p.GetRelationship('physics:body0').GetTargets()[0]);b1=owner(p.GetRelationship('physics:body1').GetTargets()[0])
        B0=bodies[b0];R0=np.array(B0['R']);p0=np.array(B0['pos'])
        q=g('physics:localRot0');qr=Rotation.from_quat([*q.GetImaginary(),q.GetReal()]).as_matrix()
        ax=np.eye(3)['XYZ'.index(g('physics:axis'))]
        aw=R0@(qr@ax);anchor_w=R0@(np.array(g('physics:localPos0'),float)*mpu)+p0
        B1=bodies[b1];R1=np.array(B1['R']);p1=np.array(B1['pos'])
        lo,hi=g('physics:lowerLimit'),g('physics:upperLimit')
        rev=t=='PhysicsRevoluteJoint'
        joints.append({'type':'hinge' if rev else 'slide','parent':B0['name'],'child':B1['name'],'name':p.GetName(),
                       'pos':(R1.T@(anchor_w-p1)).tolist(),'axis':(R1.T@aw).tolist(),
                       'range':[math.radians(lo),math.radians(hi)] if rev else [lo*mpu,hi*mpu]})
    lic=src/'.metadata'/'LICENSE.txt'
    if lic.exists():shutil.copy(lic,out/'LICENSE.txt')
    meta={'asset':name,'source':'https://huggingface.co/datasets/nvidia/simready-assets/tree/main/'+name,'license':'CC-BY-4.0',
          'bodies':list(bodies.values()),'joints':joints}
    json.dump(meta,open(out/'asset.json','w'),indent=1)
    print(name,[(b['name'],round(b['mass'],3),len(b['parts'])) for b in bodies.values()],[(j['type'],j['child']) for j in joints])
if __name__=='__main__':main()
