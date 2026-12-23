#!/usr/bin/env python3
"""Dartpult V4.6: standalone Blender 5.3.1 Cycles generator + evaluated mesh PLY export.
No external assets. Run:
blender -b --python dart_generator_v4_6.py -- --out ./train --split train --count 1000 --no-ply
blender -b --python dart_generator_v4_6.py -- --out ./abnahme --count 100 --no-render
Changes against V4.5 (reasons and numbers: blender/README.md):
 1 fibres bundled into two curve objects, orphaned data purged per scene
 2 every tenth scene without darts (--empty-every, 0 = never)
 3 visible foot point of the tip exported, visibility in three levels
 4 tips keep clear of wires, darts keep clear of each other (flights excluded)
 5 board upright: 20 centred at the top (V4.5 was turned 9 degrees clockwise)
 6 separate seed ranges for training and control (--split)
Geometry: binary little-endian PLY, WORLD-space millimetres, triangle faces,
with deterministic contiguous vertex/triangle ranges in *_geometry.json.
Training release always BLOCKED pending independent geometry validation.
"""
import bpy, math, random, json, os, sys, glob, struct, hashlib, argparse, time
from mathutils import Vector, Matrix, Quaternion
from bpy_extras.object_utils import world_to_camera_view
W,H=1080,1920
ORDER=[20,1,18,4,13,6,10,15,2,17,3,19,7,16,8,11,14,9,12,5]
R=[6.35,15.9,99.,107.,162.,170.]
PAIRS=['5/20','13/6','17/3','8/11','1/18','19/7']
TURN=math.pi/20                      # half a sector: 20 centred at the top
SPLITS={'train':100_000_000,'control':200_000_000};SPLIT_SIZE=1_000_000
WIRE_RESERVE=.1;DART_RESERVE=.3      # mm beyond touching
VIS_HEIGHTS=(1.,2.,4.)               # mm above the board along the tip
def args():
 p=argparse.ArgumentParser();p.add_argument('--out',default='./out_v4_6');p.add_argument('--count',type=int,default=1)
 p.add_argument('--seed',type=int);p.add_argument('--samples',type=int,default=32)
 p.add_argument('--passes',action='store_true');p.add_argument('--controls',type=int,default=5)
 p.add_argument('--split',choices=sorted(SPLITS));p.add_argument('--start',type=int,default=0,help='first scene index, to resume a run')
 p.add_argument('--empty-every',type=int,default=10);p.add_argument('--no-render',action='store_true');p.add_argument('--no-ply',action='store_true')
 a=p.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
 if a.split and a.seed is not None:p.error('--split sets the seed range, do not combine it with --seed')
 if a.start<0 or a.count<1 or a.empty_every<0:p.error('--start, --count or --empty-every out of range')
 if a.split and a.start+a.count>SPLIT_SIZE:p.error('seed range of a split is limited to %d scenes'%SPLIT_SIZE)
 if a.no_render and a.passes:p.error('--passes needs rendering')
 a.seed=SPLITS[a.split] if a.split else (20261223 if a.seed is None else a.seed)
 return a
def mat(name,color,rough=.85,metal=0,texture=False):
 m=bpy.data.materials.new(name);m.diffuse_color=(*color,1);m.use_nodes=True
 bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*color,1)
 bs.inputs['Roughness'].default_value=rough;bs.inputs['Metallic'].default_value=metal
 if texture:
  n=m.node_tree.nodes;l=m.node_tree.links;t=n.new('ShaderNodeTexNoise');t.inputs['Scale'].default_value=130
  bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.4;bump.inputs['Distance'].default_value=.24
  l.new(t.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs['Normal'],bs.inputs['Normal'])
 return m
def mesh(name,vs,fs,m,idx=1):
 me=bpy.data.meshes.new(name);me.from_pydata(vs,[],fs);me.update();ob=bpy.data.objects.new(name,me)
 bpy.context.collection.objects.link(ob);me.materials.append(m);ob.pass_index=idx;return ob
def cyl(name,a,b,r,m,idx=0,vertices=20):
 a,b=Vector(a),Vector(b);d=b-a
 bpy.ops.mesh.primitive_cone_add(vertices=vertices,radius1=r,radius2=r,depth=d.length,location=(a+b)*.5)
 ob=bpy.context.object;ob.name=name;ob.rotation_euler=d.to_track_quat('Z','Y').to_euler();ob.data.materials.append(m);ob.pass_index=idx
 for f in ob.data.polygons:f.use_smooth=True
 return ob
def wire(name,pts,width,m,idx=2):
 cu=bpy.data.curves.new(name,'CURVE');cu.dimensions='3D';cu.bevel_depth=width/2;cu.bevel_resolution=3
 s=cu.splines.new('POLY');s.points.add(len(pts)-1)
 for p,v in zip(s.points,pts):p.co=(*v,1)
 ob=bpy.data.objects.new(name,cu);bpy.context.collection.objects.link(ob);cu.materials.append(m);ob.pass_index=idx;return ob
def bundle(name,segments,width,m,idx=1):
 """Many two-point curves in ONE object: thousands of single objects make Blender slower with every scene."""
 cu=bpy.data.curves.new(name,'CURVE');cu.dimensions='3D';cu.bevel_depth=width/2;cu.bevel_resolution=3
 for a,b in segments:
  s=cu.splines.new('POLY');s.points.add(1);s.points[0].co=(*a,1);s.points[1].co=(*b,1)
 ob=bpy.data.objects.new(name,cu);bpy.context.collection.objects.link(ob);cu.materials.append(m);ob.pass_index=idx;return ob
def segment_distance(p1,q1,p2,q2):
 d1,d2,r=q1-p1,q2-p2,p1-p2;a,e,f,c,b=d1.dot(d1),d2.dot(d2),d2.dot(r),d1.dot(r),d1.dot(d2);den=a*e-b*b
 s=min(1,max(0,(b*f-c*e)/den)) if den>1e-9 else 0.;t=(b*s+f)/e
 if t<0:t=0.;s=min(1,max(0,-c/a))
 elif t>1:t=1.;s=min(1,max(0,(b-c)/a))
 return ((p1+d1*s)-(p2+d2*t)).length
def dart_body(contact,axis,depth,diam,blen,br,tail):
 """Tip, barrel (with grips) and shaft as capsules. Flights are left out on purpose."""
 s=contact+axis*30;e=s+axis*blen
 return [(contact-axis*depth,s,diam/2),(s,e,br+.08),(e,e+axis*tail,1.45)]
def bodies_touch(a,b):return any(segment_distance(p,q,u,v)<r1+r2+DART_RESERVE for p,q,r1 in a for u,v,r2 in b)
def foot_label(sc,cam,contact,axis,radius):
 """Where the tip visibly enters the board: camera side of the tip at the height of the contact.
 In the image this point lies on the centre line of the tip, at its visible end."""
 n=cam.location-contact;n=(n-axis*n.dot(axis)).normalized()  # camera side of the tip, square to its axis
 shift=(n-axis*(n.z/axis.z))*radius;p=contact+shift;offset=shift.length
 return {'foot_mm':list(p),'foot_pixel':px(sc,cam,p),'foot_offset_mm':offset}
def tip_visibility(sc,deps,eye,contact,axis,radius,owned,j):
 """Rays to the camera side of the tip at three heights: all free = visible, none = hidden, else partial."""
 blockers=[]
 for h in VIS_HEIGHTS:
  m=contact+axis*h;n=eye-m;n=(n-axis*n.dot(axis)).normalized();d=m+n*(radius+.05)-eye
  hit,p,_,_,obj,_=sc.ray_cast(deps,eye,d.normalized(),distance=d.length-.05)
  blockers.append(None if not hit else 'own_dart' if obj.name in owned[j] else 'other_dart' if any(obj.name in g for g in owned) else 'scene_geometry')
 blocked=sum(b is not None for b in blockers)
 return {'visibility':'visible' if not blocked else 'hidden' if blocked==len(VIS_HEIGHTS) else 'partial','visibility_blockers':blockers}
def polar(r,t,z=.15):return (r*math.cos(t),r*math.sin(t),z)
def angle(a,b):return math.atan2(math.sin(a-b),math.cos(a-b))
def classify(x,y,rad,edge,width):
 rr=math.hypot(x,y);t=math.atan2(y,x);rings=[rad(k,t) for k in range(6)]
 if any(abs(rr-r)<=width/2 for r in rings):return 'MISS',True
 if rr>rings[5]:return 'MISS',False
 if rr<rings[0]:return 'BULL',False
 if rr<rings[1]:return '25',False
 if min(abs(angle(t,edge(j,rr)))*rr for j in range(20))<=width/2:return 'MISS',True
 j=next((j for j in range(20) if 0<=((edge(j,rr)-t)%(2*math.pi))<((edge(j,rr)-edge((j+1)%20,rr))%(2*math.pi))),None)
 if j is None:raise RuntimeError('sector undefined')
 n=str(ORDER[j]);return ('T'+n if rings[2]<=rr<rings[3] else 'D'+n if rings[4]<=rr<rings[5] else n),False
def camera(distance,az,el,roll):
 pos=Vector((distance*math.sin(az)*math.cos(el),distance*math.sin(el),distance*math.cos(az)*math.cos(el)))
 bpy.ops.object.camera_add(location=pos);cam=bpy.context.object;f=(-pos).normalized()
 right=f.cross(Vector((0,1,0))).normalized();up=right.cross(f).normalized()
 rot=Matrix(((right.x,up.x,-f.x),(right.y,up.y,-f.y),(right.z,up.z,-f.z)))
 cam.rotation_euler=(rot.to_quaternion()@Quaternion((0,0,1),roll)).to_euler()
 cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=1390*36/W;cam.data.clip_end=4000
 return cam
def px(sc,cam,p):
 v=world_to_camera_view(sc,cam,Vector(p));return [v.x*W,(1-v.y)*H]
def configure_passes(sc,out,stem):
 vl=sc.view_layers[0];vl.use_pass_z=True;vl.use_pass_object_index=True
 tree=bpy.data.node_groups.new('GT_'+stem,'CompositorNodeTree');sc.compositing_node_group=tree
 rl=tree.nodes.new('CompositorNodeRLayers');rl.scene=sc;rl.layer=vl.name
 tree.interface.new_socket(name='Image',in_out='OUTPUT',socket_type='NodeSocketColor')
 output=tree.nodes.new('NodeGroupOutput');tree.links.new(rl.outputs['Image'],output.inputs['Image'])
 bpy.context.view_layer.update()
 for label,aliases in [('depth',('Depth','Z')),('object_id',('IndexOB','Object Index','ObjectIndex','Index OB'))]:
  names=[s.name for s in rl.outputs];selected=next((a for a in aliases if a in names),None)
  if selected is None:raise RuntimeError('Missing '+label+' pass, available: '+str(names))
  node=tree.nodes.new('CompositorNodeOutputFile');node.directory=os.path.abspath(out)
  node.file_name=stem+'_'+label+'_';node.format.media_type='IMAGE';node.format.file_format='OPEN_EXR';node.format.color_depth='32'
  node.file_output_items.new('FLOAT',label);tree.links.new(rl.outputs[selected],node.inputs[0])
def collect_passes(out,stem):
 result={}
 for label in ('depth','object_id'):
  paths=glob.glob(os.path.join(out,stem+'_'+label+'_*.exr'))
  if len(paths)!=1 or os.path.getsize(paths[0])<1000:raise RuntimeError('Missing/ambiguous EXR '+label+': '+str(paths))
  dest=os.path.join(out,stem+'_'+label+'.exr');os.replace(paths[0],dest);result[label]=os.path.basename(dest)
 return result

def geometry_category(ob):
 name=ob.name
 if name.startswith(('ring_wire','radial_wire')):return 'wire'
 if name.startswith('dart_point_'):return 'dart_tip'
 if name.startswith(('barrel_','grip_')):return 'barrel'
 if name.startswith('shaft_'):return 'shaft'
 if name.startswith('flight_'):return 'flight'
 if name.startswith(('board','sisal','bull')):return 'board_surface'
 return None

def export_geometry(out,stem,scene):
 """Export evaluated triangles, exact world-space coordinates, no bpy.ops exporters.
 PLY global face indices; JSON contiguous object ranges. Curves converted through depsgraph.
 """
 deps=bpy.context.evaluated_depsgraph_get();bpy.context.view_layer.update()
 records=[];vertices=[];faces=[]
 required={'board_surface','wire'}  # number of dart tips is checked in run(), empty scenes have none
 for ob in sorted(scene.objects,key=lambda o:o.name):
  category=geometry_category(ob)
  if category is None:continue
  evaluated=ob.evaluated_get(deps)
  try:
   tmp=bpy.data.meshes.new_from_object(evaluated,preserve_all_data_layers=True,depsgraph=deps)
   if tmp is None:raise RuntimeError('No evaluated mesh for '+ob.name)
   try:
    tmp.calc_loop_triangles()
    nv=len(tmp.vertices);nf=len(tmp.loop_triangles)
    if not nv or not nf:raise RuntimeError('Empty evaluated mesh '+ob.name)
    base=len(vertices);first_face=len(faces)
    matrix=evaluated.matrix_world.copy()
    local_verts=[tuple(matrix@v.co) for v in tmp.vertices]
    local_faces=[tuple(base+int(i) for i in tri.vertices) for tri in tmp.loop_triangles]
    vertices.extend(local_verts);faces.extend(local_faces)
    payload=hashlib.sha256()
    for v in local_verts:payload.update(struct.pack('<3d',*v))
    for f in local_faces:payload.update(struct.pack('<3I',*f))
    idx=int(ob.pass_index)
    records.append({'name':ob.name,'category':category,'object_id':idx,
                    'dart_index':idx-100 if idx>=100 else None,
                    'vertex_start':base,'vertex_count':nv,
                    'triangle_start':first_face,'triangle_count':nf,
                    'sha256':payload.hexdigest()})
   finally:bpy.data.meshes.remove(tmp)
  except Exception as e:raise RuntimeError('Geometry export failed for '+ob.name+': '+str(e)) from e
 if not required.issubset({r['category'] for r in records}):raise RuntimeError('Missing required geometry categories')
 ply_path=os.path.join(out,stem+'_geometry.ply')
 header=('ply\nformat binary_little_endian 1.0\ncomment world coordinates millimeters\n'
         f'element vertex {len(vertices)}\nproperty double x\nproperty double y\nproperty double z\n'
         f'element face {len(faces)}\nproperty list uchar uint vertex_indices\nend_header\n')
 with open(ply_path,'wb') as f:
  f.write(header.encode('ascii'))
  for v in vertices:f.write(struct.pack('<3d',*v))
  for face in faces:f.write(struct.pack('<B3I',3,*face))
 digest=hashlib.sha256()
 with open(ply_path,'rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
 manifest={'schema_version':'4.6','format':'binary_little_endian PLY triangles',
           'coordinate_system':'x right, y up, z toward thrower; mm',
           'ply_file':os.path.basename(ply_path),'ply_sha256':digest.hexdigest(),
           'vertex_count':len(vertices),'triangle_count':len(faces),'objects':records,
           'source':'evaluated Blender dependency graph; world-space triangulated geometry',
           'quality_gate':'EXPORT_COMPLETE_VALIDATION_PENDING'}
 manifest_path=os.path.join(out,stem+'_geometry.json')
 with open(manifest_path,'w',encoding='utf8') as f:json.dump(manifest,f,indent=2)
 # Basic independent-of-Blender file size and contiguous range checks.
 expected_size=len(header.encode('ascii'))+len(vertices)*24+len(faces)*13
 if os.path.getsize(ply_path)!=expected_size:raise RuntimeError('PLY size mismatch')
 if sum(o['vertex_count'] for o in records)!=len(vertices):raise RuntimeError('vertex range mismatch')
 if sum(o['triangle_count'] for o in records)!=len(faces):raise RuntimeError('triangle range mismatch')
 return {'ply':os.path.basename(ply_path),'manifest':os.path.basename(manifest_path),
         'ply_sha256':digest.hexdigest(),'vertex_count':len(vertices),'triangle_count':len(faces),
         'object_count':len(records),'dart_tip_count':sum(r['category']=='dart_tip' for r in records)}

def run():
 a=args();os.makedirs(a.out,exist_ok=True);report=[]
 for i in range(a.start,a.start+a.count):
  started=time.time();seed=a.seed+i;rng=random.Random(seed)
  bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
  sc=bpy.context.scene;sc.compositing_node_group=None;bpy.data.orphans_purge(do_recursive=True);sc.render.engine='CYCLES';sc.cycles.samples=a.samples;sc.cycles.seed=seed
  sc.render.resolution_x=W;sc.render.resolution_y=H;sc.render.resolution_percentage=100
  sc.render.image_settings.file_format='JPEG';sc.render.image_settings.quality=95
  sc.view_settings.view_transform='AgX';sc.view_settings.look='AgX - Medium High Contrast';sc.view_settings.exposure=.55
  world=sc.world or bpy.data.worlds.new('ambient');sc.world=world;world.use_nodes=True
  bg=world.node_tree.nodes.get('Background');bg.inputs['Color'].default_value=(.48,.5,.53,1);bg.inputs['Strength'].default_value=.5
  black=mat('dark sisal',(.07,.064,.06),texture=True);pale=mat('natural sisal',(.6,.52,.38),texture=True)
  red=mat('red sisal',(.45,.026,.025),texture=True);green=mat('green sisal',(.025,.29,.07),texture=True)
  steel=mat('steel',(.5,.52,.54),.3,.82);brass=mat('brass',(.49,.32,.13),.28,.8)
  rubber=mat('rubber',(.025,.026,.028));white=mat('numbers',(.84,.82,.72));wall=mat('wall',(.35,.36,.38),texture=True)
  flight=[mat('flight red',(.53,.025,.04)),mat('flight blue',(.03,.16,.5)),mat('flight ivory',(.79,.75,.66))]
  amp=[rng.uniform(.08,.85) for _ in range(6)];phase=[rng.uniform(0,2*math.pi) for _ in range(6)]
  bend=[rng.uniform(-.75,.75) for _ in range(20)];bp=[rng.uniform(0,2*math.pi) for _ in range(20)]
  width=rng.uniform(.6,1.6);height=rng.uniform(.6,1.4)
  def rad(k,t):return R[k]+amp[k]*(.58*math.sin(3*t+phase[k])+.42*math.sin(7*t-phase[k]))
  def edge(j,r):return math.pi/2+TURN-j*math.pi/10+bend[j]/max(10,r)*math.sin(math.pi*min(r,170)/170+bp[j])
  def wz(k,t):return height*(.82+.18*math.sin(5*t+phase[k]))
  def spoke_z(j,r):return height*(.82+.18*math.sin(.04*r+bp[j]))
  def wire_gap(contact,axis):
   """Smallest distance between tip axis and any wire centre line, over the height range of the wires."""
   best=99.
   for q in range(31):
    z=-.5+q*.1;p=contact+axis*((z-contact.z)/axis.z);rr=math.hypot(p.x,p.y);t=math.atan2(p.y,p.x)
    best=min(best,min(math.hypot(rr-rad(k,t),z-wz(k,t)) for k in range(6)))
    if 12<rr<175:best=min(best,min(math.hypot(angle(t,edge(j,rr))*rr,z-spoke_z(j,rr)) for j in range(20)))
   return best
  cyl('board',(0,0,-24),(0,0,-.7),221,rubber,1,128)
  mesh('wall',[(-1200,-1400,-30),(1200,-1400,-30),(1200,1400,-30),(-1200,1400,-30)],[(0,1,2,3)],wall,0)
  for j in range(20):
   for lo,hi,m in [(15.9,99,black if j%2==0 else pale),(99,107,red if j%2==0 else green),
                   (107,162,black if j%2==0 else pale),(162,170,red if j%2==0 else green)]:
    vs=[];fs=[];nr,nt=8,14
    for u in range(nr+1):
     nominal=lo+(hi-lo)*u/nr
     for v in range(nt+1):
      t0=edge(j,nominal);dt=(t0-edge((j+1)%20,nominal))%(2*math.pi);t=t0-dt*v/nt
      rr=(1-u/nr)*rad(R.index(lo),t)+(u/nr)*rad(R.index(hi),t);vs.append(polar(rr,t))
    for u in range(nr):
     for v in range(nt):
      q=u*(nt+1)+v;fs.append((q,q+1,q+nt+2,q+nt+1))
    mesh('sisal',vs,fs,m,1)
  for k,m in [(0,red),(1,green)]:
   vs=[];fs=[]
   for q in range(129):
    t=2*math.pi*q/128;vs.extend([polar(0 if k==0 else rad(0,t),t),polar(rad(k,t),t)])
   for q in range(128):fs.append((2*q,2*q+1,2*q+3,2*q+2))
   mesh('bull',vs,fs,m,1)
  for k in range(6):wire('ring_wire',[polar(rad(k,2*math.pi*q/360),2*math.pi*q/360,wz(k,2*math.pi*q/360)) for q in range(361)],width,steel)
  for j in range(20):wire('radial_wire',[polar(r,edge(j,r),spoke_z(j,r)) for r in [15.9+(171-15.9)*q/110 for q in range(111)]],width,steel)
  for j,n in enumerate(ORDER):
   t=math.pi/2+TURN-(j+.5)*math.pi/10;cu=bpy.data.curves.new('number','FONT');cu.body=str(n);cu.size=12;cu.align_x='CENTER';cu.align_y='CENTER'
   ob=bpy.data.objects.new('number_'+str(n),cu);bpy.context.collection.objects.link(ob);ob.location=polar(190,t,.5);cu.materials.append(white)
  holes=[]
  for q in range(rng.randint(110,220)):
   r=rng.uniform(18,168);t=rng.uniform(0,2*math.pi);p=polar(r,t,.16)
   cyl('puncture',p,(p[0],p[1],-.15),rng.uniform(.18,.48),black,1,6);holes.append([p[0],p[1]])
  fibres={'dark':[],'pale':[]}
  for q in range(6000):
   r=math.sqrt(rng.random())*169;t=rng.uniform(0,2*math.pi)
   if r<16:continue
   p=polar(r,t,.18);ln=rng.uniform(.12,.9)
   fibres['pale' if rng.random()<.28 else 'dark'].append((p,(p[0]+ln*math.cos(t+.7),p[1]+ln*math.sin(t+.7),.24)))
  bundle('fiber_dark',fibres['dark'],.045,black);bundle('fiber_pale',fibres['pale'],.045,pale)
  az=rng.choice((-1,1))*math.radians(rng.uniform(15,50));el=math.radians(rng.uniform(-10,25));roll=math.radians(rng.uniform(-5,5))
  cam=camera(rng.uniform(600,860),az,el,roll);sc.camera=cam;bpy.context.view_layer.update()
  def fits():return all(15<px(sc,cam,polar(205,2*math.pi*q/144))[0]<W-15 and 15<px(sc,cam,polar(205,2*math.pi*q/144))[1]<H-15 for q in range(144))
  while not fits():
   old=cam.location.length
   if old>=1200-1e-5:raise RuntimeError('Board cannot fit at 1200 mm')
   cam.location*=min(1200,old+25)/old;bpy.context.view_layer.update()
  for loc,power,size in [((-180,150,340),900,155),((220,110,330),820,210),((0,230,260),550,110)]:
   bpy.ops.object.light_add(type='AREA',location=loc);ob=bpy.context.object;ob.data.shape='DISK';ob.data.size=size
   ob.data.energy=power*rng.uniform(.85,1.15);ob.rotation_euler=(-ob.location).to_track_quat('-Z','Y').to_euler()
  darts=[];owned=[];bodies=[];cx=rng.uniform(-90,90);cy=rng.uniform(-90,90);cluster=rng.random()<.4
  n_darts=rng.randint(1,3)
  if a.empty_every and seed%a.empty_every==0:n_darts=0
  for j in range(n_darts):
   depth=rng.uniform(3,20);diam=rng.uniform(2.1,2.4);blen=rng.uniform(36,53);br=rng.uniform(2.8,3.8);tail_len=rng.uniform(30,46)
   for attempt in range(600):
    spread=5*(1+attempt/100)         # tight groups may need a little more room
    x,y=(cx+rng.gauss(0,spread),cy+rng.gauss(0,spread)) if cluster else (rng.uniform(-135,135),rng.uniform(-135,135))
    contact=Vector((x,y,.2));axis=Vector((rng.uniform(-.23,.23),rng.uniform(-.2,.2),1)).normalized()
    field,onwire=classify(x,y,rad,edge,width)
    if field=='MISS' or onwire or wire_gap(contact,axis)<(diam+width)/2+WIRE_RESERVE:continue
    body=dart_body(contact,axis,depth,diam,blen,br,tail_len)
    if not any(bodies_touch(body,other) for other in bodies):break
   else:raise RuntimeError('Could not place dart')
   bodies.append(body);own=set()
   def add(ob):own.add(ob.name);ob.pass_index=100+j
   add(cyl('dart_point_%d'%j,contact-axis*depth,contact+axis*30,diam/2,steel))
   start=contact+axis*30;end=start+axis*blen
   add(cyl('barrel_%d'%j,start,end,br,brass if j%2 else steel,vertices=32))
   for k in range(8):
    p=start+axis*(4+k*(blen-8)/8);add(cyl('grip_%d'%j,p-axis*.22,p+axis*.22,br+.08,steel,vertices=32))
   tail=end+axis*tail_len;add(cyl('shaft_%d'%j,end,tail,1.45,rubber))
   right=axis.cross(Vector((0,1,0))).normalized();up=axis.cross(right).normalized()
   for v in [right,-right,up,-up]:
    ob=mesh('flight_%d'%j,[tail-axis*4,tail+v*5,tail+axis*39+v*16,tail+axis*39],[(0,1,2,3)],flight[j%3],100+j)
    ob.modifiers.new('flight_thickness','SOLIDIFY').thickness=.2;own.add(ob.name)
   owned.append(own)
   darts.append({'contact_mm':list(contact),'contact_pixel':px(sc,cam,contact),**foot_label(sc,cam,contact,axis,diam/2),'field':field,'on_wire':onwire,
                 'embedded_depth_mm':depth,'point_diameter_mm':diam,'axis_toward_thrower':list(axis)})
  junctions={};junction_xyz={}
  for label in PAIRS:
   aa,bb=map(int,label.split('/'));j=next(j for j in range(20) if {ORDER[j],ORDER[(j-1)%20]}=={aa,bb})
   rr=170.
   for _ in range(20):rr=rad(5,edge(j,rr))
   t=edge(j,rr);p=polar(rr,t,wz(5,t));junction_xyz[label]=p;junctions[label]=px(sc,cam,p)
  bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();warnings=[]
  for j,d in enumerate(darts):
   d.update(tip_visibility(sc,deps,cam.location.copy(),Vector(d['contact_mm']),Vector(d['axis_toward_thrower']),d['point_diameter_mm']/2,owned,j))
  stem='image_%04d'%i
  # Export the *evaluated* geometry before control markers are added.
  geometry=None if a.no_ply else export_geometry(a.out,stem,sc)
  if geometry and geometry['dart_tip_count']!=len(darts):raise RuntimeError('Exported tips do not match the labels')
  built=time.time()
  if a.passes:configure_passes(sc,a.out,stem)
  if not a.no_render:sc.render.filepath=os.path.join(a.out,stem+'.jpg');bpy.ops.render.render(write_still=True)
  rendered=time.time()
  passfiles=collect_passes(a.out,stem) if a.passes else {}
  if a.passes:sc.compositing_node_group=None
  params={'amp':amp,'phase':phase,'bend':bend,'bp':bp,'width':width,'height':height}
  data={'schema_version':'4.6','seed':seed,'split':a.split,'scene_id':'%s-%d'%(a.split or 'free',seed),'empty':not darts,'rendered':not a.no_render,'blender_version':bpy.app.version_string,'render_engine':'CYCLES',
        'image_size_px':[W,H],'coordinate_system':'x right, y up, z toward thrower; mm',
        'camera':{'location_mm':list(cam.location),'rotation_euler_rad':list(cam.rotation_euler),'distance_mm':cam.location.length,
                  'azimuth_deg':math.degrees(az),'elevation_deg':math.degrees(el),'roll_deg':math.degrees(roll),'focal_length_px':1390},
        'ring_nominal_radii_mm':R,'ring_distortion_amplitude_mm':amp,'ring_distortion_phase_rad':phase,
        'radial_wire_bend_amplitude_mm':bend,'radial_wire_bend_phase_rad':bp,'wire_width_mm':width,'wire_height_mm':height,
        'old_punctures_mm':holes,'darts':darts,'double_outer_wire_junctions_px':junctions,
        'double_outer_wire_junctions_mm':{k:list(v) for k,v in junction_xyz.items()},
        'object_index_map':{'board':1,'wire':2,'darts':{str(j):100+j for j in range(len(darts))}},
        'passes_exported':bool(passfiles),'pass_files':passfiles,'geometry_export':geometry,
        'geometry_parameters_sha256':hashlib.sha256(json.dumps(params,sort_keys=True).encode()).hexdigest(),
        'quality_gate':{'geometric_projection':'INTERNAL_ONLY','exr_file_existence':'PASS' if a.passes else 'NOT_RUN',
                        'evaluated_geometry_export':'PASS' if geometry else 'NOT_RUN','mesh_intersections':'PLACEMENT_RULE','photorealism':'NOT_VERIFIED',
                        'dataset_release':'BLOCKED','warnings':warnings},
        'sources':'All models and textures procedural; no external assets.'}
  with open(os.path.join(a.out,stem+'.json'),'w') as f:json.dump(data,f,indent=2)
  if i-a.start<a.controls and not a.no_render:
   cyan=mat('cyan control',(.01,.95,.95));yellow=mat('yellow control',(1,.88,.02));over=[]
   for p in junction_xyz.values():
    bpy.ops.mesh.primitive_uv_sphere_add(segments=12,ring_count=8,radius=2.8,location=(p[0],p[1],3.5))
    ob=bpy.context.object;ob.data.materials.append(cyan);over.append(ob)
   for d in darts:
    p=d['contact_mm'];bpy.ops.mesh.primitive_uv_sphere_add(segments=12,ring_count=8,radius=3.3,location=(p[0],p[1],4))
    ob=bpy.context.object;ob.data.materials.append(yellow);over.append(ob)
   sc.render.filepath=os.path.join(a.out,'control_%04d.jpg'%i);bpy.ops.render.render(write_still=True)
   for ob in over:bpy.data.objects.remove(ob,do_unlink=True)
  report.append({'image':stem,'status':'SCENE_COMPLETE_RELEASE_BLOCKED','build_seconds':round(built-started,2),'render_seconds':round(rendered-built,2),'geometry':geometry,'pass_files':passfiles,'warnings':warnings})
  print('V4.6 scene completed',stem,'build %.1f s render %.1f s'%(built-started,rendered-built),flush=True)
 with open(os.path.join(a.out,'validation_report.json'),'w') as f:
  json.dump({'status':'SCENES_COMPLETE_RELEASE_BLOCKED','results':report},f,indent=2)
if __name__=='__main__':run()
