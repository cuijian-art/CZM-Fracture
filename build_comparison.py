"""Structured matching meshes, sloped at 45 degrees. SI-derived units: MPa, um, uN."""
from pathlib import Path
import math
from build_inputs import BASE,AUTHOR,instrument

CONFIGS = {'stress_uel':('CPS4',False), 'strain_uel':('CPE4',False),
           'solid_uel':('C3D8',False),'stress_native':('CPS4',True),
           'solid_native':('C3D8',True)}

def deck(bulk,native):
    dim = 3 if bulk=='C3D8' else 2
    nx, ny, nz = 4, 6, 2 if dim==3 else 0
    node = {}
    groups = {s:[] for s in ['LEFT','RIGHT','BOTTOM','BACK']}
    gap = 0.01 if native else 0.
    lines = ['*Heading','Dimensional comparison; reconstructed structured mesh','*Node']
    for g in range(2):
        for z in range(nz+1):
            for y in range(ny+1):
                h = y/float(ny)
                xi = 0.5 + h + (g-.5)*gap*math.sqrt(2)
                for x in range(nx+1):
                    s = x/float(nx)
                    coord = [xi*s if g==0 else xi+s*(2.-xi), h]
                    if nz: coord.append(z/float(nz))
                    n = len(node)+1
                    node[g,x,y,z]=n
                    lines += [str(n)+','+','.join('%.12g'%t for t in coord)]
                    if y==0: groups['BOTTOM'].append(n)
                    if z==0: groups['BACK'].append(n)
                    if g==0 and x==0: groups['LEFT'].append(n)
                    if g==1 and x==nx: groups['RIGHT'].append(n)
    lines += [f'*Element,type={bulk},elset=BULK']
    eid=0
    for g in range(2):
        for z in range(nz or 1):
            for y in range(ny):
                for x in range(nx):
                    eid+=1
                    conn=[node[g,x+dx,y+dy,z+dz] for dz in range(2 if nz else 1) for dx,dy in [(0,0),(1,0),(1,1),(0,1)]]
                    lines += [','.join(map(str,[eid]+conn))]
    if native:
        typ='COH3D8' if nz else 'COH2D4'
    else:
        typ='U1'
        lines += [f'*User Element,type=U1,nodes={8 if nz else 4},properties=9,coordinates={dim},variables={4 if nz else 2}', '1,2,3' if nz else '1,2']
    lines += [f'*Element,type={typ},elset=IFACE']
    for z in range(nz or 1):
        for y in range(ny):
            eid+=1
            if nz:
                conn=[node[g,nx if g==0 else 0,y+dy,z+dz] for g in range(2) for dy,dz in [(0,0),(1,0),(1,1),(0,1)]]
            else:
                conn=[node[0,nx,y+1,z],node[0,nx,y,z],node[1,0,y+(0 if native else 1),z],node[1,0,y+(1 if native else 0),z]]
            lines += [','.join(map(str,[eid]+conn))]
    if native:
        lines += ['*Cohesive Section,elset=IFACE,material=BOND,response=TRACTION SEPARATION, thickness=SPECIFIED','1.',
                  '*Material,name=BOND','*Elastic,type=TRACTION','1e7,1e7,1e7',
                  '*Damage Initiation,criterion=QUADS','100.,100.,100.',
                  '*Damage Evolution,type=ENERGY,mixed mode behavior=BK,power=2.','5.,5.,5.']
    else:
        lines += ['*UEL Property,elset=IFACE','3,1e7,1e7,100,100,5,5,2,','1.']
    lines += ['*Solid Section,elset=BULK,material=ELASTIC','1.' if not nz else ',','*Material,name=ELASTIC','*Elastic','200000.,0.3']
    for tag, members in groups.items():
        if tag=='BACK' and not nz: continue
        lines += [f'*Nset,nset={tag}']+[','.join(map(str,members[j:j+12])) for j in range(0,len(members),12)]
    lines += ['*Boundary','LEFT,1,1','BOTTOM,2,2']
    if nz: lines += ['BACK,3,3']
    lines += ['*Step,name=Loading,inc=10000,nlgeom=NO','*Static','0.0002,10.,1.e-8,0.12',
              '*Controls,parameters=field,field=displacement',',1.', '*Boundary','RIGHT,1,1,0.2','*Output,field,frequency=1','*Node Output','U,RF']
    if native: lines += ['*Element Output,elset=IFACE','SDEG']
    lines += ['*End Step']
    return '\n'.join(lines)+'\n'

if __name__=='__main__':
    dst = BASE/'inputs'
    for name,(bulk,native) in CONFIGS.items():
        (dst/(name+'.inp')).write_text(deck(bulk,native),encoding='ascii')
    source=instrument(AUTHOR.read_text(encoding='latin1'))
    marker='     +       LOGTIME,DELTAU(1),DELTAU(2),T(1),T(2),DAMAGE'
    source=source.replace(marker,marker+'''
          ELSE
            WRITE(7,'(A,3I7,6ES23.14)') 'CZMIP ',LOGEL,LOGINC,IP,
     +       LOGTIME,NORM2(DELTAU(1:2)),DELTAU(3),
     +       NORM2(T(1:2)),T(3),DAMAGE''')
    (dst/'uel_compare.for').write_text(source,encoding='latin1')
