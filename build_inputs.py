"""Build three independent Abaqus analyses. Units: micrometre, MPa, microNewton."""
from pathlib import Path
import shutil
import tempfile
import sys

BASE = Path(__file__).resolve().parent
AUTHOR = next((BASE.parent/'00_sources').glob('CrystalPlasticity-*/Example - Bicrystal CZM/UEL.f'))
CASES = {'opening': [(50,5),(100,5),(200,5),(100,0.5),(100,2.5)],
         'shear': [(100,5)], 'mixed': [(100,5)]}

def group_deck(mode, cases):
    lines = ['*Heading', 'Verification of a two-solid / one-USER ELEMENT interface']
    lines += ['*User Element, nodes=4, type=U1, properties=9, coordinates=2, variables=2', '1,2']
    bottom, left, right = [],[],[]
    for idx,(strength, gc) in enumerate(cases):
        k = 10 * idx
        xb, xt = (0.5,1.5) if mode=='mixed' else (1.,1.)
        nodes = [(0,0),(xb,0),(xt,1),(0,1),(xb,0),(2,0),(2,1),(xt,1)]
        lines += ['*Node']+[f'{k+i}, {x}, {y+idx*2}' for i,(x,y) in enumerate(nodes,1)]
        lines += ['*Element, type=CPS4, elset=BULK',
                  f'{k+1},{k+1},{k+2},{k+3},{k+4}',f'{k+2},{k+5},{k+6},{k+7},{k+8}',
                  f'*Element, type=U1, elset=INT{idx}', f'{k+3},{k+3},{k+2},{k+8},{k+5}',
                  f'*Uel Property, elset=INT{idx}', f'3,1e7,1e7,{strength},{strength},{gc},{gc},2,', '1.']
        bottom += [k+i for i in [1,2,5,6]]
        left += [k+1,k+4]
        right += [k+6,k+7]
    lines += ['*Solid Section,elset=BULK, material=ELASTIC','1.',
              '*Material,name=ELASTIC','*Elastic','200000.,0.3']
    for tag, members in [('LEFT',left),('RIGHT',right),('BOTTOM',bottom)]:
        lines += [f'*Nset,nset={tag}']+[','.join(map(str,members[j:j+12])) for j in range(0,len(members),12)]
    lines += ['*Boundary', 'LEFT,1,1']
    if mode=='shear':
        lines += ['LEFT,2,2','RIGHT,1,1']
    else:
        lines += ['BOTTOM,2,2']
    dof = 2 if mode=='shear' else 1
    lines += ['*Step, name=Loading,nlgeom=NO,inc=20000','*Static',
              '0.0002, 10., 1.e-9, 0.025', '*Controls, parameters=field, field=displacement', ', 1.', '*Boundary', f'RIGHT,{dof},{dof},0.2',
              '*Output,field,frequency=1','*Node Output','U,RF',
              '*Element Output,elset=BULK','S','*End Step']
    return '\n'.join(lines)+'\n'

def instrument(source):
    # Correct the author's out-of-bounds index at first increment, then log IP
    # results used by the solver. Constitutive and tangent equations untouched.
    assert source.count('SVARS(K)=0.') == 1
    source = source.replace('SVARS(K)=0.', 'SVARS(I)=0.')
    decl = ('      INTEGER LOGINC,LOGEL\n'
            '      REAL(8) LOGTIME\n'
            '      COMMON /CZMLOG/ LOGTIME,LOGINC,LOGEL\n')
    source = source.replace('C     RESET UNUSED OUTPUTS', decl +
             '      LOGINC=KINC\n      LOGEL=JELC\n      LOGTIME=TIME(2)+DTIME\nC     RESET UNUSED OUTPUTS')
    source = source.replace('C     READ VARIABLES\n', decl+'C     READ VARIABLES\n',1)
    source = source.replace('          DAMAGEIP(IP)=DAMAGE','''          DAMAGEIP(IP)=DAMAGE
          IF (MCRD.EQ.2) THEN
            WRITE(7,'(A,3I7,6ES23.14)') 'CZMIP ',LOGEL,LOGINC,IP,
     +       LOGTIME,DELTAU(1),DELTAU(2),T(1),T(2),DAMAGE
          ENDIF''')
    return source

if __name__ == '__main__':
    (BASE/'inputs').mkdir(exist_ok=True)
    (BASE/'inputs'/'uel_logged.for').write_text(instrument(AUTHOR.read_text(encoding='latin1')),encoding='latin1')
    for mode,cases in CASES.items():
        (BASE/'inputs'/f'{mode}.inp').write_text(group_deck(mode,cases),encoding='ascii')
