"""Crystal figures from ODB, with one viewing angle and shared scales."""
import json

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np

from plot_poly import HERE, OUT, cloud, VERTEX_COLORS

LABELS = {'tet':'Tessellated  ·  C3D4 / COH3D6',
          'tet10':'Tessellated  ·  C3D10 / COH3D12',
          'hex':'Voxelized  ·  C3D8 / COH3D8'}


def load(case):
    with (HERE/case/('poly30_'+case+'.json')).open(encoding='utf8') as stream:
        return json.load(stream)


def render_data(result,frame,factor):
    nodes={int(k):np.array(v) for k,v in result['nodes'].items()}
    displacement={int(k):np.array(v) for k,v in frame['u'].items()}
    facets=result['surface']
    xyz={n:(nodes[n]+factor*displacement[n])[[0,2,1]]*[1,-1,1] for n in nodes}
    vertices=[np.array([xyz[n] for n in face]) for _,_,face in facets]
    grains=[VERTEX_COLORS[(g-1)%len(VERTEX_COLORS)] for _,g,_ in facets]
    u=np.array([np.mean([np.linalg.norm(displacement[n]) for n in face]) for _,_,face in facets])
    stress=np.array([frame['mises'].get(str(e),0.) for e,_,_ in facets])
    return vertices,grains,u,stress


def domain(objects):
    all_points=np.concatenate([np.concatenate(obj[0],axis=0) for obj in objects])
    return np.column_stack((all_points.min(axis=0)-.025,all_points.max(axis=0)+.025))


def save(fig,stem):
    fig.savefig(OUT/(stem+'.png'),dpi=600)
    fig.savefig(OUT/(stem+'.pdf'))
    fig.savefig(OUT/(stem+'.svg'))
    plt.close(fig)


def plate():
    cases=('tet','hex')
    data=[load(c) for c in cases]
    frames=[d['last'] for d in data]
    rendered=[render_data(d,f,3.) for d,f in zip(data,frames)]
    bounds=domain(rendered)
    palette=plt.get_cmap('turbo')
    u_norm=Normalize(0,.10)
    s_peak=max(np.max(r[3]) for r in rendered)
    s_norm=Normalize(0,max(25,25*np.ceil(s_peak/25)))

    fig=plt.figure(figsize=(9.15,6.6),facecolor='white')
    grid=fig.add_gridspec(3,3,left=.052,right=.988,bottom=.107,top=.867,
                          width_ratios=(1,1,1),height_ratios=(1,1,.047),hspace=.12,wspace=.045)
    headings=('Grain morphology','Displacement magnitude','Von Mises stress')
    for i,(c,f,(vertices,col,u,stress)) in enumerate(zip(cases,frames,rendered)):
        for j,color in enumerate((col,palette(u_norm(u)),palette(s_norm(stress)))):
            ax=fig.add_subplot(grid[i,j],projection='3d')
            cloud(ax,vertices,color,bounds)
            if i==0:
                ax.set_title(headings[j],fontsize=12,pad=-3)
            ax.text2D(.06,.93,'('+chr(97+i*3+j)+')',transform=ax.transAxes,
                      color='#27292c',weight='bold',fontsize=11)
        fig.text(.087,.525 if i==0 else .174,
                 LABELS[c]+'  ·  '+format(f['time'],'.3g')+' s',
                 ha='left',fontsize=10,color='#32363a')
    for j,norm,label,ticks in ((1,u_norm,'Displacement (µm)',[0,.025,.05,.075,.1]),
                               (2,s_norm,'Stress (MPa)',None)):
        box=grid[2,j].get_position(fig)
        cax=fig.add_axes([box.x0+.02, box.y0, box.width-.04, box.height])
        fig.colorbar(ScalarMappable(norm=norm,cmap=palette),cax=cax,orientation='horizontal',
                     label=label,ticks=ticks)
        cax.tick_params(length=2,labelsize=9)
    fig.text(.052,.969,'Intergranular fracture in a 30-grain RVE',fontsize=16,weight='bold',va='top')
    fig.text(.052,.932,'Abaqus/Standard fields  ·  deformation ×3  ·  global Y vertical',fontsize=9,
             color='#555b60',va='top')
    save(fig,'Plate_3D_grain_displacement_stress')


def evolution():
    r=load('tet')
    frames=r['snapshots']
    scale=10.
    rendered=[render_data(r,f,scale) for f in frames]
    bounds=domain(rendered)
    fig=plt.figure(figsize=(9.15,3.6),facecolor='white')
    grid=fig.add_gridspec(1,3,left=.027,right=.98,top=.79,bottom=.205,wspace=.025)
    palette=plt.get_cmap('turbo')
    normal=Normalize(0,.1)
    for i,(frame,(vertices,_,u,_)) in enumerate(zip(frames,rendered)):
        ax=fig.add_subplot(grid[i],projection='3d')
        cloud(ax,vertices,palette(normal(u)),bounds)
        ax.set_title('({})  {:g}% applied strain'.format('abc'[i],round(frame['time'],2)),fontsize=11,pad=-5)
    cax=fig.add_axes([.34,.122,.32,.023])
    fig.colorbar(ScalarMappable(norm=normal,cmap=palette),cax=cax,orientation='horizontal',
                 label='Displacement magnitude (µm)',ticks=[0,.025,.05,.075,.10])
    cax.tick_params(length=2,labelsize=9)
    fig.text(.05,.957,'Grain-boundary separation during tensile loading',fontsize=16,weight='bold',va='top')
    fig.text(.05,.889,'C3D4 / COH3D6  ·  ODB field frames  ·  deformation ×10',fontsize=9,
             color='#555b60',va='top')
    save(fig,'Plate_3D_fracture_evolution')


if __name__ == '__main__':
    plate()
    evolution()

