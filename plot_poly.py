"""Render an ODB-derived polycrystal plate and compare it with the Fig. 22 ordinates."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

HERE = Path(__file__).resolve().parent
REF = HERE.parent / '05_原图定量基准' / 'fig22_paper_vector.csv'
OUT = HERE / 'figures'
OUT.mkdir(exist_ok=True)
CASES = {
    'tet': ('C3D4 / COH3D6', 'C3D4', '#6a58ad'),
    'tet10': ('C3D10 / COH3D12', 'C3D10', '#2162ad'),
    'hex': ('C3D8 / COH3D8', 'C3D8', '#c43a3d'),
}
VERTEX_COLORS = ('#52796f','#c06c58','#7d6895','#cbad65','#576f9a','#aab4a4',
                 '#a05a80','#b6784a','#5e9898','#889454','#875d4d','#6e7d99',
                 '#8b7348','#c4b9a0','#7a4467')
mpl.rcParams.update({'font.family':'Times New Roman','font.size':10,'pdf.fonttype':42,
                    'svg.fonttype':'none','axes.spines.right':False,'axes.spines.top':False})


def archive(fig, name):
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(OUT/(name+'.svg'),bbox_inches='tight')
    fig.savefig(OUT/(name+'.png'),dpi=450,bbox_inches='tight')
    plt.close(fig)


def references():
    curves = defaultdict(list)
    with REF.open(encoding='utf8') as stream:
        for row in csv.DictReader(stream):
            curves[row['series'].split('–')[0]].append(
                (float(row['x']), float(row['y'])))
    return {name: np.array(values) for name,values in curves.items()}


def cloud(ax, polygons, color, domain):
    ax.add_collection3d(Poly3DCollection(polygons, facecolors=color,
                                        edgecolor=(0.11,0.13,0.14,0.20),
                                        linewidth=0.11, rasterized=True))
    ax.set(xlim=domain[0],ylim=domain[1],zlim=domain[2])
    ax.view_init(elev=23,azim=-48)
    ax.set_proj_type('ortho')
    ax.set_box_aspect(np.diff(domain).ravel())
    ax.set_axis_off()


def frame_figure(case,result):
    label,_,_ = CASES[case]
    frame=result['last']
    nodes={int(k):np.array(v) for k,v in result['nodes'].items()}
    displacement={int(k):np.array(v) for k,v in frame['u'].items()}
    deformed={k: v+3*displacement[k] for k,v in nodes.items()}
    surface=result['surface']
    # Rotate the plotted coordinate basis to place global Y vertically.
    def display(xyz):
        return np.array([xyz[0],-xyz[2],xyz[1]])
    vertices=[np.array([display(deformed[n]) for n in ids]) for _,_,ids in surface]
    xyz=np.array([display(point) for point in deformed.values()])
    bounds=np.column_stack((np.min(xyz,axis=0)-0.015,np.max(xyz,axis=0)+0.015))
    grain_color=[VERTEX_COLORS[(grain-1)%len(VERTEX_COLORS)] for _,grain,_ in surface]
    umag=np.array([np.mean([np.linalg.norm(displacement[n]) for n in ids])
                   for _,_,ids in surface])
    s=np.array([frame['mises'].get(str(e),0) for e,_,_ in surface])
    cmap=plt.get_cmap('turbo')
    fig=plt.figure(figsize=(8.4,3.5))
    fig.subplots_adjust(left=.005,right=.99,bottom=.05,top=.82,wspace=.02)
    fig.suptitle(label+' · '+format(frame['time'],'.3g')+' s · deformed geometry ×3',y=.97)
    for i,(data,title) in enumerate(((None,'Grains'),(umag,'Displacement magnitude (µm)'),
                                    (s,'Von Mises stress (MPa)'))):
        ax=fig.add_subplot(1,3,i+1,projection='3d')
        ax.set_title('({})  {}'.format('abc'[i],title),pad=-1,fontsize=10)
        if data is None:
            rgba=grain_color
        else:
            normal=Normalize(0,max(1e-12,np.max(data)))
            rgba=cmap(normal(data))
            fig.colorbar(mpl.cm.ScalarMappable(norm=normal,cmap=cmap),ax=ax,
                         orientation='horizontal',fraction=.06,pad=.01,shrink=.75)
        cloud(ax,vertices,rgba,bounds)
    archive(fig,'ODB_'+case+'_grain_displacement_stress')
    opening = np.percentile([max(np.linalg.norm(displacement[a]-displacement[b])
                             for a,b in zip(c[:len(c)//2],c[len(c)//2:]))
                          for c in result['cohesive']],(50,95,100))
    return opening, (vertices,grain_color,bounds)



def compare(all_results):
    paper=references()
    fig, axes=plt.subplots(1,3,figsize=(9.4,3.25),sharex=True,sharey=True,constrained_layout=True)
    summaries=[]
    fig_geometry = plt.figure(figsize=(8.2,3.0))
    fig_geometry.subplots_adjust(left=.005,right=.993,bottom=.04,top=.79,wspace=.05)
    fig_geometry.suptitle('30-grain RVE · deformed geometry ×3',y=.97)
    for i,(ax,(case,(title,ref,c))) in enumerate(zip(axes,CASES.items())):
        original=paper[ref]
        ax.plot(*original.T,'o',ms=2,color='#adadb3',label='Fig. 22 digitized')
        ax.set_title('({})  {}'.format('abc'[i],title))
        ax.set(xlim=(0,.102),ylim=(0,85),xlabel='Displacement (µm)')
        ax.grid(color='#e3e3e3',lw=.55)
        ax.set_axisbelow(True)
        if case not in all_results:
            continue
        result=all_results[case]
        curve=np.array(result['history'])
        time,x,y=curve.T
        peak=np.argmax(y)
        ref_peak=np.argmax(original[:,1])
        valid=(x>=original[:,0].min())&(x<=original[:,0].max())
        y_paper=np.interp(x[valid],original[:,0],original[:,1])
        rmse=float(np.sqrt(np.mean((y[valid]-y_paper)**2)))
        ax.plot(x,y,color=c,lw=1.25,label='Abaqus rerun ({:.3g} s)'.format(time[-1]))
        ax.plot(x[-1],y[-1],'o',ms=4,color=c)
        ax.legend(loc='lower left',frameon=False,fontsize=8)
        with (HERE/case/'reaction_history.csv').open('w',newline='',encoding='utf8') as stream:
            writer=csv.writer(stream)
            writer.writerow(('time_s','displacement_um','sum_RF1_uN'))
            writer.writerows(curve)
        (p50,p95,maximum), geometry=frame_figure(case,result)
        mesh_ax = fig_geometry.add_subplot(1,3,i+1,projection='3d')
        mesh_ax.set_title('({})  {}\n{:.3g} s'.format('abc'[i],title,result['last']['time']),fontsize=9)
        cloud(mesh_ax,*geometry)
        summaries.append((case,result['n_solid'],result['n_cohesive'],len(curve)-1,time[-1],
                          x[-1],y[-1],x[peak],y[peak],original[ref_peak,1],rmse,
                          result['last']['time'],p50,p95,maximum))
    axes[0].set_ylabel('Reaction force (numerical ordinate)')
    archive(fig,'Fig22_ODB_comparison')
    archive(fig_geometry,'Fig21_ODB_grain_geometry')
    with (HERE/'run_metrics.csv').open('w',newline='',encoding='utf8') as stream:
        writer=csv.writer(stream)
        writer.writerow(('case','solid','cohesive','increments','last_history_s','last_um','last_force_uN',
                         'x_at_max_um','max_force_uN','ref_peak_ordinate','rmse_ordinate','last_frame_s',
                         'interface_jump_median_um','interface_jump_p95_um','interface_jump_max_um'))
        writer.writerows(summaries)


if __name__=='__main__':
    present={}
    for case in CASES:
        path=HERE/case/('poly30_'+case+'.json')
        if path.is_file():
            present[case]=json.loads(path.read_text())
    compare(present)

