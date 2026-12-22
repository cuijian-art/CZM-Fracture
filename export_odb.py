# Run with Abaqus Python 2.7.
from collections import defaultdict
import json
import os
import re
import sys

from odbAccess import openOdb

FACES = {
    4: ((0,2,1),(0,1,3),(1,2,3),(2,0,3)),
    8: ((0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)),
    10: ((0,2,1),(0,1,3),(1,2,3),(2,0,3)),
}


def fields(frame):
    data = {}
    for name,out in [('U','u'),('RF','rf')]:
        field = frame.fieldOutputs[name]
        data[out] = {v.nodeLabel: tuple(v.data) for v in field.values}
    s = defaultdict(list)
    if 'S' in frame.fieldOutputs:
        for v in frame.fieldOutputs['S'].values:
            s[v.elementLabel].append(v.mises)
    data['mises'] = {k: sum(v)/len(v) for k,v in s.items()}
    data['time'] = frame.frameValue
    data['inc'] = frame.incrementNumber
    return data


def main():
    source, output, deck = sys.argv[1:4]
    with open(deck, 'r') as stream:
        raw = stream.read()
    match = re.search(r'^\*Element,\s*type=U1[,\s][^\n]*\n(.*?)(?=^\*)', raw, re.M|re.S|re.I)
    assert match
    coh = [tuple(map(int, re.findall(r'\d+', line)[1:]))
           for line in match.group(1).splitlines() if line.strip()]
    odb = openOdb(source, readOnly=True)
    step = odb.steps['Loading']
    root = odb.rootAssembly
    instance = root.instances.values()[0]
    grain_id = {}
    for name, group in instance.elementSets.items():
        if name.startswith('GRAIN-'):
            for element in group.elements:
                grain_id[element.label] = int(name.split('-')[-1])
    nodes = {node.label: tuple(node.coordinates) for node in instance.nodes}
    surface_hits = defaultdict(list)
    for element in instance.elements:
        label=element.label
        ids=element.connectivity
        if label in grain_id:
            grain = grain_id[label]
            for local in FACES[len(ids)]:
                face = tuple(ids[i] for i in local)
                surface_hits[tuple(sorted(face))].append((label, grain, face))
    surface = [v[0] for v in surface_hits.values() if len(v)==1]
    assert surface and coh and set(grain_id.values()) == set(range(1,31))
    rf = defaultdict(float)
    u = {}
    regional_count = 0
    for region in step.historyRegions.values():
        tracks = region.historyOutputs
        if 'RF1' not in tracks or 'U1' not in tracks:
            continue
        regional_count += 1
        for time,value in tracks['RF1'].data:
            rf[time] += value
        for time,value in tracks['U1'].data:
            u[time] = value
    assert regional_count > 0 and set(rf) == set(u)
    history = [(time,u[time],rf[time]) for time in sorted(rf)]
    # The read-only ODB can receive a concurrently written field frame while we
    # export history. Keep the most recent frame within the history snapshot.
    frame = next(f for f in reversed(step.frames) if f.frameValue <= history[-1][0] + 1e-5)
    valid_frames = [f for f in step.frames if f.frameValue <= history[-1][0] + 1e-5]
    desired = (0., .5*frame.frameValue, frame.frameValue)
    selected = [min(valid_frames, key=lambda f: abs(f.frameValue-t)) for t in desired]
    last = fields(frame)
    result = dict(nodes=nodes,surface=surface,cohesive=coh,
                  last=last, snapshots=[fields(f) for f in selected],
                  history=history,n_solid=len(grain_id),
                  n_cohesive=len(coh),n_history_nodes=regional_count)
    odb.close()
    with open(output+'.tmp','w') as stream:
        json.dump(result,stream, separators=(',',':'), default=float)
    if os.path.exists(output):
        os.remove(output)
    os.rename(output+'.tmp',output)
    print(source, result["last"]["time"], len(history), len(surface))


if __name__ == '__main__':
    main()


