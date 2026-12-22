"""Insert zero-thickness triangular cohesive faces between Neper grains."""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import re

import numpy as np

BASE = Path(__file__).resolve().parent
REPO = next((BASE.parent / '00_sources').glob('CrystalPlasticity-*'))
MESH = REPO / 'Neper2Abaqus/Step-2b Python/abq_tet.inp'
FACES = ((0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0))
EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))


def blocks(path):
    matches = re.finditer(r'^\*([^*\n][^\n]*)\n((?:(?!^\*).*(?:\n|$))*)', path.read_text(), re.M)
    for match in matches:
        yield match[1].strip(), match[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--order', type=int, choices=(1, 2), default=1)
    parser.add_argument('--seed-deck', type=Path, default=MESH)
    args = parser.parse_args()
    nodes, solids, grain_ids, eulers = {}, {}, {}, {}
    for key, body in blocks(args.seed_deck):
        numeric = [[item.strip() for item in line.split(',') if item.strip()]
                   for line in body.splitlines() if line.strip() and not line.startswith('*')]
        if key.lower() == 'node':
            nodes.update((int(row[0]), np.array(row[1:], float)) for row in numeric)
        if key.lower() == 'element, type=c3d4':
            solids.update((int(row[0]), tuple(map(int, row[1:]))) for row in numeric)
        if key.upper().startswith('ELSET, ELSET=GRAIN-'):
            grain = int(key.split('-')[-1].split(',')[0])
            values = [int(v) for row in numeric for v in row]
            if 'generate' in key.lower():
                first, last, stride = values
                values = range(first, last+1, stride)
            for element in values:
                if element in grain_ids:
                    raise ValueError('Element in multiple grains: {}'.format(element))
                grain_ids[element] = grain
        if key.startswith('User Material,'):
            row = numeric[0]
            eulers[int(row[3])] = tuple(map(float, row[:3]))
    assert solids and set(solids) == set(grain_ids) and set(grain_ids.values()) == set(eulers)
    edge_nodes = {}

    def midpoint(i, j):
        edge = tuple(sorted((i, j)))
        if edge not in edge_nodes:
            label = max_label + len(edge_nodes) + 1
            edge_nodes[edge] = label
            nodes[label] = (nodes[i] + nodes[j]) / 2.0
        return edge_nodes[edge]

    def surface_nodes(ids):
        if args.order == 1:
            return ids
        return ids + tuple(midpoint(ids[i], ids[j]) for i, j in EDGES[:3])

    max_label = max(nodes)
    centers = {e: np.mean([nodes[i] for i in corners], axis=0) for e, corners in solids.items()}
    faces = defaultdict(list)
    for e, corners in solids.items():
        for local in FACES:
            face = tuple(corners[j] for j in local)
            faces[tuple(sorted(face))].append(e)
    assert all(len(neighbors) <= 2 for neighbors in faces.values())
    local_ids, split_nodes = {}, {}

    def clone(node, grain):
        key = node, grain
        if key not in local_ids:
            index = len(local_ids) + 1
            local_ids[key] = index
            split_nodes[index] = nodes[node]
        return local_ids[key]

    bulk = {}
    groups = defaultdict(list)
    for element, ids in sorted(solids.items()):
        full = ids if args.order == 1 else ids + tuple(midpoint(ids[i], ids[j]) for i, j in EDGES)
        grain = grain_ids[element]
        bulk[element] = [clone(n, grain) for n in full]
        groups[grain].append(element)

    interface = []
    for face, adjacent in faces.items():
        if len(adjacent) == 2:
            left, right = sorted(adjacent, key=lambda element: grain_ids[element])
            g1, g2 = grain_ids[left], grain_ids[right]
            if g1 != g2:
                i, j, k = face
                cross = np.cross(nodes[j]-nodes[i], nodes[k]-nodes[i])
                if np.dot(cross, centers[right]-centers[left]) < 0:
                    face = i, k, j
                side = surface_nodes(face)
                interface.append([clone(n, g) for g in (g1, g2) for n in side])
    assert len(split_nodes) == len(local_ids)
    assert all(np.array_equal(split_nodes[a], split_nodes[b])
               for face in interface for a, b in zip(face[:len(face)//2], face[len(face)//2:]))
    solid_type = {1: 'C3D4', 2: 'C3D10'}[args.order]
    nstate = {1: 3, 2: 4}[args.order]
    lines = ['*Heading', '30-grain Neper repository RVE', '*Part, name=RVE', '*Node']
    lines.extend('{0}, {1:.12g}, {2:.12g}, {3:.12g}'.format(i,*xyz) for i, xyz in split_nodes.items())
    lines.append('*Element, type='+solid_type)
    def row(values):
        return ', '.join(map(str, values))
    lines.extend(row([i]+labels) for i, labels in bulk.items())
    lines += ['*User Element, type=U1, nodes={}, coordinates=3, properties=9, variables={}'.format(len(interface[0]),nstate),
              '1, 2, 3', '*Element, type=U1, elset=UEL']
    lines.extend(row([max(solids)+i]+el) for i, el in enumerate(interface,1))
    lines += ['*UEL Property, elset=UEL','3, 1e7, 1e7, 50, 50, 2.5, 2.5, 2, 1']
    for g, els in sorted(groups.items()):
        lines.append('*Elset, elset=GRAIN-{}'.format(g))
        lines.extend(row(els[i:i+12]) for i in range(0,len(els),12))
        lines.extend(['*Solid Section, elset=GRAIN-{0}, material=COPPER-{0}'.format(g), ','])
    lines += ['*End Part','*Assembly, name=Assembly','*Instance, name=RVE-1, part=RVE','*End Instance']
    for name, axis, coord in [('X0',0,0.),('Y0',1,0.),('Z0',2,0.),('X1',0,1.)]:
        selected = [n for n, xyz in split_nodes.items() if abs(xyz[axis]-coord) < 1e-7]
        assert selected
        lines.append('*Nset, nset={}, instance=RVE-1'.format(name))
        lines.extend(row(selected[i:i+12]) for i in range(0,len(selected),12))
    lines.append('*End Assembly')
    for g, a in sorted(eulers.items()):
        lines.extend(['*Material, name=COPPER-{}'.format(g), '*Depvar', '12,',
                      '*User Material, constants=6', row([*a,g,2,0])])
    lines.extend(['*Step, name=Loading, nlgeom=YES, inc=10000','*Static','0.005, 10., 1e-08, 0.1',
                  '*Boundary','X0, 1, 1, 0.','Y0, 2, 2, 0.','Z0, 3, 3, 0.','X1, 1, 1, 0.1',
                  '*Output, field, number interval=25','*Node Output','U, RF','*Element Output','S, SDV1',
                  '*Output, history, frequency=1','*Node Output, nset=X1','U1, RF1','*End Step'])
    args.output.write_text('\n'.join(lines)+'\n', encoding='ascii')
    print(solid_type, len(eulers), 'grains;', len(bulk), 'bulk;', len(interface), 'interfaces;',len(split_nodes),'nodes')


if __name__ == '__main__':
    main()

