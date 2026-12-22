"""Plot single-interface checks from local Abaqus frames and the UEL message file."""
from collections import defaultdict
from pathlib import Path
import csv
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import BoundaryNorm
from matplotlib.ticker import AutoMinorLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

BASE = Path(__file__).resolve().parent
RAW = BASE / "abaqus"
DATA = BASE / "data"
FIGS = BASE / "figures"
REFERENCE = BASE.parent / "05_原图定量基准"
COLORS = ["#aaa7fa", "#4080ff", "#f84247", "#22262a"]
plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "stix",
    "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "svg.fonttype": "none", "pdf.fonttype": 42, "axes.linewidth": .65,
})


def save(fig, name):
    fig.savefig(FIGS / (name + ".pdf"))
    fig.savefig(FIGS / (name + ".svg"))
    fig.savefig(FIGS / (name + ".png"), dpi=300)
    plt.close(fig)


def response(job):
    return np.genfromtxt(DATA / (job + "_response.csv"), names=True, delimiter=",")


def read_ip(job, frames):
    """Retain the final iterate from each increment accepted in the ODB."""
    target_time = {int(row["increment"]): row["time_s"] for row in frames}
    values = {}
    with (RAW / (job + ".msg")).open(encoding="ascii", errors="ignore") as stream:
        for line in stream:
            if not line.startswith("CZMIP"):
                continue
            token = line.split()
            element, increment, point = map(int, token[1:4])
            t, ds, dn, ts, tn, damage = map(float, token[4:])
            if increment in target_time:
                beta = abs(ds) / (abs(ds) + dn) if dn >= 1e-19 else 1.0
                values[increment, element, point] = [target_time[increment], ds, dn, ts, tn, damage, beta]
    accepted = sorted(values)
    if not accepted:
        raise ValueError("No converged interface diagnostics for " + job)
    absent = set(target_time) - {key[0] for key in accepted} - {0}
    if absent:
        raise ValueError("Missing diagnostics for {} increments in {}".format(len(absent), job))
    with (DATA / (job + "_uel_ip.csv")).open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["increment", "element", "ip", "time_s", "tangential_gap_um",
                         "normal_gap_um", "tangential_traction_MPa", "normal_traction_MPa", "D", "beta"])
        writer.writerows([*key, *values[key]] for key in accepted)
    return values


def by_frame(values, element=None):
    grouped = defaultdict(list)
    for (inc, eid, _), row in values.items():
        if element is None or eid == element:
            grouped[inc].append(row[1:])
    means = []
    for inc in sorted(grouped):
        raw = np.asarray(grouped[inc])
        mean = np.mean(raw, axis=0)
        # Use the average of IP magnitudes. The signs depend on the local basis.
        mean[:4] = np.mean(np.abs(raw[:, :4]), axis=0)
        slip = np.hypot(raw[:, 0], np.maximum(raw[:, 1], 0.0)).mean()
        traction = np.hypot(raw[:, 2], raw[:, 3]).mean()
        means.append([inc, *mean, slip, traction])
    return np.asarray(means)


def element_fields(ip, increment, field):
    fields = defaultdict(list)
    for (inc, element, _), data in ip.items():
        if inc == increment:
            fields[element].append(data[field])
    return {eid: np.mean(x) for eid, x in fields.items()}


def read_geometry(job):
    nodes, elements, displacements, native = {}, {}, defaultdict(dict), defaultdict(list)
    with (DATA / (job + "_geometry.csv")).open(newline="") as source:
        for kind, label, frame, *row in list(csv.reader(source))[1:]:
            label = int(label)
            if kind == "node":
                nodes[label] = np.asarray(row, dtype=float)
            elif kind == "U":
                displacements[int(frame)][label] = np.asarray(row, dtype=float)
            elif kind == "SDEG":
                native[int(frame), label].append(float(row[0]))
            else:
                elements[label] = kind, list(map(int, row))
    # Abaqus 2022 omits user elements from the ODB mesh. Read their connectivity
    # from the matching Abaqus input deck and keep the nodal data from the ODB.
    read_user_element = False
    with (BASE / 'inputs' / (job + '.inp')).open(encoding='ascii') as source:
        for line in source:
            if line.lstrip().startswith('*'):
                read_user_element = re.match(r'\*ELEMENT\s*,\s*TYPE\s*=\s*U1(?:\s*,|\s*$)',
                                             line.strip(), re.IGNORECASE) is not None
            elif read_user_element and line.strip():
                index, *conn = [int(v) for v in line.split(',') if v.strip()]
                elements[index] = 'U1', conn
    dims = len(next(iter(displacements[0].values())))
    return {label: coord[:dims] for label, coord in nodes.items()}, elements, displacements, native


def geometry(ax, model, increment, field, label, scale=1., group=None):
    nodes, elements, u, _ = model
    coords = {n: p + scale * u[increment][n] for n, p in nodes.items()}
    solids, interface, scalar = [], [], []
    exterior = {}
    hexahedron_faces = [(0,1,2,3), (4,5,6,7), (0,1,5,4), (1,2,6,5), (2,3,7,6), (3,0,4,7)]
    is_3d = len(next(iter(nodes.values()))) == 3
    for eid, (kind, conn) in elements.items():
        if group is not None and (eid - 1)//10 != group:
            continue
        if kind.startswith(("CPS", "CPE", "C3D")):
            if is_3d:
                for face in hexahedron_faces:
                    face_ids = tuple(conn[i] for i in face)
                    key = tuple(sorted(face_ids))
                    if key in exterior:
                        exterior.pop(key)
                    else:
                        exterior[key] = [coords[n] for n in face_ids]
            else:
                solids.append([coords[n] for n in conn])
            continue
        if field is None:
            continue
        v = [coords[n] for n in conn]
        if is_3d:
            polygons = [[v[i] for i in face] for face in hexahedron_faces]
        else:
            # UEL lists the second face in corresponding rather than polygon order.
            polygons = [[v[i] for i in ([0, 1, 3, 2] if kind.startswith("U") else [0, 1, 2, 3])]]
        interface.extend(polygons)
        scalar.extend([field.get(eid, 0.)] * len(polygons))
    norm = BoundaryNorm(np.linspace(0, 1, 13), 256)
    cmap = plt.get_cmap("jet")
    col = cmap(norm(scalar))
    if is_3d:
        polygons = list(exterior.values()) + interface
        facecolors = ["#d6dcdb"] * len(exterior) + col.tolist()
        ax.add_collection3d(Poly3DCollection(polygons, facecolors=facecolors, edgecolors="#65716e",
                                             linewidths=.23, zsort="average"))
        xyz = np.concatenate([np.asarray(poly) for poly in polygons])
        ax.auto_scale_xyz(xyz[:, 0], xyz[:, 1], xyz[:, 2])
        ax.set_box_aspect((2.2, 1, 1))
        ax.view_init(22, -56)
    else:
        face_color = "#39bd30" if field is None else "#d4d7d6"
        ax.add_collection(PolyCollection(solids, facecolors=face_color, edgecolors="#747c79", linewidths=.4))
        ax.add_collection(PolyCollection(interface, facecolors=col, edgecolors=col, linewidths=.7))
        ax.autoscale_view()
        ax.set_aspect("equal")
    ax.set_axis_off()
    if label:
        ax.set_title(label, fontweight="bold", pad=4)


def panel(ax, mark):
    ax.text(-.13, 1.02, "(" + mark + ")", transform=ax.transAxes, fontweight="bold",
            ha="left", va="bottom")


def style(ax, xlabel, ylabel, show_minor=True):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(color="#e0e4e7", linewidth=.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if show_minor:
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.tick_params(width=.6)


def figure5(frame, geo):
    fig = plt.figure(figsize=(8.6, 3.05), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, width_ratios=[3.3, 1.4, 3.3])
    left, right = fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[:, 2])
    for ax, rows, stem, mark in ((left, [0, 1, 2], "fig5a", "a"),
                                  (right, [3, 4, 1], "fig5b", "b")):
        subset = np.genfromtxt(REFERENCE / (stem + "_paper_vector.csv"), names=True,
                               delimiter=",", dtype=None, encoding="utf-8")
        names = list(dict.fromkeys(subset["series"]))
        for group, col, name in zip(rows, COLORS, names):
            m = frame["group"] == group
            ref = subset[subset["series"] == name]
            ax.plot(frame["specimen_shift_um"][m], frame["force_uN"][m], color=col, lw=1, label=name)
            ax.scatter(ref["x"][::5], ref["y"][::5], s=10, edgecolors=col,
                       facecolors="none", lw=.45, zorder=3)
        ax.set_xlim(0,.101)
        ax.legend(loc="upper right")
        style(ax, "Displacement [μm]", "Force [μN]")
        panel(ax, mark)
    for i, (inc, title) in enumerate(((0, "Undeformed"), (int(frame["increment"][-1]), "At 10% strain"))):
        geometry(fig.add_subplot(grid[i, 1]), geo, inc, None, title, group=1)
    fig.supxlabel("Solid lines are Abaqus results. Open symbols are published values on the original numerical force scale.",
                   fontsize=8)
    save(fig, "fig05_parameter_study")


def verify_figure5(frame):
    with (DATA / "fig05_paper_comparison.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["panel", "series", "points", "RMSE_all_numeric_force",
                         "RMSE_at_or_above_0.003_um", "local_peak_uN", "paper_display_peak"])
        for groups, panel in (([0, 1, 2], "fig5a"), ([3, 4, 1], "fig5b")):
            reference = np.genfromtxt(REFERENCE / (panel + "_paper_vector.csv"), names=True,
                                      delimiter=",", dtype=None, encoding="utf-8")
            for group, name in zip(groups, dict.fromkeys(reference["series"])):
                local = frame[frame["group"] == group]
                published = reference[reference["series"] == name]
                shift = local["specimen_shift_um"]
                assert np.all(np.diff(shift) > 0), "Reaction history must have increasing displacement"
                difference = np.interp(published["x"], shift, local["force_uN"]) - published["y"]
                resolved = published["x"] >= .003
                writer.writerow([panel, name, len(published), np.sqrt(np.mean(difference**2)),
                                 np.sqrt(np.mean(difference[resolved]**2)), local["force_uN"].max(),
                                 published["y"].max()])


def figure6_7(frames, models, ip):
    for mark, name, field_idx in [("06", "Damage", 5), ("07", "Mode mixity", 6)]:
        fig, axes = plt.subplots(1, 3, figsize=(8, 2.2), constrained_layout=True)
        for i, job in enumerate(("opening", "shear", "mixed")):
            inc = int(frames[job]["increment"][-1])
            geometry(axes[i], models[job], inc, element_fields(ip[job], inc, field_idx),
                     None, scale=2.0, group=1 if job == "opening" else None)
            axes[i].set_xlim(-.04, 2.44)
            axes[i].set_ylim(-.04, 1.44)
            axes[i].text(.5, 1.02, "(" + chr(97+i) + ") " + job.capitalize(),
                         transform=axes[i].transAxes, ha="center", fontweight="bold")
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap="jet"),
                          ax=axes, shrink=.84, pad=.025, ticks=np.linspace(0, 1, 6))
        cb.set_label(name + " [–]")
        fig.supxlabel("Abaqus UEL integration-point averages at final equilibrium. Deformation ×2.", fontsize=8)
        save(fig, f"fig{mark}_" + name.lower().replace(" ", "_"))


def figure8(ip):
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.65), constrained_layout=True)
    for i, (job, col) in enumerate(zip(("opening", "shear", "mixed"), COLORS)):
        ip_array = by_frame(ip[job], 13 if job == "opening" else 3)
        # Undefined β at zero jumps is omitted; the integration-point histories are retained.
        x = ip_array[:, 7]
        for idx, y in enumerate(ip_array[:, (5, 6, 8)].T):
            visible = np.flatnonzero(x > 1e-12) if idx == 1 else np.arange(len(x))
            sample = np.unique(np.r_[visible[:24], visible[24+i::12], visible[-1:]])
            axes[idx].plot(x[sample], y[sample], ".", ms=2.8, color=col, label=job.capitalize())
    for idx, yl in enumerate(("Damage, D [–]", "Mode mixity, β [–]", "Effective traction [MPa]")):
        style(axes[idx], "Effective separation [μm]", yl)
        axes[idx].set_xlim(-.002,.103)
        panel(axes[idx], chr(97+idx))
    axes[-1].legend(loc="upper right")
    save(fig, "fig08_traction_separation")


def figure9(models, frames, ip, strain):
    fig = plt.figure(figsize=(7.4, 5.8), constrained_layout=True)
    grid = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.7])
    strain_label = "Plane strain, damped" if strain == "strain_uel_highdamp" else "Plane strain"
    for row, (job, label) in enumerate(((strain, strain_label), ("stress_uel", "Plane stress"))):
        end = frames[job][-1]
        for col, (inc, state) in enumerate(((0, "undeformed"), (int(end["increment"]),
                "{:.3g}% strain".format(end["specimen_shift_um"] / 2 * 100)))):
            ax = fig.add_subplot(grid[row, col])
            geometry(ax, models[job], inc, element_fields(ip[job], inc, 5),
                     f"({chr(97+2*row+col)}) {label}, {state}", scale=2.5)
    ax = fig.add_subplot(grid[-1, :])
    for (job, label), cols in zip(((strain, strain_label), ("stress_uel", "Plane stress")),
                                  (COLORS[:2], COLORS[2:])):
        values = by_frame(ip[job])
        indices = np.unique(np.r_[np.arange(min(35, len(values))), np.linspace(0, len(values) - 1, 95, dtype=int)])
        values = values[indices]
        for i, param in enumerate(("Shear", "Opening")):
            ax.plot(values[:, i+1], values[:, i+3], ".", color=cols[i], ms=3, label=label + " · " + param)
    style(ax, "Separation component magnitude [μm]", "Traction component magnitude [MPa]")
    ax.set_xlim(-.002,.102)
    panel(ax, "e")
    ax.legend()
    fig.supxlabel("Abaqus UEL integration-point averages. Deformation ×2.5.", fontsize=8)
    save(fig, "fig09_plane_stress_vs_plane_strain")


def figure10_11(models, frames, ip):
    cases = ("stress_native", "solid_native", "stress_uel", "solid_uel")
    labels = {job: label for job, label in zip(cases, ("2D built-in", "3D built-in", "2D UEL", "3D UEL"))}
    fig, ax = plt.subplots(figsize=(4.3, 3.2), constrained_layout=True)
    for job, col in zip(cases, COLORS):
        values = frames[job]
        ax.plot(values["specimen_shift_um"], values["force_uN"], ".", ms=2.8, color=col, label=labels[job])
    style(ax, "Displacement [μm]", "Force [μN]")
    ax.set_xlim(-.001,.101)
    ax.legend()
    save(fig, "fig10_dimensional_force_comparison")

    fig = plt.figure(figsize=(9.4, 4.2), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.65])
    order = ("solid_native", "solid_uel", "stress_native", "stress_uel")
    for i, job in enumerate(order):
        ax = fig.add_subplot(grid[i//2, i%2], projection="3d" if job.startswith("solid") else None)
        end = int(frames[job]["increment"][-1])
        fields = (element_fields(ip[job], end, 5) if job.endswith("_uel") else
                  {eid: np.mean(v) for (inc, eid), v in models[job][3].items() if inc == end})
        geometry(ax, models[job], end, fields, f"({chr(97+i)}) {labels[job]}", scale=2.5)
    ax = fig.add_subplot(grid[:, 2])
    for job, col in zip(cases, COLORS):
        values = frames[job]
        if job.endswith("_uel"):
            v = by_frame(ip[job])
            xs = [dict(zip(values["increment"], values["specimen_shift_um"]))[i] for i in v[:, 0]]
            ys = v[:, 5]
        else:
            xs, ys = values["specimen_shift_um"], values["native_SDEG_mean"]
        ax.plot(xs, ys, ".", ms=2.8, color=col, label=labels[job])
    style(ax, "Displacement [μm]", "Interface mean damage [–]")
    ax.set_xlim(-.001,.101)
    ax.legend(loc="lower right")
    fig.supxlabel("Abaqus ODB SDEG and UEL integration-point D. Deformation ×2.5.", fontsize=8)
    save(fig, "fig11_implementation_damage")


def main():
    FIGS.mkdir(exist_ok=True)
    strain = "strain_uel"
    for candidate in ("strain_uel_refined", "strain_uel_smallstep", "strain_uel_nl", "strain_uel_highdamp"):
        if (DATA / (candidate + "_response.csv")).is_file() and response(candidate)["time_s"][-1] == 10:
            strain = candidate
            break
    cases = ("opening", "shear", "mixed", "stress_uel", strain, "solid_uel", "stress_native", "solid_native")
    frames = {job: response(job) for job in cases}
    models = {job: read_geometry(job) for job in cases}
    ip = {job: read_ip(job, frames[job]) for job in cases if not job.endswith("native")}
    figure5(frames["opening"], models["opening"])
    verify_figure5(frames["opening"])
    figure6_7(frames, models, ip)
    figure8(ip)
    figure9(models, frames, ip, strain)
    figure10_11(models, frames, ip)
    with (DATA / "summary.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["case", "group", "increment_last", "time_last_s", "end_displacement_um",
                         "peak_force_uN", "peak_force_displacement_um", "peak_effective_traction_MPa",
                         "final_damage", "final_beta", "first_D_ge_09999999999_separation_um"])
        for job in cases:
            frame = frames[job]
            for i in range(5 if job == "opening" else 1):
                f = frame[frame["group"] == i]
                index = np.argmax(f["force_uN"])
                sub = by_frame(ip[job], 10*i+3 if job == "opening" else None) if job in ip else None
                peak_t = np.max(sub[:, 8]) if sub is not None else ""
                damage_final = sub[-1, 5] if sub is not None else f["native_SDEG_mean"][-1]
                beta_final = sub[-1, 6] if sub is not None else ""
                failed = sub[sub[:, 5] >= 1 - 1e-10] if sub is not None else []
                writer.writerow([job, i, f["increment"][-1], f["time_s"][-1],
                                 f["specimen_shift_um"][-1], f["force_uN"][index],
                                 f["specimen_shift_um"][index], peak_t, damage_final, beta_final,
                                 failed[0, 7] if len(failed) else ""])


if __name__ == "__main__":
    main()
