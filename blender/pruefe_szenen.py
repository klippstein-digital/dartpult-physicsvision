#!/usr/bin/env python3
"""Abnahme für Szenen des Dartpult-Generators ab V4.6.

Rechnet an JSON und PLY nach, ohne Code oder Formeln des Generators zu benutzen:
Felder gegen Normmaße, Überlappungen und Sichtbarkeit am exportierten Dreiecksnetz.

    python3 pruefe_szenen.py ./abnahme
    blender -b --python pruefe_szenen.py -- ./abnahme

Rückgabewert 0 = bestanden, 1 = durchgefallen.
"""
import argparse, glob, itertools, json, math, os, statistics, sys
import numpy as np

ORDER = [20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5]   # Uhrzeigersinn, 20 mittig oben
JUNCTIONS = {"5/20": 351, "13/6": 81, "17/3": 171, "8/11": 261, "1/18": 27, "19/7": 207}   # Grad im Uhrzeigersinn von oben
VIS_HEIGHTS = (1.0, 2.0, 4.0)


def norm_field(x, y):
    """Feld auf einem Normbrett aus der Lage in mm."""
    r = math.hypot(x, y)
    if r >= 170: return "MISS"
    if r < 6.35: return "BULL"
    if r < 15.9: return "25"
    n = str(ORDER[int(((math.degrees(math.atan2(x, y)) + 9) % 360) // 18)])
    return "T" + n if 99 <= r < 107 else "D" + n if r >= 162 else n


def project(camera, size, p):
    a, b, c = camera["rotation_euler_rad"]
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    q = (rz @ ry @ rx).T @ (np.asarray(p, float) - np.array(camera["location_mm"]))
    f = camera["focal_length_px"]
    return size[0] / 2 - f * q[0] / q[2], size[1] / 2 + f * q[1] / q[2]


def off_axis(camera, size, contact, axis, p):
    """Lage von p im Bild: Pixel über den Achspunkt hinaus, Pixel neben der Mittellinie der Spitze."""
    a, b, q = (np.array(project(camera, size, x)) for x in (contact, contact + 15 * axis, p)); u = (a - b) / np.linalg.norm(a - b)
    return (q - a) @ u, (q - a) @ np.array([-u[1], u[0]])


def read_ply(path):
    raw = open(path, "rb").read(); i = raw.index(b"end_header\n") + 11; head = raw[:i].decode()
    nv, nf = (int(head.split("element %s " % k)[1].split()[0]) for k in ("vertex", "face"))
    v = np.frombuffer(raw, "<f8", nv * 3, i).reshape(-1, 3)
    return v, np.frombuffer(raw, np.dtype([("n", "u1"), ("i", "<u4", 3)]), nf, i + nv * 24)["i"]


def faces_of(f, o): return f[o["triangle_start"]:o["triangle_start"] + o["triangle_count"]]


def sample(tri, step=0.08):
    """Punkte dicht auf Dreiecken."""
    out = []
    for a, b, c in tri:
        n = min(60, int(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / step) + 1)
        u, v = np.meshgrid(np.arange(n + 1) / n, np.arange(n + 1) / n); m = u + v <= 1 + 1e-9
        out.append(a + u[m][:, None] * (b - a) + v[m][:, None] * (c - a))
    return np.vstack(out)


def wire_overlap(v, f, objects, d):
    """Wie tief ein Draht in der Spitze steckt, in mm. Negativ = Abstand."""
    c, a, r = np.array(d["contact_mm"]), np.array(d["axis_toward_thrower"]), d["point_diameter_mm"] / 2
    near = [t for o in objects if o["category"] == "wire" for t in [v[faces_of(f, o)]]]
    near = np.vstack(near); near = near[np.linalg.norm(near.mean(1)[:, :2] - c[:2], axis=1) < 6]
    if not len(near): return -9.0
    p = sample(near); h = (p - c) @ a; rr = np.linalg.norm(p - c - h[:, None] * a, axis=1)
    k = (h > -d["embedded_depth_mm"]) & (h < 30)
    return float((r - rr[k]).max()) if k.any() else -9.0


def capsules(v, objects, d, j):
    """Spitze, Barrel mit Griff und Shaft als Zylinder, Maße aus dem Netz."""
    c, a, out = np.array(d["contact_mm"]), np.array(d["axis_toward_thrower"]), []
    for o in objects:
        if o["dart_index"] == j and o["category"] in ("dart_tip", "barrel", "shaft"):
            x = v[o["vertex_start"]:o["vertex_start"] + o["vertex_count"]] - c; h = x @ a
            out.append((c + a * h.min(), c + a * h.max(), np.linalg.norm(x - h[:, None] * a, axis=1).max()))
    return out


def segments_gap(a, b, c, d, n=400):
    p = a + np.linspace(0, 1, n)[:, None] * (b - a); e = d - c; t = np.clip(((p - c) @ e) / (e @ e), 0, 1)
    return float(np.linalg.norm(p - c - t[:, None] * e, axis=1).min())


def blocked(eye, target, v, f):
    """Liegt etwas zwischen Kamera und Punkt?"""
    d = target - eye; length = np.linalg.norm(d); d = d / length; a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    e1, e2 = b - a, c - a; h = np.cross(d, e2); det = (e1 * h).sum(1); ok = np.abs(det) > 1e-12; inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
    s = eye - a; u = inv * (s * h).sum(1); q = np.cross(s, e1); w = inv * (q @ d); t = inv * (e2 * q).sum(1)
    return bool((ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (t > 1e-6) & (t < length - .05)).any())


def visibility(eye, v, f, d):
    c, a, r = np.array(d["contact_mm"]), np.array(d["axis_toward_thrower"]), d["point_diameter_mm"] / 2; hits = 0
    for h in VIS_HEIGHTS:
        m = c + a * h; n = eye - m; n = n - a * (n @ a); n /= np.linalg.norm(n); hits += blocked(eye, m + n * (r + .05), v, f)
    return "visible" if hits == 0 else "hidden" if hits == len(VIS_HEIGHTS) else "partial"


def check_folder(folder, empty_every=10):
    files = sorted(p for p in glob.glob(os.path.join(folder, "image_*.json")) if not p.endswith("_geometry.json"))
    if not files: raise SystemExit("Keine Szenen in " + folder)
    bad = {k: [] for k in ("felder", "ausrichtung", "pixel", "fusspunkt", "draht", "dart_gegen_dart", "sichtbarkeit", "ohne_dart")}
    n = dict(szenen=len(files), darts=0, paare=0, leer=0, sichtbar=0, teilweise=0, verdeckt=0); times = []
    for path in files:
        s = json.load(open(path, encoding="utf8")); name = os.path.basename(path)[:-5]; darts = s["darts"]; cam = s["camera"]; size = s["image_size_px"]
        eye = np.array(cam["location_mm"]); objects = json.load(open(path[:-5] + "_geometry.json", encoding="utf8"))["objects"]; v, f = read_ply(path[:-5] + "_geometry.ply")
        n["darts"] += len(darts); n["leer"] += not darts
        tips = sum(o["category"] == "dart_tip" for o in objects)
        if tips != len(darts) or (empty_every and (not darts) != (s["seed"] % empty_every == 0)): bad["ohne_dart"].append((name, len(darts), tips))
        for label, cw in JUNCTIONS.items():     # Lage der Drahtkreuze aus dem Bild auf die Brettebene zurückrechnen
            xy = back_project(cam, size, s["double_outer_wire_junctions_px"][label])
            off = (math.degrees(math.atan2(xy[0], xy[1])) - cw + 180) % 360 - 180
            if abs(off) > 1.5: bad["ausrichtung"].append((name, label, round(off, 1)))
        for j, d in enumerate(darts):
            tag = (name, j)
            if d["field"] != norm_field(*d["contact_mm"][:2]): bad["felder"].append(tag + (d["field"], norm_field(*d["contact_mm"][:2])))
            err = math.dist(project(cam, size, d["contact_mm"]), d["contact_pixel"])
            if "foot_mm" in d:
                err = max(err, math.dist(project(cam, size, d["foot_mm"]), d["foot_pixel"])); c, p, a = (np.array(d[k]) for k in ("contact_mm", "foot_mm", "axis_toward_thrower"))
                gap = np.linalg.norm((p - c) - a * ((p - c) @ a)) - d["point_diameter_mm"] / 2; side = off_axis(cam, size, c, a, p)
                if abs(gap) > .02 or abs(p[2] - c[2]) > .01 or side[0] <= 0 or abs(side[1]) > .02: bad["fusspunkt"].append(tag + (round(float(gap), 3), [round(float(x), 2) for x in side]))
            else: bad["fusspunkt"].append(tag + ("fehlt",))
            if err > .01: bad["pixel"].append(tag + (round(err, 3),))
            o = wire_overlap(v, f, objects, d)
            if o > 0: bad["draht"].append(tag + (round(o, 2),))
            seen = visibility(eye, v, f, d); n[{"visible": "sichtbar", "partial": "teilweise", "hidden": "verdeckt"}[seen]] += 1
            if d.get("visibility") != seen: bad["sichtbarkeit"].append(tag + (d.get("visibility", "fehlt"), seen))
        bodies = [capsules(v, objects, d, j) for j, d in enumerate(darts)]
        for (i, p), (j, q) in itertools.combinations(enumerate(bodies), 2):
            n["paare"] += 1; deep = max(r1 + r2 - segments_gap(a, b, c, d) for a, b, r1 in p for c, d, r2 in q)
            if deep > 0: bad["dart_gegen_dart"].append((name, i, j, round(float(deep), 2)))
    report = os.path.join(folder, "validation_report.json")
    if os.path.exists(report): times = [r["build_seconds"] for r in json.load(open(report, encoding="utf8"))["results"] if "build_seconds" in r]
    slower = None
    if len(times) >= 30: k = len(times) // 3; slower = statistics.median(times[-k:]) / statistics.median(times[:k])
    ok = {k: not x for k, x in bad.items()}; ok["aufbauzeit"] = slower is not None and slower < 1.5
    return dict(bestanden=all(ok.values()), pruefungen=ok, zahlen=n, aufbauzeit=dict(median=statistics.median(times) if times else None, ende_zu_anfang=slower and round(slower, 2)), fehler=bad)


def back_project(camera, size, px):
    """Bildpunkt auf die Brettebene (z = 1 mm, ungefähre Drahthöhe)."""
    h = np.array([[*project(camera, size, p)] for p in ((0, 0, 1), (100, 0, 1), (0, 100, 1), (100, 100, 1))]); src = [(0, 0), (100, 0), (0, 100), (100, 100)]; m = []
    for (x, y), (u, w) in zip(h, src): m += [[x, y, 1, 0, 0, 0, -u * x, -u * y, -u], [0, 0, 0, x, y, 1, -w * x, -w * y, -w]]
    g = np.linalg.svd(np.array(m, float))[2][-1].reshape(3, 3) @ np.array([*px, 1]); return g[:2] / g[2]


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser(); p.add_argument("ordner"); p.add_argument("--empty-every", type=int, default=10); a = p.parse_args(argv)
    r = check_folder(a.ordner, a.empty_every); z = r["zahlen"]
    json.dump(r, open(os.path.join(a.ordner, "abnahme.json"), "w", encoding="utf8"), indent=1, ensure_ascii=False, default=float)
    print("%d Szenen, %d Darts, %d Paare, %d ohne Dart | sichtbar %d, teilweise %d, verdeckt %d" % tuple(z[k] for k in ("szenen", "darts", "paare", "leer", "sichtbar", "teilweise", "verdeckt")))
    for k, good in r["pruefungen"].items(): print("%-16s %s" % (k, "OK" if good else "FEHLER " + (str(len(r["fehler"][k])) + "x, z. B. " + str(r["fehler"][k][0]) if k in r["fehler"] else str(r["aufbauzeit"]))))
    print("ABNAHME", "BESTANDEN" if r["bestanden"] else "DURCHGEFALLEN"); sys.stdout.flush()
    raise SystemExit(0 if r["bestanden"] else 1)


if __name__ == "__main__": main()
