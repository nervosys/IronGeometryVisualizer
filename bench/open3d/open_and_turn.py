"""Opens a file in Open3D, turns the camera around it, and prints how long each step took as JSON.
The counterpart of crates/igv-mobile/examples/open_and_turn.rs: open_and_turn.py FILE [WIDTH HEIGHT FRAMES PNG]."""
import json
import statistics
import sys
import time

import open3d as o3d

file = sys.argv[1]
width, height, frames = (int(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((2, 1600), (3, 1000), (4, 120)))
ms = lambda t: (time.perf_counter() - t) * 1e3

start = time.perf_counter()
if "cloud" in file:
    shape = o3d.io.read_point_cloud(file)
else:
    shape = o3d.io.read_triangle_mesh(file)
    if not shape.has_vertex_normals():
        shape.compute_vertex_normals()  # without them Open3D draws it unlit
load = ms(start)
assert not shape.is_empty()
view = o3d.visualization.Visualizer()
assert view.create_window(width=width, height=height, visible=False)
view.add_geometry(shape)
view.poll_events()
view.capture_screen_float_buffer(do_render=True)
first = ms(start)
turn, draw = [], []
for _ in range(frames):
    t = time.perf_counter()
    view.get_view_control().rotate(2000 / frames, 0)
    view.poll_events()
    view.capture_screen_float_buffer(do_render=True)
    turn.append(ms(t))
    # The same copy without drawing; the difference is the drawing.
    t = time.perf_counter()
    view.capture_screen_float_buffer(do_render=False)
    draw.append(turn[-1] - ms(t))
if len(sys.argv) > 5:
    view.capture_screen_image(sys.argv[5], do_render=True)
print(json.dumps({"load_ms": round(load, 1), "first_ms": round(first, 1), "frame_ms": round(statistics.median(turn), 2), "draw_ms": round(statistics.median(draw), 2)}))
