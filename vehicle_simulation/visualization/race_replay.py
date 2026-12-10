"""Interactive playback and GIF export for recorded races."""

import math
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from vehicle_simulation.simulation.race_result import CAR_NAMES, RaceResult

from .prediction_overlay import prediction_geometry


CAR_COLORS = ('#42bbff', '#ffad5c')


def replay_race(track, result: RaceResult, speed=2.0, save_path=None, show=True):
    """Play a recorded race or export the replay as a GIF."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Polygon
    from matplotlib.widgets import Button, Slider

    if show and plt.get_backend().lower() == 'agg':
        show = False
        if save_path is None:
            save_path = Path(mkdtemp(prefix='monza_replay_')) / 'race.gif'

    background, panel = '#101923', '#172431'
    ink, muted = '#e8f0f8', '#9eafc1'
    figure = plt.figure(figsize=(11, 7), facecolor=background)
    figure.canvas.manager.set_window_title('Monza Head-to-Head Replay')
    axis = figure.add_axes((0.055, 0.16, 0.62, 0.71), facecolor=background)
    axis.set_aspect('equal', adjustable='box')
    axis.set_axis_off()
    axis.set_title('MONZA', loc='left', color=ink, fontsize=23, fontweight='bold', pad=15)
    track.plot_map(axis)
    start, center, inside, outside = axis.lines
    road = np.column_stack((np.r_[inside.get_xdata(), outside.get_xdata()[::-1]],
                            np.r_[inside.get_ydata(), outside.get_ydata()[::-1]]))
    axis.add_patch(Polygon(road, facecolor=panel, edgecolor='none', zorder=0))
    start.set(color='#f2f7ff', linewidth=2.0)
    center.set(color='#667c90', linewidth=0.8, alpha=0.65)
    for edge in (inside, outside):
        edge.set(color='#91a5b8', linewidth=1.0)
    axis.margins(0.065)

    dashboard = figure.add_axes((0.71, 0.24, 0.25, 0.57), facecolor=panel)
    dashboard.set_xticks([])
    dashboard.set_yticks([])
    for edge in dashboard.spines.values():
        edge.set_visible(False)
    dashboard.text(0.08, 0.89, 'RACE REPLAY', color=ink, fontsize=13, fontweight='bold')
    clock = dashboard.text(0.08, 0.78, '', color=muted, fontsize=11)
    rows = []
    for y, name, color in zip((0.65, 0.41), CAR_NAMES, CAR_COLORS):
        dashboard.text(0.08, y, name, color=color, fontsize=14, fontweight='bold')
        rows.append(dashboard.text(0.08, y - 0.12, '', color=ink, fontsize=11, linespacing=1.5))
    outcome = dashboard.text(0.08, 0.11, '', color=ink, fontsize=10)
    prediction_key = dashboard.text(0.08, 0.025, '', color=muted, fontsize=8)

    # The contouring controller uses a 0.36 × 0.20 m vehicle envelope.
    outline = np.array([[-0.18, -0.10], [0.11, -0.10], [0.18, -0.055],
                        [0.18, 0.055], [0.11, 0.10], [-0.18, 0.10]])
    cars, trails = [], []
    forecast_lines, covariance_outlines = [], []
    for color in CAR_COLORS:
        trail, = axis.plot([], [], color=color, alpha=0.6, linewidth=1.8, zorder=3)
        forecast, = axis.plot([], [], '--', color=color, alpha=0.95, linewidth=1.45,
                              marker='.', markersize=3, zorder=3.5)
        outlines = LineCollection([], colors=color, alpha=0.53, linewidths=0.95, zorder=2.5)
        axis.add_collection(outlines, autolim=False)
        car = Polygon(outline, facecolor=color, edgecolor=ink, linewidth=0.7, zorder=4)
        axis.add_patch(car)
        trails.append(trail)
        cars.append(car)
        forecast_lines.append(forecast)
        covariance_outlines.append(outlines)

    final_frame = len(result.times) - 1
    step_time = result.times[1] - result.times[0]
    trail_frames = round(2.0 / step_time)
    interval = 1000 * step_time / speed

    def draw(frame):
        predictions = result.predictions[frame] if frame < len(result.predictions) else (None, None)
        has_prediction = has_covariance = False
        for i, (x, y, heading, distance, velocity) in enumerate(result.poses[frame]):
            cos_h, sin_h = math.cos(heading), math.sin(heading)
            rotation = np.array([[cos_h, sin_h], [-sin_h, cos_h]])
            cars[i].set_xy(outline @ rotation + [x, y])
            trace = result.poses[max(0, frame - trail_frames):frame + 1, i]
            trails[i].set_data(trace[:, 0], trace[:, 1])
            xy, ellipses = prediction_geometry(track, predictions[i])
            forecast_lines[i].set_data(xy[:, 0], xy[:, 1])
            covariance_outlines[i].set_segments(ellipses)
            has_prediction |= bool(len(xy))
            has_covariance |= bool(len(ellipses))
            lap = min(result.laps, int(distance / result.track_length) + 1)
            finish_time = result.finish_times[i]
            if finish_time is not None and finish_time <= result.times[frame]:
                rows[i].set_text(f'Finished · {finish_time:.2f} s')
            else:
                rows[i].set_text(f'Lap {lap}/{result.laps}\n{velocity:.2f} m/s')
        key = 'Dashed prediction' if has_prediction else ''
        if has_covariance:
            key += ' · 2σ ellipse'
        prediction_key.set_text(key)
        clock.set_text(f'{result.times[frame]:.2f} s')
        if frame == final_frame:
            outcome.set_text(result.summary().replace(' · ', '\n'))
        else:
            gap = result.poses[frame, 0, 3] - result.poses[frame, 1, 3]
            leader = CAR_NAMES[int(gap < 0)]
            outcome.set_text(f'{leader} leads by {abs(gap):.2f} m')

    if save_path is not None:
        print(f'Saving race replay to {save_path}…', flush=True)
        frame_stride = max(1, math.ceil((final_frame + 1) / 200), math.ceil(speed / (16 * step_time)))
        frames = list(range(0, final_frame, frame_stride)) + [final_frame]
        movie = FuncAnimation(figure, draw, frames=frames, interval=interval * frame_stride, repeat=False)
        movie.save(save_path, writer=PillowWriter(fps=speed / (step_time * frame_stride)), dpi=75)
        del movie

    if not show:
        plt.close(figure)
        return

    button_axis = figure.add_axes((0.075, 0.055, 0.105, 0.047))
    play_button = Button(button_axis, 'Pause', color='#c7d7e5', hovercolor='#e8f0f8')
    slider_axis = figure.add_axes((0.23, 0.065, 0.65, 0.025), facecolor=panel)
    slider = Slider(slider_axis, '', 0, final_frame, valinit=0, valstep=1, color=CAR_COLORS[0])
    slider.valtext.set_visible(False)
    playing = True
    timer = figure.canvas.new_timer(interval=max(1, round(interval)))

    def scrub(frame):
        draw(int(frame))
        figure.canvas.draw_idle()

    def tick():
        frame = min(int(slider.val) + 1, final_frame)
        slider.set_val(frame)
        if frame == final_frame:
            toggle()

    def toggle(_event=None):
        nonlocal playing
        playing = not playing
        if playing:
            if int(slider.val) == final_frame:
                slider.set_val(0)
            timer.start()
        else:
            timer.stop()
        play_button.label.set_text('Pause' if playing else 'Play')
        figure.canvas.draw_idle()

    def on_key(event):
        if event.key == ' ':
            toggle()

    timer.add_callback(tick)
    play_button.on_clicked(toggle)
    slider.on_changed(scrub)
    figure.canvas.mpl_connect('key_press_event', on_key)
    figure.canvas.mpl_connect('close_event', lambda _event: timer.stop())
    draw(0)
    timer.start()
    plt.show(block=True)
