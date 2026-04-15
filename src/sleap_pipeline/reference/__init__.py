"""Reference analysis scripts for the SLEAP pipeline notebook library.

Each .py file in this package is a self-contained notebook cell (or small
set of cells) that can be copied into a Jupyter notebook via::

    sleap-pipeline --list-reference
    sleap-pipeline --add-block locomotion_advanced

Scripts assume the standard per-video notebook environment:
    tracks       — np.ndarray (frames, animals, nodes, 2)
    node_names   — list[str]
    track_names  — list[str]
    perframe     — pd.DataFrame  (frame, time_sec, track_id, x_px, y_px,
                                   velocity_px_s, freezing, angular_vel_deg_s,
                                   zone, ...)
    interanimal  — pd.DataFrame  (frame, time_sec, track_a, track_b,
                                   distance_px, ...)
    summary      — pd.DataFrame  (track_id, total_distance_px, ...)
    FPS          — float
    DATA_DIR     — pathlib.Path
"""
