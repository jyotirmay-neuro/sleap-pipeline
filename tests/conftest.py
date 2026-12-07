

# Recording-specific tests are available when the local workflow directory exists.
from pathlib import Path

if not (Path(__file__).resolve().parents[1] / "workflow_scripts" / "03_post_processing.py").exists():
    collect_ignore = [
        "test_analysis_notebook.py", "test_correction_flow.py",
        "test_cross_session.py", "test_post_position_source.py",
        "test_post_body_position.py", "test_workflow_node_agnostic.py",
        "test_track_dipui_handling.py", "test_workflow_prep_regions.py",
    ]
