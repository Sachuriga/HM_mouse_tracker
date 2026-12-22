# HM_mouse_tracker

Camera recording and mouse tracking for the HexMaze.

- `src/trackit`: the tracker, with trial-by-trial logging of visited nodes
- `src/camcorder`: CamCorder, a multi-camera recorder by Ronny Eichler (MIT License, see
  `src/camcorder/LICENSE`)

## Requirements

Python with Tk, and:

```bash
pip install numpy opencv-python PyYAML setuptools
```

## Tracker

```bash
cd src/trackit
python trackit.py
```

Enter the track master, mouse ID and date, then choose the video files and a folder to
save to. Camera and frame settings are in `resources/default_config.yml`, and the maze
nodes are in `resources/default_nodes.yml`.

| Key | Action |
| --- | --- |
| `t` or `.` | Start or stop a trial |
| `r` | Start or stop recording |
| `space` | Pause the display (acquisition continues) |
| `m` | Reset the tracker masks |
| `q` | Quit |

## CamCorder

`main.py` reads `overlay_vstack_rel.csv` from the current folder, so run it from there:

```bash
cd src/camcorder
pip install -e .
cd camcorder
python main.py -i 0 1 -o /path/to/output
```

`-i` lists the cameras or video files. Press `r` to start or stop recording and `q` to quit.
