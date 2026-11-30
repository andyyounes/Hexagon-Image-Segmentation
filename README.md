# Hexagonal field coverage (Python)

Plans drone waypoints over a field using a hexagonal grid. This is the Python port of an earlier C++ version.

## What `hex_grid.py` does

- Builds a rotated hexagonal grid and takes each cell centre as a waypoint.
- Keeps the waypoints inside a circular fence and outside two circular no-go zones.
- Reorders them with SciPy's assignment solver and plots the result. This does not guarantee a single continuous shortest tour.

It works on geometry only: this code does not load or process camera images.

## Run

```bash
pip install numpy matplotlib scipy
python hex_grid.py
```
