"""Trains the two models the worklet demos use, on synthetic data.

    python scripts/train_worklet_models.py   # from example-expo/

- models/swipe.lk.json: a swipe's direction (left, right, up, down, or tap)
  from where a pan gesture ended: translation and velocity. Scored in a
  Reanimated gesture callback.
- models/light.lk.json: where the light is in the camera's view (left,
  center, right, even, or dark) from the mean brightness of a 3x3 grid over
  the frame. Scored in a VisionCamera frame processor.

Both files embed a parity sample, which the app's launch check runs.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from learnkit_export import export

OUT = Path(__file__).resolve().parent.parent / "models"
rng = np.random.default_rng(7)


def swipes(n=4000):
    directions = {"right": 0.0, "down": 90.0, "left": 180.0, "up": 270.0}  # screen y grows downwards
    rows, labels = [], []
    for _ in range(n):
        label = rng.choice(list(directions) + ["tap"], p=[0.22, 0.22, 0.22, 0.22, 0.12])
        if label == "tap":
            distance, speed, angle = rng.uniform(0, 12), rng.uniform(0, 150), rng.uniform(0, 360)
        else:
            distance, speed = rng.uniform(30, 350), rng.uniform(150, 3000)
            angle = directions[label] + rng.normal(0, 14)
        a = np.radians(angle)
        noise = rng.normal(0, 0.15, 2)
        rows.append({
            "translationX": distance * np.cos(a),
            "translationY": distance * np.sin(a),
            "velocityX": speed * (np.cos(a) + noise[0]),
            "velocityY": speed * (np.sin(a) + noise[1]),
        })
        labels.append(label)
    return pd.DataFrame(rows), np.array(labels)


CELLS = [f"{row}_{col}" for row in ("top", "middle", "bottom") for col in ("left", "center", "right")]


def light(n=6000):
    rows, labels = [], []
    for _ in range(n):
        base = rng.uniform(5, 200)
        grid = np.full((3, 3), base) + rng.normal(0, 6, (3, 3))
        kind = rng.choice(["left", "center", "right", "even"], p=[0.25, 0.25, 0.25, 0.25])
        if kind != "even":
            col = ["left", "center", "right"].index(kind)
            grid[:, col] += rng.uniform(30, 120)
            grid[:, max(col - 1, 0)] += rng.uniform(0, 20)
            grid[:, min(col + 1, 2)] += rng.uniform(0, 20)
        grid = np.clip(grid, 0, 255)
        columns = grid.mean(axis=0)
        if grid.mean() < 35:
            label = "dark"
        elif columns.max() - np.median(columns) > 25:
            label = ["left", "center", "right"][int(columns.argmax())]
        else:
            label = "even"
        rows.append(dict(zip(CELLS, grid.ravel())))
        labels.append(label)
    return pd.DataFrame(rows), np.array(labels)


def main():
    OUT.mkdir(exist_ok=True)
    X, y = swipes()
    swipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)
    export(swipe, OUT / "swipe.lk.json", sample=X.iloc[:40])
    print(f"swipe: training accuracy {swipe.score(X, y):.3f}")

    X, y = light()
    forest = RandomForestClassifier(n_estimators=25, max_depth=7, random_state=0).fit(X, y)
    export(forest, OUT / "light.lk.json", sample=X.iloc[:40])
    print(f"light: training accuracy {forest.score(X, y):.3f}")


if __name__ == "__main__":
    main()
