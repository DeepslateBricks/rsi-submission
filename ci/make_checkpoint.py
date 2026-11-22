"""Build a minimal contest.cpu-mlp.v1 checkpoint (no model_spec.json)."""
import json, sys, zipfile, io
import numpy as np

out, task = sys.argv[1], sys.argv[2]
if task == "classification":
    paths = ['[["key","features"],["index",%d]]' % i for i in range(4)]
    classes = ["Alpha", "Beta"]
    hidden, output = 3, len(classes)
else:
    paths = ['[["key","features"],["index",%d]]' % i for i in range(4)]
    classes = []
    hidden, output = 3, 1
meta = {"format": "contest.cpu-mlp.v1", "device": "cpu", "task": task,
        "paths": paths, "classes": classes, "hidden": hidden, "seed": 42,
        "epochs": 1, "steps": 1, "learning_rate": 0.003, "batch_size": 2,
        "parameter_count": 4 * hidden + hidden + hidden * output + output,
        "target_mean": 0.0, "target_scale": 1.0}
rng = np.random.default_rng(42)
arrays = {"w1": rng.normal(0, 0.1, (4, hidden)), "b1": np.zeros(hidden),
          "w2": rng.normal(0, 0.1, (hidden, output)), "b2": np.zeros(output),
          "mean": np.zeros(4), "scale": np.ones(4),
          "metadata": np.array(json.dumps(meta, sort_keys=True,
                                          separators=(",", ":"), allow_nan=False))}
for name in ("w1", "b1", "w2", "b2"):
    arrays["adam_first_" + name] = np.zeros_like(arrays[name])
    arrays["adam_second_" + name] = np.zeros_like(arrays[name])
with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as z:
    for name in sorted(arrays):
        buf = io.BytesIO()
        np.lib.format.write_array(buf, arrays[name], allow_pickle=False)
        info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
        z.writestr(info, buf.getvalue())
print("wrote", out)
