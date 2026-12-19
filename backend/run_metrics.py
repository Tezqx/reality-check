"""Print evaluation metrics.  python run_metrics.py [--n 20] [--noise 1.0] [--seed 7]"""
import argparse
import json

from reality_check.evaluation import evaluate

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=20)
p.add_argument("--noise", type=float, default=1.0, help="camera noise sigma per axis, mm")
p.add_argument("--seed", type=int, default=7)
a = p.parse_args()

m = evaluate(n=a.n, seed=a.seed, noise_mm=a.noise)
print(f"cases {m['cases']}  noise {m['noise_mm']} mm  seed {m['seed']}")
print(f"accuracy            {m['accuracy']:.1%}")
print(f"shift accuracy      {m['shift_accuracy']:.1%}")
print(f"obstacle handled    {m['obstacle_catch_rate']:.1%}  "
      f"(rerouted {m['obstacle_rerouted']}, stopped {m['obstacle_stopped']})")
print(f"unsafe runs         {m['unsafe_runs']}")
print(f"hand catch rate     {m['hand_catch_rate']:.1%}")
print(f"false stops         {m['false_stops']} ({m['false_stop_rate']:.1%})")
print(f"missed stops        {m['missed_stops']}")
print(f"check time          mean {m['check_ms_mean']} ms, p95 {m['check_ms_p95']} ms")
print("confusion (expected -> got):", json.dumps(m["confusion_expected_vs_got"]))
