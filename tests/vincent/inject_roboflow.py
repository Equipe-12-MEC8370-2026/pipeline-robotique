import json
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

"""This is used for injecting Roboflow annotations into an existing LeRobot dataset Parquet table. 
It reads the exported Roboflow JSON, processes the segments, and updates the Parquet table 
with new language_persistent and language_events columns. It also updates the meta/info.json file to register the new features."""

# 1. Paths to your exported Roboflow JSON and local LeRobot dataset
ROBOFLOW_JSON = Path("datasets/roboflow_exports/train/_annotations.json")  # Update if your JSON filename differs
DATASET_ROOT = Path("datasets/svla_full")
PARQUET_PATH = DATASET_ROOT / "data/chunk-000/file-000.parquet"
INFO_JSON_PATH = DATASET_ROOT / "meta/info.json"
FPS = 30

# 2. Load Roboflow annotations & existing LeRobot Parquet table
with open(ROBOFLOW_JSON, "r", encoding="utf-8") as f:
    rf_data = json.load(f)

table = pq.read_table(PARQUET_PATH)
df = table.to_pandas()
num_frames = len(df)

persistent_col = [[] for _ in range(num_frames)]
events_col = [[] for _ in range(num_frames)]

# 3. Read directly from rf_data["segments"] and sort chronologically by start_frame
segments = sorted(rf_data.get("segments", []), key=lambda s: int(s["start_frame"]))

for seg in segments:
    label = str(seg["label"]).strip()
    start_frame = max(0, min(num_frames - 1, int(seg["start_frame"])))
    end_frame = max(start_frame, min(num_frames - 1, int(seg["end_frame"])))

    # Use episode-relative timestamp if available in Parquet, otherwise global video timestamp
    if "timestamp" in df.columns:
        start_sec = float(df.loc[start_frame, "timestamp"])
    else:
        start_sec = float(seg.get("timestamp_start_us", 0)) / 1_000_000.0

    event_obj = {
        "role": "assistant",
        "content": label,
        "style": "subtask",
        "timestamp": start_sec,
        "camera": None,
        "tool_calls": None,
    }

    # Fire language_events ONLY on start_frame
    events_col[start_frame] = [event_obj]

    # Populate language_persistent across every frame in [start_frame, end_frame]
    for idx in range(start_frame, end_frame + 1):
        persistent_col[idx] = [event_obj]

# 4. Write updated Parquet table back to disk
lang_struct = pa.struct([
    ("role", pa.string()),
    ("content", pa.string()),
    ("style", pa.string()),
    ("timestamp", pa.float64()),
    ("camera", pa.string()),
    ("tool_calls", pa.string()),
])
lang_list_type = pa.list_(lang_struct)

df["language_persistent"] = persistent_col
df["language_events"] = events_col

new_table = pa.Table.from_pandas(df, preserve_index=False)
new_table = new_table.set_column(
    new_table.schema.get_field_index("language_persistent"),
    "language_persistent",
    pa.array(persistent_col, type=lang_list_type),
)
new_table = new_table.set_column(
    new_table.schema.get_field_index("language_events"),
    "language_events",
    pa.array(events_col, type=lang_list_type),
)
pq.write_table(new_table, PARQUET_PATH)

# 5. Register the two new language features in meta/info.json
with open(INFO_JSON_PATH, "r", encoding="utf-8") as f:
    info = json.load(f)

info["features"]["language_persistent"] = {"dtype": "string", "shape": list((1,)), "names": None}
info["features"]["language_events"] = {"dtype": "string", "shape": list((1,)), "names": None}

with open(INFO_JSON_PATH, "w", encoding="utf-8") as f:
    json.dump(info, f, indent=4)

print(f"Successfully injected {len(segments)} subtask segments into {PARQUET_PATH}!")
