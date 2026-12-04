import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from ordercal.schema import validate_clean_record
from ordercal.io import sha256_file


def parse_timestamp(value):
    h, m, s = value.strip().split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def read_events(path, dataset):
    grouped = defaultdict(list)

    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            video_id = row["video_id"].strip()

            if dataset == "ek100":
                start = parse_timestamp(row["start_timestamp"])
                end = parse_timestamp(row["stop_timestamp"])
                ann_id = row["narration_id"]
                label = row.get("narration", "").strip()

                if not label:
                    label = (
                        row.get("verb", "") + " " +
                        row.get("noun", "")
                    ).strip()

                modality = "video_action"
                event_id = f"ek100_{ann_id}"

            else:
                start = parse_timestamp(row["start_timestamp"])
                end = parse_timestamp(row["stop_timestamp"])
                ann_id = row["annotation_id"]
                label = row.get("description", "").strip()
                if not label:
                    label = row.get("class", "").strip()

                modality = "audio_event"
                event_id = f"epicsounds_{ann_id}"

            if not math.isfinite(start) or not math.isfinite(end):
                raise ValueError(f"Invalid timestamp: {ann_id}")

            if end < start:
                raise ValueError(f"Invalid interval: {ann_id}")

            grouped[video_id].append({
                "event_id": event_id,
                "modality": modality,
                "start_time": start,
                "end_time": end,
                "label": label,
            })

    return grouped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ek-csv", required=True)
    parser.add_argument("--es-csv", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()

    ek_path = Path(args.ek_csv)
    es_path = Path(args.es_csv)
    output = Path(args.output)
    manifest_path = Path(args.manifest)

    if output.exists() or manifest_path.exists():
        raise FileExistsError(
            "Output already exists. Do not overwrite previous data."
        )

    ek = read_events(ek_path, "ek100")
    es = read_events(es_path, "epicsounds")

    common = sorted(set(ek) & set(es))

    if not common:
        raise RuntimeError("No common video IDs between the two splits.")

    records = []

    for video_id in common:
        events = ek[video_id] + es[video_id]
        events.sort(
            key=lambda x: (
                x["start_time"],
                x["end_time"],
                x["event_id"],
            )
        )

        record = {
            "schema_version": "ordercal.events.v1",
            "sample_id": video_id,
            "events": events,
            "metadata": {
                "source": "EPIC-KITCHENS-100+EPIC-SOUNDS",
                "split": "validation",
                "video_id": video_id,
                "synthetic_only": False,
            },
        }

        # Do not create correspondence_id:
        # proximity in time is not a verified event correspondence.
        validate_clean_record(record)
        records.append(record)

    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("x", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(
                record, ensure_ascii=False, sort_keys=True
            ) + "\n")

    action_count = sum(len(ek[v]) for v in common)
    audio_count = sum(len(es[v]) for v in common)

    manifest = {
        "dataset": "EPIC-KITCHENS-100 + EPIC-SOUNDS",
        "split": "validation",
        "ek100_video_count": len(ek),
        "epic_sounds_video_count": len(es),
        "common_video_count": len(common),
        "video_action_events": action_count,
        "audio_events": audio_count,
        "total_events": action_count + audio_count,
        "cross_modal_correspondence_labels": False,
        "ek100_csv_sha256": sha256_file(ek_path),
        "epic_sounds_csv_sha256": sha256_file(es_path),
        "output_jsonl": str(output),
    }

    with manifest_path.open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print("========== EPIC DATA PREPARATION ==========")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
