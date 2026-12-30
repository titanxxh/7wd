"""Index local BGA headers and join pre-game ratings by table and player ID."""
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys


def rows(path):
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as stream:
            yield from csv.DictReader(stream)


def header(path):
    # The capture writer puts the multi-megabyte replay after the metadata.
    with path.open("rb") as stream:
        prefix = stream.read(4096)
        head, marker, _ = prefix.partition(b',\n  "replay":')
        if marker:
            return json.loads(head + b"}")
        stream.seek(0)
        return json.load(stream)


def catalog(root):
    scans = sorted(root.glob("alltime-elo-top100-*"))
    scans += sorted((root / "incremental-elo-scans").glob("alltime-elo-top100-*"))
    files = {p.stem: p for p in root.glob("[0-9]*.json") if p.stem.isdecimal() and p.is_file()}
    metadata = {}
    rankings = {}
    for scan in scans:
        for row in rows(scan / "games.csv"):
            key = row["table_id"]
            if key in files:
                metadata[key] = row
        for row in rows(scan / "players.csv"):
            rankings.setdefault(row["captured_at"], []).append(row)

    games = []
    for key, path in files.items():
        try:
            data = header(path)
            if (data["kind"] != "seven-wonders-duel-bga-replay"
                    or str(data["source"]["table_id"]) != key
                    or not all(data["ruleset"].get(k) for k in ("base_game", "pantheon", "agora"))
                    or len(data["players"]) != 2):
                continue
            row = metadata.get(key, {})
            ratings = {row[f"player_{i}_id"]: float(row[f"player_{i}_elo_before"]) or None
                       for i in (1, 2) if row.get(f"player_{i}_elo_before")}
            players = [{"id": str(p["source_id"]), "name": p["name"],
                        "elo": ratings.get(str(p["source_id"]))} for p in data["players"]]
            games.append(dict(id=key, players=players, time=row.get("finished_at"),
                              normal=row.get("game_end_status") == "normal_end"))
        except (KeyError, ValueError, TypeError, OSError):
            continue

    if rankings:
        latest = max(rankings)
        recommend(games, rankings[latest], datetime.fromisoformat(latest.replace("Z", "+00:00")))
    return games


def recommend(games, ranking, as_of):
    cutoff = (as_of - timedelta(days=30)).astimezone(timezone.utc).isoformat()
    candidates = {}
    for game in games:
        if not game["normal"] or not game["time"] or game["time"] < cutoff:
            continue
        players = game["players"]
        if any((p["elo"] or 0) <= 1800 for p in players):
            continue
        for i, player in enumerate(players):
            candidates.setdefault(player["id"], []).append((players[1-i]["elo"], game["time"], game))
    count = 0
    for row in sorted(ranking, key=lambda r: int(r["rank"])):
        options = [item for item in candidates.get(row["player_id"], []) if "rank" not in item[2]]
        if options:
            game = max(options, key=lambda item: (item[0], item[1], item[2]["id"]))[2]
            game.update(rank=int(row["rank"]), featured=row["player_id"])
            count += 1
            if count == 10:
                break


if __name__ == "__main__":
    print(json.dumps(catalog(Path(sys.argv[1])), ensure_ascii=False, separators=(",", ":")))
