"""Export the authoritative input contracts without calling any service."""

import json
from pathlib import Path

from .window_memory import RECORD_SCHEMA, writer_contract

from .agent_protocol import (
    COMPACT_SCHEMA,
    OUTPUT_SCHEMA,
    MEMORY_RECORD,
    TOOL,
    TREE_ARGUMENTS,
    ACTIVITY_ARGUMENTS,
    model_contract,
)


def main():
    directory = Path(__file__).parent / "schemas"
    directory.mkdir(exist_ok=True)
    current = model_contract(
        {
            "features": {"hierarchical_memory": True, "activity_memory":True, "window_memory":True},
            "enabled_tools": [
                "memory_retrieve",
                "memory_browse",
                "memory_inspect",
                "image_crop",
                "read_result",
                "delegate",
                "profile_search",
            ],
        }
    )[1]
    documents = {
        "foreground.schema.json": current,
        "foreground.memory-update.schema.json": writer_contract()[1],
        "tasks.schema.json": current["properties"]["tasks"]["items"],
        "foreground.legacy.schema.json": OUTPUT_SCHEMA,
        "compact.schema.json": COMPACT_SCHEMA,
        "memory.record.schema.json": RECORD_SCHEMA,
        "tools.schema.json": current["properties"]["tools"]["items"],
        "foreground.hierarchy.schema.json": current,
        "memory_retrieve.hierarchy.arguments.schema.json": TREE_ARGUMENTS[
            "memory_retrieve"
        ],
    }
    for branch in current['properties']['tools']['items']['oneOf']:
        name = branch["properties"]["name"]["const"]
        documents[name + ".arguments.schema.json"] = branch["properties"]["arguments"]
    for name, value in documents.items():
        (directory / name).write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n"
        )
    (directory / "memory_record.arguments.schema.json").unlink(missing_ok=True)
    (directory / 'keyframe_write.arguments.schema.json').unlink(missing_ok=True)
    (directory / 'memory_expand.arguments.schema.json').unlink(missing_ok=True)
    print(f"Exported {len(documents)} runtime schemas to {directory}")


if __name__ == "__main__":
    main()
