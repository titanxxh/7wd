#!/usr/bin/env python3

import argparse
import hashlib
import itertools
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EXPORTER = ROOT / "tools/ai/export_material.php"
SCHEMA_PATH = ROOT / "tools/ai/action_schema.json"
ACTION_SOURCE = ROOT / "sevenwondersduel.action.php"
WONDER_CONTRACTS_PATH = ROOT / "tools/ai/wonder_contracts.json"
GENERATED = ROOT / "cpp/generated"
UNUSED_ARGUMENT = -32768
EXPECTED_MATERIAL_COUNTS = {
    "wonders": 16,
    "buildings": 91,
    "progress_tokens": 15,
    "divinities": 16,
    "conspiracies": 16,
    "decrees": 16,
    "mythology_tokens": 10,
    "offering_tokens": 3,
}
MATERIAL_CATEGORIES = (
    "wonders",
    "buildings",
    "progress_tokens",
    "divinities",
    "conspiracies",
    "decrees",
    "mythology_tokens",
    "offering_tokens",
)
RESOURCE_NAMES = ["coin", "clay", "wood", "stone", "glass", "papyrus"]
WONDER_EVIDENCE_FIELDS = ("rule_sources", "php_tests", "cpp_tests", "diff_tests")
BUILDING_TYPES = {
    None: "kNone",
    "Brown": "kBrown",
    "Grey": "kGrey",
    "Blue": "kBlue",
    "Green": "kGreen",
    "Yellow": "kYellow",
    "Red": "kRed",
    "Purple": "kPurple",
    "Senator": "kSenator",
}
BUILDING_TYPE_ORDINALS = {
    "Brown": 1,
    "Grey": 2,
    "Blue": 3,
    "Green": 4,
    "Yellow": 5,
    "Red": 6,
    "Purple": 7,
    "Senator": 8,
}
BUILDING_SUBTYPES = {
    None: "kNone",
    "Politician": "kPolitician",
    "Conspirator": "kConspirator",
}


@dataclass(frozen=True)
class ActionEntry:
    kind_index: int
    kind: str
    arguments: tuple[int, int, int, int]
    argument_count: int
    argument_domains: tuple[str, ...]
    text: str


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha256_value(value):
    return sha256_bytes(canonical_json(value).encode())


def load_material():
    result = subprocess.run(
        ["php", str(EXPORTER)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    material = json.loads(result.stdout)
    categories = material["categories"]
    counts = {name: len(items) for name, items in categories.items()}
    if counts != EXPECTED_MATERIAL_COUNTS or sum(counts.values()) != 183:
        raise ValueError(f"Unexpected material counts: {counts}")
    for category, items in categories.items():
        if [item["id"] for item in items] != list(range(1, len(items) + 1)):
            raise ValueError(f"Non-contiguous material IDs: {category}")
        if material["category_sha256"][category] != sha256_value(items):
            raise ValueError(f"Stale category hash: {category}")
    if material["material_sha256"] != sha256_value(categories):
        raise ValueError("Stale material hash")
    return material


def load_schema():
    schema = json.loads(SCHEMA_PATH.read_text())
    if schema.get("schema_version") != 1:
        raise ValueError("Unsupported action schema version")
    return schema


def controller_signatures():
    source = ACTION_SOURCE.read_text()
    signatures = []
    pattern = re.compile(r"public function (action\w+)\(\)\s*\{")
    for match in pattern.finditer(source):
        depth = 1
        position = match.end()
        while depth and position < len(source):
            if source[position] == "{":
                depth += 1
            elif source[position] == "}":
                depth -= 1
            position += 1
        body = source[match.end() : position - 1]
        arguments = [
            (argument, required == "true")
            for argument, _, required in re.findall(
                r'self::getArg\("([^"]+)",\s*(AT_\w+),\s*(true|false)\)',
                body,
            )
        ]
        signatures.append((match.group(1), arguments))
    return [signature for signature in signatures if signature[0] != "actionAdminFunction"]


def material_lookup(material):
    return {
        category: {item["id"]: item for item in items}
        for category, items in material["categories"].items()
    }


def domain_values(name, schema, material):
    domain = schema["domains"][name]
    if "values" in domain:
        return list(domain["values"])
    if "range" in domain:
        start, end = domain["range"]
        return list(range(start, end + 1))
    if "material" in domain:
        items = material["categories"][domain["material"]]
        where = domain.get("where", {})
        return [
            item["id"]
            for item in items
            if all(item[field] in values for field, values in where.items())
        ]
    if "subsets_of" in domain:
        values = domain_values(domain["subsets_of"], schema, material)
        subsets = [
            subset
            for size in range(len(values) + 1)
            for subset in itertools.combinations(values, size)
        ]
        return sorted(subsets)
    raise ValueError(f"Unknown domain definition: {name}")


def argument_allowed(argument, value, bindings, lookup):
    if value is None:
        return True
    different_from = argument.get("different_from")
    if different_from and value == bindings[different_from]:
        return False
    same_field = argument.get("same_field_as")
    if same_field:
        category = same_field["category"]
        field = same_field["field"]
        other = bindings[same_field["argument"]]
        if lookup[category][value][field] != lookup[category][other][field]:
            return False
    return True


def constraints_hold(constraints, bindings, lookup):
    for constraint in constraints:
        left_name, right_name = constraint["arguments"]
        left = bindings[left_name]
        right = bindings[right_name]
        if constraint["type"] == "not_equal" and left == right:
            return False
        if constraint["type"] == "absolute_difference":
            if abs(left - right) != constraint["value"]:
                return False
        if constraint["type"] == "same_material_field":
            category = constraint["category"]
            field = constraint["field"]
            if lookup[category][left][field] != lookup[category][right][field]:
                return False
    return True


def action_text(kind, arguments, bindings):
    parts = []
    for argument in arguments:
        name = argument["name"]
        value = bindings[name]
        if isinstance(value, tuple):
            rendered = "[" + ",".join(str(item) for item in value) + "]"
        elif value is None:
            rendered = "_"
        else:
            rendered = str(value)
        parts.append(f"{name}={rendered}")
    return f'{kind}({",".join(parts)})'


def expand_family(family, kind_index, schema, material, lookup):
    logical_arguments = family["arguments"]
    entries = []

    def expand(index, bindings):
        if index != len(logical_arguments):
            argument = logical_arguments[index]
            values = domain_values(argument["domain"], schema, material)
            if argument.get("optional"):
                values = [None, *values]
            for value in values:
                if argument_allowed(argument, value, bindings, lookup):
                    expand(index + 1, {**bindings, argument["name"]: value})
            return
        if not constraints_hold(family.get("constraints", []), bindings, lookup):
            return
        flat = []
        flat_domains = []
        for argument in logical_arguments:
            value = bindings[argument["name"]]
            if isinstance(value, tuple):
                flat.extend(value)
                flat_domains.extend([argument["domain"]] * len(value))
            elif value is not None:
                flat.append(value)
                flat_domains.append(argument["domain"])
        if len(flat) > 4:
            raise ValueError(f'Too many arguments for {family["kind"]}')
        padded = tuple([*flat, *([UNUSED_ARGUMENT] * (4 - len(flat)))])
        entries.append(
            ActionEntry(
                kind_index,
                family["kind"],
                padded,
                len(flat),
                tuple(flat_domains),
                action_text(family["kind"], logical_arguments, bindings),
            )
        )

    expand(0, {})
    entries.sort(key=lambda entry: (entry.arguments, entry.argument_count))
    if len(entries) != family["count"]:
        raise ValueError(
            f'{family["kind"]} generated {len(entries)}, expected {family["count"]}'
        )
    return entries


def validate_controller_schema(schema):
    signatures = controller_signatures()
    families = schema["families"]
    if len(signatures) != 41 or len(families) != 41:
        raise ValueError("Controller and schema must contain 41 action families")
    for family, (controller, signature) in zip(families, signatures):
        if family["controller"] != controller:
            raise ValueError(f"Controller order mismatch: {controller}")
        schema_arguments = [
            (argument["name"], not argument.get("optional", False))
            for argument in family["arguments"]
        ]
        if schema_arguments != signature:
            raise ValueError(f"Controller argument mismatch: {controller}")
    kinds = [family["kind"] for family in families]
    if len(kinds) != len(set(kinds)):
        raise ValueError("Duplicate action kind")


def expand_actions(schema, material):
    validate_controller_schema(schema)
    lookup = material_lookup(material)
    actions = []
    for kind_index, family in enumerate(schema["families"]):
        actions.extend(expand_family(family, kind_index, schema, material, lookup))
    if len(actions) != 4506 or sum(family["count"] for family in schema["families"]) != 4506:
        raise ValueError(f"Expected 4506 actions, generated {len(actions)}")
    identities = {(action.kind_index, action.arguments, action.argument_count) for action in actions}
    strings = {action.text for action in actions}
    if len(identities) != len(actions) or len(strings) != len(actions):
        raise ValueError("Duplicate generated action")
    return actions


def pascal_case(value):
    return "".join(part.capitalize() for part in value.split("_"))


def cpp_string(value):
    return json.dumps(str(value), ensure_ascii=True)


def resource_amounts(value):
    if value == []:
        value = {}
    unknown = set(value) - set(RESOURCE_NAMES)
    if unknown:
        raise ValueError(f"Unknown resources: {sorted(unknown)}")
    values = ", ".join(str(value.get(resource, 0)) for resource in RESOURCE_NAMES)
    return f"ResourceAmounts{{{{{values}}}}}"


def resource_mask(values):
    unknown = set(values) - set(RESOURCE_NAMES)
    if unknown:
        raise ValueError(f"Unknown resources: {sorted(unknown)}")
    return sum(1 << RESOURCE_NAMES.index(value) for value in values)


def building_type(value):
    if value is False:
        value = None
    if value not in BUILDING_TYPES:
        raise ValueError(f"Unknown building type: {value}")
    return "BuildingType::" + BUILDING_TYPES[value]


def building_type_mask(values):
    return sum(1 << BUILDING_TYPE_ORDINALS[value] for value in values)


def item_initializer(item):
    return (
        f'ItemData{{{item["id"]}, {resource_amounts(item["cost"])}, '
        f'{resource_mask(item["resourceChoice"])}, {item["military"]}, '
        f'{item["victoryPoints"]}, {item["coins"]}, {item["scientificSymbol"]}}}'
    )


def wonder_initializer(item):
    return (
        f'WonderData{{{item_initializer(item)}, {str(item["extraTurn"]).lower()}, '
        f'{item["opponentCoinLoss"]}, {building_type(item["discardOpponentBuilding"])}, '
        f'{str(item["progressTokenFromBox"]).lower()}}}'
    )


def building_initializer(item):
    coins_per_type = item["coinsPerBuildingOfType"]
    coins_type = building_type(coins_per_type[0] if coins_per_type else None)
    coins_amount = coins_per_type[1] if coins_per_type else 0
    guild_types = item["guildRewardBuildingTypes"] or []
    return (
        f'BuildingData{{{item_initializer(item)}, {item["age"]}, '
        f'{building_type(item["type"])}, BuildingSubtype::{BUILDING_SUBTYPES[item["subType"]]}, '
        f'{resource_amounts(item["resources"])}, {resource_amounts(item["fixedPriceResources"])}, '
        f'{item["linkedBuilding"]}, {coins_type}, {coins_amount}, {item["coinsPerWonder"]}, '
        f'{str(item["guildRewardWonders"]).lower()}, '
        f'{str(item["guildRewardCoinTriplets"]).lower()}, {building_type_mask(guild_types)}, '
        f'{item["senateSection"]}}}'
    )


def render_array(name, type_name, items, initializer):
    lines = [f"const std::array<{type_name}, {len(items)}> {name}{{{{"]
    lines.extend(f"    {initializer(item)}," for item in items)
    lines.append("}};")
    return "\n".join(lines)


def render_material_header(
    material, input_hashes, input_sha256, wonder_contract_sha256
):
    counts = material["categories"]
    category_hashes = material["category_sha256"]
    return f'''#ifndef SEVEN_WONDERS_DUEL_CPP_GENERATED_MATERIAL_DATA_H_
#define SEVEN_WONDERS_DUEL_CPP_GENERATED_MATERIAL_DATA_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace open_spiel::seven_wonders_duel::generated {{

enum class Resource : std::uint8_t {{
  kCoin,
  kClay,
  kWood,
  kStone,
  kGlass,
  kPapyrus,
  kCount,
}};

enum class BuildingType : std::uint8_t {{
  kNone,
  kBrown,
  kGrey,
  kBlue,
  kGreen,
  kYellow,
  kRed,
  kPurple,
  kSenator,
}};

enum class BuildingSubtype : std::uint8_t {{ kNone, kPolitician, kConspirator }};

struct ResourceAmounts {{
  std::array<std::int16_t, static_cast<std::size_t>(Resource::kCount)> values;
  constexpr std::int16_t operator[](Resource resource) const {{
    return values[static_cast<std::size_t>(resource)];
  }}
}};

struct ItemData {{
  std::int16_t id;
  ResourceAmounts cost;
  std::uint16_t resource_choice_mask;
  std::int16_t military;
  std::int16_t victory_points;
  std::int16_t coins;
  std::int16_t scientific_symbol;
}};

struct WonderData {{
  ItemData item;
  bool extra_turn;
  std::int16_t opponent_coin_loss;
  BuildingType discard_opponent_building;
  bool progress_token_from_box;
}};

struct BuildingData {{
  ItemData item;
  std::int16_t age;
  BuildingType type;
  BuildingSubtype subtype;
  ResourceAmounts resources;
  ResourceAmounts fixed_price_resources;
  std::int16_t linked_building;
  BuildingType coins_per_building_type;
  std::int16_t coins_per_building_amount;
  std::int16_t coins_per_wonder;
  bool guild_reward_wonders;
  bool guild_reward_coin_triplets;
  std::uint16_t guild_reward_building_types_mask;
  std::int16_t senate_section;
}};

struct DivinityData {{ ItemData item; std::int16_t type; }};
struct MythologyTokenData {{ ItemData item; std::int16_t type; }};
struct OfferingTokenData {{ ItemData item; std::int16_t discount; }};
struct InputFileHash {{ std::string_view path; std::string_view sha256; }};

inline constexpr std::size_t kMaterialKindCount = 8;
inline constexpr std::size_t kMaterialCount = 183;
inline constexpr std::array<std::size_t, kMaterialKindCount> kMaterialCategoryCounts{{{{
    {", ".join(str(len(counts[name])) for name in MATERIAL_CATEGORIES)}
}}}};
inline constexpr std::string_view kMaterialSha256 = {cpp_string(material["material_sha256"])};
inline constexpr std::string_view kMaterialInputSha256 = {cpp_string(input_sha256)};
inline constexpr std::string_view kWonderContractSha256 = {cpp_string(wonder_contract_sha256)};
inline constexpr std::array<std::string_view, kMaterialKindCount> kMaterialCategorySha256{{{{
    {", ".join(cpp_string(category_hashes[name]) for name in MATERIAL_CATEGORIES)}
}}}};

extern const std::array<WonderData, 16> kWonders;
extern const std::array<BuildingData, 91> kBuildings;
extern const std::array<ItemData, 15> kProgressTokens;
extern const std::array<DivinityData, 16> kDivinities;
extern const std::array<ItemData, 16> kConspiracies;
extern const std::array<ItemData, 16> kDecrees;
extern const std::array<MythologyTokenData, 10> kMythologyTokens;
extern const std::array<OfferingTokenData, 3> kOfferingTokens;
extern const std::array<InputFileHash, {len(input_hashes)}> kMaterialInputFiles;

}}

#endif
'''


def render_material_source(material, input_hashes):
    categories = material["categories"]
    chunks = [
        '#include "cpp/generated/material_data.h"',
        "",
        "namespace open_spiel::seven_wonders_duel::generated {",
        "",
        render_array("kWonders", "WonderData", categories["wonders"], wonder_initializer),
        "",
        render_array("kBuildings", "BuildingData", categories["buildings"], building_initializer),
        "",
        render_array("kProgressTokens", "ItemData", categories["progress_tokens"], item_initializer),
        "",
        render_array(
            "kDivinities",
            "DivinityData",
            categories["divinities"],
            lambda item: f'DivinityData{{{item_initializer(item)}, {item["type"]}}}',
        ),
        "",
        render_array("kConspiracies", "ItemData", categories["conspiracies"], item_initializer),
        "",
        render_array("kDecrees", "ItemData", categories["decrees"], item_initializer),
        "",
        render_array(
            "kMythologyTokens",
            "MythologyTokenData",
            categories["mythology_tokens"],
            lambda item: f'MythologyTokenData{{{item_initializer(item)}, {item["type"]}}}',
        ),
        "",
        render_array(
            "kOfferingTokens",
            "OfferingTokenData",
            categories["offering_tokens"],
            lambda item: f'OfferingTokenData{{{item_initializer(item)}, {item["discount"]}}}',
        ),
        "",
        f"const std::array<InputFileHash, {len(input_hashes)}> kMaterialInputFiles{{{{",
    ]
    chunks.extend(
        f"    InputFileHash{{{cpp_string(path)}, {cpp_string(digest)}}},"
        for path, digest in input_hashes.items()
    )
    chunks.extend(["}};", "", "}", ""])
    return "\n".join(chunks)


def render_action_header(schema, action_sha256):
    enum_values = "\n".join(
        f'  k{pascal_case(family["kind"])},' for family in schema["families"]
    )
    return f'''#ifndef SEVEN_WONDERS_DUEL_CPP_GENERATED_ACTION_REGISTRY_H_
#define SEVEN_WONDERS_DUEL_CPP_GENERATED_ACTION_REGISTRY_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace open_spiel::seven_wonders_duel::generated {{

using ActionId = int;
inline constexpr std::int16_t kUnusedArgument = {UNUSED_ARGUMENT};
inline constexpr std::size_t kActionFamilyCount = 41;
inline constexpr ActionId kNumDistinctActions = 4506;
inline constexpr std::string_view kActionSha256 = {cpp_string(action_sha256)};

enum class ActionKind : std::uint8_t {{
{enum_values}
}};

struct CanonicalAction {{
  ActionKind kind;
  std::array<std::int16_t, 4> arguments;
  std::uint8_t argument_count;

  friend constexpr bool operator==(const CanonicalAction& left,
                                   const CanonicalAction& right) {{
    return left.kind == right.kind && left.arguments == right.arguments &&
           left.argument_count == right.argument_count;
  }}
  friend constexpr bool operator<(const CanonicalAction& left,
                                  const CanonicalAction& right) {{
    if (left.kind != right.kind) return left.kind < right.kind;
    if (left.arguments != right.arguments) return left.arguments < right.arguments;
    return left.argument_count < right.argument_count;
  }}
}};

struct ActionFamily {{
  ActionKind kind;
  std::string_view controller;
  std::string_view name;
  std::uint16_t count;
  std::uint8_t minimum_argument_count;
  std::uint8_t maximum_argument_count;
}};

extern const std::array<ActionFamily, kActionFamilyCount> kActionFamilies;
extern const std::array<CanonicalAction, kNumDistinctActions> kActionRegistry;
extern const std::array<std::string_view, kNumDistinctActions> kActionStrings;

std::optional<ActionId> EncodeAction(const CanonicalAction& action);
const CanonicalAction* DecodeAction(ActionId action_id);
std::string_view ActionToString(ActionId action_id);
std::optional<ActionId> ParseAction(std::string_view text);

}}

#endif
'''


def render_action_source(schema, actions):
    family_ranges = []
    offset = 0
    for index, family in enumerate(schema["families"]):
        family_actions = actions[offset : offset + family["count"]]
        counts = [action.argument_count for action in family_actions]
        family_ranges.append(
            f'    ActionFamily{{ActionKind::k{pascal_case(family["kind"])}, '
            f'{cpp_string(family["controller"])}, {cpp_string(family["kind"])}, '
            f'{family["count"]}, {min(counts)}, {max(counts)}}},'
        )
        offset += family["count"]
    action_lines = []
    string_lines = []
    for action in actions:
        arguments = ", ".join(str(value) for value in action.arguments)
        action_lines.append(
            f'    CanonicalAction{{ActionKind::k{pascal_case(action.kind)}, '
            f'{{{{{arguments}}}}}, {action.argument_count}}},'
        )
        string_lines.append(f"    {cpp_string(action.text)},")
    return f'''#include "cpp/generated/action_registry.h"

#include <algorithm>

namespace open_spiel::seven_wonders_duel::generated {{

const std::array<ActionFamily, kActionFamilyCount> kActionFamilies{{{{
{chr(10).join(family_ranges)}
}}}};

const std::array<CanonicalAction, kNumDistinctActions> kActionRegistry{{{{
{chr(10).join(action_lines)}
}}}};

const std::array<std::string_view, kNumDistinctActions> kActionStrings{{{{
{chr(10).join(string_lines)}
}}}};

std::optional<ActionId> EncodeAction(const CanonicalAction& action) {{
  if (action.argument_count > action.arguments.size()) return std::nullopt;
  for (std::size_t index = action.argument_count; index < action.arguments.size(); ++index) {{
    if (action.arguments[index] != kUnusedArgument) return std::nullopt;
  }}
  const auto iterator = std::lower_bound(kActionRegistry.begin(), kActionRegistry.end(), action);
  if (iterator == kActionRegistry.end() || *iterator != action) return std::nullopt;
  return static_cast<ActionId>(iterator - kActionRegistry.begin());
}}

const CanonicalAction* DecodeAction(ActionId action_id) {{
  if (action_id < 0 || action_id >= kNumDistinctActions) return nullptr;
  return &kActionRegistry[action_id];
}}

std::string_view ActionToString(ActionId action_id) {{
  if (action_id < 0 || action_id >= kNumDistinctActions) return {{}};
  return kActionStrings[action_id];
}}

std::optional<ActionId> ParseAction(std::string_view text) {{
  const auto iterator = std::find(kActionStrings.begin(), kActionStrings.end(), text);
  if (iterator == kActionStrings.end()) return std::nullopt;
  return static_cast<ActionId>(iterator - kActionStrings.begin());
}}

}}
'''


def wonder_contract_coverage(entries):
    branches = [branch for entry in entries for branch in entry["branches"]]
    return {
        "complete_contracts": sum(
            all(
                all(branch[field] for field in WONDER_EVIDENCE_FIELDS)
                for branch in entry["branches"]
            )
            for entry in entries
        ),
        "total_contracts": len(entries),
        "complete_branches": sum(
            all(branch[field] for field in WONDER_EVIDENCE_FIELDS)
            for branch in branches
        ),
        "total_branches": len(branches),
    }


def build_outputs(material, schema, actions):
    wonder_contracts = json.loads(WONDER_CONTRACTS_PATH.read_text())
    wonder_contract_sha256 = sha256_value(wonder_contracts)
    input_hashes = dict(material["source_sha256"])
    input_hashes["sevenwondersduel.action.php"] = sha256_bytes(ACTION_SOURCE.read_bytes())
    input_hashes["tools/ai/action_schema.json"] = sha256_bytes(SCHEMA_PATH.read_bytes())
    input_hashes["tools/ai/wonder_contracts.json"] = sha256_bytes(
        WONDER_CONTRACTS_PATH.read_bytes()
    )
    input_hashes["tools/ai/generate.py"] = sha256_bytes(Path(__file__).read_bytes())
    input_hashes = dict(sorted(input_hashes.items()))
    input_sha256 = sha256_value(input_hashes)
    action_contract = [
        {
            "kind": action.kind,
            "arguments": list(action.arguments[: action.argument_count]),
            "argument_count": action.argument_count,
            "text": action.text,
        }
        for action in actions
    ]
    action_sha256 = sha256_value(action_contract)
    summary = {
        "schema_version": 1,
        "action_family_count": len(schema["families"]),
        "action_count": len(actions),
        "material_count": sum(len(items) for items in material["categories"].values()),
        "action_sha256": action_sha256,
        "material_sha256": material["material_sha256"],
        "wonder_contract_sha256": wonder_contract_sha256,
        "wonder_contract_coverage": {
            "wonders": wonder_contract_coverage(wonder_contracts["contracts"]),
            "cross_contracts": wonder_contract_coverage(
                wonder_contracts["cross_contracts"]
            ),
        },
        "input_sha256": input_sha256,
        "category_counts": {
            category: len(items) for category, items in material["categories"].items()
        },
        "category_sha256": material["category_sha256"],
        "input_files": input_hashes,
    }
    outputs = {
        GENERATED / "material_data.h": render_material_header(
            material, input_hashes, input_sha256, wonder_contract_sha256
        ),
        GENERATED / "material_data.cc": render_material_source(material, input_hashes),
        GENERATED / "action_registry.h": render_action_header(schema, action_sha256),
        GENERATED / "action_registry.cc": render_action_source(schema, actions),
        GENERATED / "schema_manifest.json": json.dumps(
            summary, ensure_ascii=False, indent=2, sort_keys=True
        )
        + "\n",
    }
    return outputs, summary


def generate(check, summary_only):
    material = load_material()
    schema = load_schema()
    actions = expand_actions(schema, material)
    outputs, summary = build_outputs(material, schema, actions)
    if summary_only:
        print(canonical_json(summary))
        return
    if check:
        stale = [
            str(path.relative_to(ROOT))
            for path, expected in outputs.items()
            if not path.exists() or path.read_text() != expected
        ]
        if stale:
            raise ValueError("Generated files are stale: " + ", ".join(stale))
        return
    GENERATED.mkdir(parents=True, exist_ok=True)
    for path, content in outputs.items():
        path.write_text(content)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--summary", action="store_true")
    arguments = parser.parse_args()
    try:
        generate(arguments.check, arguments.summary)
    except (KeyError, OSError, subprocess.CalledProcessError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
