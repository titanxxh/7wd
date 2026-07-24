<?php

namespace SwdAi;

use UnexpectedValueException;

const COMMON_FIELDS = [
    'id',
    'cost',
    'resourceChoice',
    'military',
    'victoryPoints',
    'coins',
    'scientificSymbol',
];

const COMMON_IGNORED_FIELDS = [
    'name',
    'text',
    'actionStates',
    'visualCoinPosition',
    'visualOpponentCoinLossPosition',
];

const CATEGORY_SPECS = [
    'wonders' => [
        'property' => 'wonders',
        'fields' => [
            'extraTurn',
            'opponentCoinLoss',
            'discardOpponentBuilding',
            'progressTokenFromBox',
        ],
        'ignored' => [],
    ],
    'buildings' => [
        'property' => 'buildings',
        'fields' => [
            'age',
            'type',
            'subType',
            'resources',
            'fixedPriceResources',
            'linkedBuilding',
            'coinsPerBuildingOfType',
            'coinsPerWonder',
            'guildRewardWonders',
            'guildRewardCoinTriplets',
            'guildRewardBuildingTypes',
            'senateSection',
        ],
        'ignored' => [
            'spriteXY',
            'typeColor',
            'typeDescription',
            'listPage',
            'listPosition',
        ],
        'null_ignored' => ['chain'],
    ],
    'progress_tokens' => [
        'property' => 'progressTokens',
        'fields' => [],
        'ignored' => [],
    ],
    'divinities' => [
        'property' => 'divinities',
        'fields' => ['type'],
        'ignored' => ['typeName'],
        'null_ignored' => ['neptuneMilitaryTokenNumber'],
    ],
    'conspiracies' => [
        'property' => 'conspiracies',
        'fields' => [],
        'ignored' => [],
    ],
    'decrees' => [
        'property' => 'decrees',
        'fields' => [],
        'ignored' => [],
    ],
    'mythology_tokens' => [
        'property' => 'mythologyTokens',
        'fields' => ['type'],
        'ignored' => [],
    ],
    'offering_tokens' => [
        'property' => 'offeringTokens',
        'fields' => ['discount'],
        'ignored' => [],
    ],
];

function canonicalize(mixed $value): mixed
{
    if (!is_array($value)) {
        return $value;
    }
    if (array_is_list($value)) {
        return array_map(__NAMESPACE__ . '\\canonicalize', $value);
    }
    ksort($value, SORT_STRING);
    foreach ($value as $key => $item) {
        $value[$key] = canonicalize($item);
    }
    return $value;
}

function canonical_json(mixed $value): string
{
    return json_encode(
        canonicalize($value),
        JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE | JSON_PRESERVE_ZERO_FRACTION | JSON_THROW_ON_ERROR,
    );
}

function select_rule_fields(object $item, array $included, array $ignored): array
{
    $public = get_object_vars($item);
    $allowed = array_fill_keys(array_merge($included, $ignored), true);
    $unknown = array_values(array_diff(array_keys($public), array_keys($allowed)));
    sort($unknown, SORT_STRING);
    if ($unknown !== []) {
        throw new UnexpectedValueException('Unknown public material fields: ' . implode(', ', $unknown));
    }

    $missing = array_values(array_diff($included, array_keys($public)));
    if ($missing !== []) {
        throw new UnexpectedValueException('Missing public material fields: ' . implode(', ', $missing));
    }

    $result = [];
    foreach ($included as $field) {
        $result[$field] = $public[$field];
    }
    return $result;
}

function assert_null_fields(object $item, array $fields): void
{
    foreach ($fields as $field) {
        if (!property_exists($item, $field) || $item->{$field} !== null) {
            throw new UnexpectedValueException("Excluded material field must remain null: $field");
        }
    }
}

function source_hashes(string $root): array
{
    $files = [
        'material.inc.php',
        'sevenwondersduel.game.php',
        'local/php/BgaFramework.php',
        'local/php/BgaRuntime.php',
        'modules/php/Collection.php',
        'modules/php/Material.php',
        'modules/php/Item.php',
        'modules/php/Wonder.php',
        'modules/php/Building.php',
        'modules/php/ProgressToken.php',
        'modules/php/Divinity.php',
        'modules/php/Conspiracy.php',
        'modules/php/Decree.php',
        'modules/php/MythologyToken.php',
        'modules/php/OfferingToken.php',
        'tools/ai/export_material.php',
    ];
    $hashes = [];
    foreach ($files as $file) {
        $hashes[$file] = hash_file('sha256', $root . '/' . $file);
    }
    return $hashes;
}

function export_material(string $root): array
{
    $previousDirectory = getcwd();
    chdir($root);
    try {
        require_once $root . '/local/php/BgaRuntime.php';
        new \LocalSevenWondersDuel();
        $material = \SWD\Material::get();

        $categories = [];
        foreach (CATEGORY_SPECS as $category => $spec) {
            $collection = $material->{$spec['property']};
            $items = $collection->array;
            ksort($items, SORT_NUMERIC);
            $expectedId = 1;
            $fields = array_merge(COMMON_FIELDS, $spec['fields']);
            $nullIgnored = $spec['null_ignored'] ?? [];
            $ignored = array_merge(COMMON_IGNORED_FIELDS, $spec['ignored'], $nullIgnored);
            foreach ($items as $id => $item) {
                if ($id !== $expectedId || $item->id !== $expectedId) {
                    throw new UnexpectedValueException("Non-contiguous $category material ID at $expectedId");
                }
                assert_null_fields($item, $nullIgnored);
                $categories[$category][] = select_rule_fields($item, $fields, $ignored);
                $expectedId++;
            }
        }

        $categoryHashes = [];
        foreach ($categories as $category => $items) {
            $categoryHashes[$category] = hash('sha256', canonical_json($items));
        }
        return [
            'schema_version' => 1,
            'categories' => $categories,
            'category_sha256' => $categoryHashes,
            'material_sha256' => hash('sha256', canonical_json($categories)),
            'source_sha256' => source_hashes($root),
        ];
    } finally {
        chdir($previousDirectory);
    }
}

function main(): void
{
    $root = dirname(__DIR__, 2);
    echo json_encode(
        export_material($root),
        JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE | JSON_PRETTY_PRINT | JSON_THROW_ON_ERROR,
    ) . PHP_EOL;
}

if (PHP_SAPI === 'cli' && realpath($_SERVER['SCRIPT_FILENAME'] ?? '') === __FILE__) {
    try {
        main();
    } catch (\Throwable $error) {
        fwrite(STDERR, $error->getMessage() . PHP_EOL);
        exit(1);
    }
}
