<?php

final class LocalStore
{
    public const CHANCE_SCOPE_REGISTRY_HASH = 'ce6e5b115bac55781672c828b8bea4f800a7907068d3253827f4ab7749ed89b0';

    private const CHANCE_SCOPES = [
        ['wonder', 'deck', 'setup_initial_pool'],
        ['wonder', 'selection', 'setup_selected_pool'],
        ['wonder', 'selection1', 'setup_draft_round_1'],
        ['wonder', 'selection2', 'setup_draft_round_2'],
        ['building', 'senators', 'setup_senator_deck'],
        ['building', 'age1', 'setup_age_base'],
        ['building', 'age1', 'setup_add_senators'],
        ['building', 'age2', 'setup_age_base'],
        ['building', 'age2', 'setup_add_senators'],
        ['building', 'age3', 'setup_age_base'],
        ['building', 'grandtemples', 'setup_grand_temples'],
        ['building', 'age3', 'setup_add_grand_temples'],
        ['building', 'age3', 'setup_add_senators'],
        ['progress_token', 'deck', 'setup_initial_pool'],
        ['progress_token', 'board', 'setup_board'],
        ['divinity', 'mythology1', 'setup_mythology_deck'],
        ['divinity', 'mythology2', 'setup_mythology_deck'],
        ['divinity', 'mythology3', 'setup_mythology_deck'],
        ['divinity', 'mythology4', 'setup_mythology_deck'],
        ['divinity', 'mythology5', 'setup_mythology_deck'],
        ['mythology_token', 'deck', 'setup_initial_pool'],
        ['mythology_token', 'board', 'setup_board'],
        ['offering_token', 'board', 'setup_board'],
        ['decree', 'deck', 'setup_initial_pool'],
        ['decree', 'board', 'setup_board'],
        ['conspiracy', 'deck', 'setup_initial_pool'],
        ['progress_token', 'box', 'great_library'],
        ['progress_token', 'selection', 'great_library'],
        ['progress_token', 'box', 'enki'],
        ['progress_token', 'selection', 'obscurantism'],
        ['progress_token', 'selection', 'espionage'],
    ];

    private static array $data = [];

    public static function reset(int $seed, string $chanceMode = 'random', array $chanceTape = []): void
    {
        if (!in_array($chanceMode, ['random', 'record', 'replay'], true)
            || $chanceMode !== 'replay' && $chanceTape !== []
        ) {
            throw new InvalidArgumentException('Invalid chance configuration');
        }
        self::$data = [
            'players' => [],
            'globals' => [],
            'globalVarchars' => [],
            'stats' => ['table' => [], 'player' => []],
            'decks' => [],
            'stateId' => 1,
            'activePlayerId' => null,
            'currentPlayerId' => null,
            'rngState' => max(1, $seed),
            'chance' => [
                'mode' => $chanceMode,
                'tape' => $chanceTape,
                'cursor' => 0,
                'invocations' => array_fill(0, count(self::CHANCE_SCOPES), 0),
            ],
        ];
        self::validateChance(self::$data['chance']);
    }

    public static function export(): array
    {
        return self::$data;
    }

    public static function load(array $data): void
    {
        $required = ['players', 'globals', 'globalVarchars', 'stats', 'decks', 'stateId', 'activePlayerId', 'currentPlayerId', 'rngState', 'chance'];
        if (array_diff($required, array_keys($data)) !== []) {
            throw new InvalidArgumentException('Invalid local runtime snapshot');
        }
        foreach (['players', 'globals', 'globalVarchars', 'stats', 'decks', 'chance'] as $container) {
            if (!is_array($data[$container])) {
                throw new InvalidArgumentException('Invalid local runtime snapshot');
            }
        }
        $stateIds = array_merge([1, 5, 10, 15, 20, 25], range(30, 59), [61, 62, 65, 75, 85, 95, 99]);
        if (!is_int($data['stateId']) || !in_array($data['stateId'], $stateIds, true)
            || !is_int($data['rngState']) || $data['rngState'] < 1
            || !is_int($data['activePlayerId'])
            || !is_int($data['currentPlayerId'])
        ) {
            throw new InvalidArgumentException('Invalid local runtime snapshot');
        }
        $playerIds = array_keys($data['players']);
        sort($playerIds);
        if ($playerIds !== [1, 2]
            || ($data['globals']['option_pantheon'] ?? null) !== 1
            || ($data['globals']['option_pantheon_wonders'] ?? null) !== 0
            || ($data['globals']['option_pantheon_progress_tokens'] ?? null) !== 0
            || ($data['globals']['option_agora'] ?? null) !== 1
            || ($data['globals']['option_agora_wonders'] ?? null) !== 0
            || ($data['globals']['option_agora_progress_tokens'] ?? null) !== 0
        ) {
            throw new InvalidArgumentException('Invalid local runtime snapshot');
        }
        foreach ($data['players'] as $playerId => $player) {
            if (!is_array($player) || ($player['player_id'] ?? null) !== $playerId) {
                throw new InvalidArgumentException('Invalid local runtime snapshot');
            }
        }
        if (!isset($data['stats']['table'], $data['stats']['player'])
            || !is_array($data['stats']['table']) || !is_array($data['stats']['player'])
        ) {
            throw new InvalidArgumentException('Invalid local runtime snapshot');
        }
        $statsPlayerIds = array_keys($data['stats']['player']);
        sort($statsPlayerIds);
        if ($statsPlayerIds !== [1, 2]) {
            throw new InvalidArgumentException('Invalid local runtime snapshot');
        }
        $deckNames = array_keys($data['decks']);
        sort($deckNames);
        $expectedDeckNames = ['building', 'conspiracy', 'decree', 'divinity', 'influence_cube', 'mythology_token', 'offering_token', 'progress_token', 'wonder'];
        if ($deckNames !== $expectedDeckNames) {
            throw new InvalidArgumentException('Invalid local runtime snapshot');
        }
        foreach ($data['decks'] as $deck) {
            if (!is_array($deck)) {
                throw new InvalidArgumentException('Invalid local runtime snapshot');
            }
            $cardIds = [];
            foreach ($deck as $card) {
                if (!is_array($card)
                    || !isset($card['id'], $card['type'], $card['type_arg'], $card['location'], $card['location_arg'])
                    || !is_int($card['id']) || $card['id'] < 1
                    || !is_string($card['type']) && !is_int($card['type'])
                    || !is_int($card['type_arg'])
                    || !is_string($card['location']) && !is_int($card['location'])
                    || !is_int($card['location_arg'])
                ) {
                    throw new InvalidArgumentException('Invalid local runtime snapshot');
                }
                if (isset($cardIds[$card['id']])) {
                    throw new InvalidArgumentException('Invalid local runtime snapshot');
                }
                $cardIds[$card['id']] = true;
            }
        }
        foreach (['activePlayerId', 'currentPlayerId'] as $playerField) {
            if ($data[$playerField] !== null && !array_key_exists($data[$playerField], $data['players'])) {
                throw new InvalidArgumentException('Invalid local runtime snapshot');
            }
        }
        self::validateChance($data['chance']);
        self::$data = $data;
    }

    public static function registerDeck(string $name): void
    {
        self::$data['decks'][$name] ??= [];
    }

    public static function &deck(string $name): array
    {
        self::registerDeck($name);
        return self::$data['decks'][$name];
    }

    public static function nextDeckId(string $name): int
    {
        $ids = array_column(self::$data['decks'][$name] ?? [], 'id');
        return $ids === [] ? 1 : max($ids) + 1;
    }

    public static function randomIndex(int $size): int
    {
        self::$data['rngState'] = (self::$data['rngState'] * 48271) % 2147483647;
        return self::$data['rngState'] % $size;
    }

    public static function chanceMode(): string
    {
        return self::$data['chance']['mode'];
    }

    public static function chanceCursor(): int
    {
        return self::$data['chance']['cursor'];
    }

    public static function chanceTape(): array
    {
        return self::$data['chance']['tape'];
    }

    public static function chanceEventsSince(int $cursor): array
    {
        return array_slice(self::$data['chance']['tape'], $cursor, self::chanceCursor() - $cursor);
    }

    public static function chanceShuffle(string $deckName, string|int $location, array $deck, array $indexes): array
    {
        $scopeId = self::resolveChanceScope($deckName, (string)$location);
        $scope = self::CHANCE_SCOPES[$scopeId];
        $invocationIndex = self::$data['chance']['invocations'][$scopeId]++;
        $byMaterial = [];
        foreach ($indexes as $index) {
            $materialId = self::materialId($deckName, $deck[$index]);
            if (isset($byMaterial[$materialId])) {
                throw new RuntimeException('Chance candidates contain duplicate material IDs');
            }
            $byMaterial[$materialId] = $index;
        }
        $candidates = array_keys($byMaterial);
        sort($candidates);

        if (self::chanceMode() === 'record') {
            for ($i = count($indexes) - 1; $i > 0; $i--) {
                $j = self::randomIndex($i + 1);
                [$indexes[$i], $indexes[$j]] = [$indexes[$j], $indexes[$i]];
            }
            $outcome = array_map(
                fn($index) => self::materialId($deckName, $deck[$index]),
                array_reverse($indexes),
            );
            $event = self::chanceEvent($scopeId, $invocationIndex, $candidates, $outcome);
            self::$data['chance']['tape'][] = $event;
        } else {
            $cursor = self::chanceCursor();
            if (!isset(self::$data['chance']['tape'][$cursor])) {
                throw new RuntimeException('Chance tape ended before shuffle');
            }
            $event = self::$data['chance']['tape'][$cursor];
            $expected = self::chanceEvent($scopeId, $invocationIndex, $candidates, $event['outcome'] ?? []);
            foreach (['operation', 'semantic_scope_id', 'invocation_index', 'scope'] as $field) {
                if (($event[$field] ?? null) !== $expected[$field]) {
                    throw new RuntimeException("Chance tape $field does not match");
                }
            }
            if (($event['candidates'] ?? null) !== $candidates) {
                throw new RuntimeException('Chance tape candidates do not match');
            }
            $outcome = $event['outcome'] ?? null;
            if (!is_array($outcome) || count($outcome) !== count($candidates)
                || array_diff($outcome, $candidates) !== []
                || array_diff($candidates, $outcome) !== []
                || count(array_unique($outcome)) !== count($outcome)
            ) {
                throw new RuntimeException('Chance tape outcome is not a candidate permutation');
            }
            $indexes = array_reverse(array_map(fn($materialId) => $byMaterial[$materialId], $outcome));
        }
        self::$data['chance']['cursor']++;
        return $indexes;
    }

    private static function chanceEvent(int $scopeId, int $invocationIndex, array $candidates, array $outcome): array
    {
        [$deck, $location, $reason] = self::CHANCE_SCOPES[$scopeId];
        return [
            'operation' => 'shuffle',
            'semantic_scope_id' => $scopeId,
            'invocation_index' => $invocationIndex,
            'scope' => ['deck' => $deck, 'location' => $location, 'reason' => $reason],
            'candidates' => $candidates,
            'outcome' => $outcome,
        ];
    }

    private static function resolveChanceScope(string $deckName, string $location): int
    {
        if (self::stateId() === 1) {
            for ($scopeId = 0; $scopeId < 26; $scopeId++) {
                [$deck, $scopeLocation] = self::CHANCE_SCOPES[$scopeId];
                if ($deck === $deckName && $scopeLocation === $location
                    && self::$data['chance']['invocations'][$scopeId] === 0
                ) {
                    return $scopeId;
                }
            }
        }
        foreach (debug_backtrace(DEBUG_BACKTRACE_PROVIDE_OBJECT | DEBUG_BACKTRACE_IGNORE_ARGS, 10) as $frame) {
            if (($frame['function'] ?? null) === 'actionConstructWonder') {
                return $location === 'box' ? 26 : 27;
            }
            if (($frame['function'] ?? null) === 'setEnkiProgressTokens') {
                return 28;
            }
            if (($frame['function'] ?? null) === 'trigger' && isset($frame['object']->id)) {
                if ($frame['object']->id === 5) return 29;
                if ($frame['object']->id === 10) return 30;
            }
        }
        throw new RuntimeException("Unregistered chance scope: $deckName/$location");
    }

    private static function materialId(string $deckName, array $card): int
    {
        if (self::stateId() === 1 && in_array(
            $deckName,
            ['building', 'mythology_token', 'offering_token', 'conspiracy'],
            true,
        )) {
            return $card['type_arg'];
        }
        return $card['id'];
    }

    private static function validateChance(array $chance): void
    {
        if (array_keys($chance) !== ['mode', 'tape', 'cursor', 'invocations']
            || !in_array($chance['mode'], ['random', 'record', 'replay'], true)
            || !is_array($chance['tape'])
            || !is_int($chance['cursor']) || $chance['cursor'] < 0 || $chance['cursor'] > count($chance['tape'])
            || !is_array($chance['invocations']) || count($chance['invocations']) !== count(self::CHANCE_SCOPES)
        ) {
            throw new InvalidArgumentException('Invalid local runtime snapshot');
        }
        foreach ($chance['invocations'] as $count) {
            if (!is_int($count) || $count < 0) {
                throw new InvalidArgumentException('Invalid local runtime snapshot');
            }
        }
    }

    public static function setGlobal(string $name, mixed $value, bool $initial = false): void
    {
        if (!$initial || !array_key_exists($name, self::$data['globals'])) {
            self::$data['globals'][$name] = $value;
        }
    }

    public static function getGlobal(string $name): mixed
    {
        return self::$data['globals'][$name] ?? 0;
    }

    public static function setGlobalVarchar(int $id, string $value, bool $initial = false): void
    {
        if (!$initial || !array_key_exists($id, self::$data['globalVarchars'])) {
            self::$data['globalVarchars'][$id] = $value;
        }
    }

    public static function initStat(string $type, string $name, int $value): void
    {
        if ($type === 'table') {
            self::$data['stats']['table'][$name] = $value;
            return;
        }

        foreach (self::$data['players'] as $playerId => $_player) {
            self::$data['stats']['player'][$playerId][$name] = $value;
        }
    }

    public static function incStat(int $increase, string $name, ?int $playerId): void
    {
        if ($playerId === null) {
            self::$data['stats']['table'][$name] = (self::$data['stats']['table'][$name] ?? 0) + $increase;
            return;
        }
        self::$data['stats']['player'][$playerId][$name] = (self::$data['stats']['player'][$playerId][$name] ?? 0) + $increase;
    }

    public static function setStat(int $value, string $name, ?int $playerId): void
    {
        if ($playerId === null) {
            self::$data['stats']['table'][$name] = $value;
            return;
        }
        self::$data['stats']['player'][$playerId][$name] = $value;
    }

    public static function setStateId(int $stateId): void
    {
        self::$data['stateId'] = $stateId;
    }

    public static function stateId(): int
    {
        return self::$data['stateId'];
    }

    public static function setActivePlayerId(?int $playerId): void
    {
        self::$data['activePlayerId'] = $playerId;
    }

    public static function activePlayerId(): ?int
    {
        return self::$data['activePlayerId'];
    }

    public static function setCurrentPlayerId(?int $playerId): void
    {
        self::$data['currentPlayerId'] = $playerId;
    }

    public static function currentPlayerId(): ?int
    {
        return self::$data['currentPlayerId'];
    }

    public static function players(): array
    {
        return self::$data['players'];
    }

    public static function query(string $sql): bool
    {
        $sql = trim($sql);
        if (str_starts_with($sql, 'INSERT INTO player ')) {
            preg_match_all("/\\('([^']*)','([^']*)','([^']*)','((?:\\\\'|[^'])*)','((?:\\\\'|[^'])*)'\\)/", $sql, $rows, PREG_SET_ORDER);
            foreach ($rows as $index => $row) {
                $playerId = (int) $row[1];
                self::$data['players'][$playerId] = self::newPlayer(
                    $playerId,
                    $index + 1,
                    $row[2],
                    $row[3],
                    stripslashes($row[4]),
                    stripslashes($row[5]),
                );
            }
            return true;
        }

        if (preg_match("/^INSERT INTO `global_varchar` \(global_id, global_value\) VALUES \((\\d+), '(.*)'\)$/", $sql, $match)) {
            self::setGlobalVarchar((int) $match[1], stripslashes($match[2]), true);
            return true;
        }

        if (preg_match("/^UPDATE `global_varchar` SET `global_value` = '(.*)' WHERE global_id = '(\\d+)'$/", $sql, $match)) {
            self::setGlobalVarchar((int) $match[2], stripslashes($match[1]));
            return true;
        }

        if (preg_match("/^UPDATE player SET `?([a-z_]+)`? = `?([a-z_]+)`? \\+ (-?\\d+) WHERE player_id='(\\d+)'$/", $sql, $match)) {
            $playerId = (int) $match[4];
            if ($match[1] !== $match[2] || !isset(self::$data['players'][$playerId]) || !array_key_exists($match[1], self::$data['players'][$playerId])) {
                throw new RuntimeException("Unsupported local SQL: $sql");
            }
            self::$data['players'][$playerId][$match[1]] = (int) self::$data['players'][$playerId][$match[1]] + (int) $match[3];
            return true;
        }

        if (preg_match("/^UPDATE player SET `?([a-z_]+)`?\\s*=\\s*'?(-?\\d+)'? WHERE player_id='(\\d+)'$/", $sql, $match)) {
            $playerId = (int) $match[3];
            if (!isset(self::$data['players'][$playerId]) || !array_key_exists($match[1], self::$data['players'][$playerId])) {
                throw new RuntimeException("Unsupported local SQL: $sql");
            }
            self::$data['players'][$playerId][$match[1]] = (int) $match[2];
            return true;
        }

        if ($sql === "UPDATE decree SET card_location_arg = CONCAT(card_location_arg + 1, '1') WHERE card_location = 'board'") {
            $deck =& self::deck('decree');
            foreach ($deck as &$card) {
                if ($card['location'] === 'board') {
                    $card['location_arg'] = ((int) $card['location_arg'] + 1) * 10 + 1;
                }
            }
            unset($card);
            return true;
        }

        if ($sql === 'UPDATE decree SET card_type_arg = 1 WHERE card_location_arg IN (11, 31 , 51)') {
            $deck =& self::deck('decree');
            foreach ($deck as &$card) {
                if (in_array($card['location_arg'], [11, 31, 51], true)) {
                    $card['type_arg'] = 1;
                }
            }
            unset($card);
            return true;
        }

        if (preg_match('/^UPDATE decree SET card_type_arg = 1 WHERE card_id = (\\d+)$/', $sql, $match)) {
            $deck =& self::deck('decree');
            foreach ($deck as &$card) {
                if ($card['id'] === (int) $match[1]) {
                    $card['type_arg'] = 1;
                }
            }
            unset($card);
            return true;
        }

        if (preg_match("/^UPDATE conspiracy SET card_type_arg = 1 WHERE card_id='(\\d+)'$/", $sql, $match)) {
            $deck =& self::deck('conspiracy');
            foreach ($deck as &$card) {
                if ($card['id'] === (int) $match[1]) {
                    $card['type_arg'] = 1;
                }
            }
            unset($card);
            return true;
        }

        if (preg_match('/^UPDATE ([a-z_]+) SET card_id = card_type_arg \+ 1000, card_type_arg = 0$/', $sql, $match)) {
            $deck =& self::deck($match[1]);
            foreach ($deck as &$card) {
                $card['id'] = $card['type_arg'] + 1000;
                $card['type_arg'] = 0;
            }
            unset($card);
            return true;
        }

        if (preg_match('/^UPDATE ([a-z_]+) SET card_id = card_id - 1000$/', $sql, $match)) {
            $deck =& self::deck($match[1]);
            foreach ($deck as &$card) {
                $card['id'] -= 1000;
            }
            unset($card);
            return true;
        }

        throw new RuntimeException("Unsupported local SQL: $sql");
    }

    public static function collection(string $sql): array
    {
        $sql = trim(preg_replace('/\s+/', ' ', $sql));
        if ($sql === "SELECT * FROM building WHERE card_location = 'box' AND card_id >= 1 AND card_id <= 66 ORDER BY card_id") {
            $result = [];
            foreach (self::deck('building') as $card) {
                if ($card['location'] === 'box' && $card['id'] >= 1 && $card['id'] <= 66) {
                    $result[$card['id']] = [
                        'card_id' => $card['id'],
                        'card_type' => $card['type'],
                        'card_type_arg' => $card['type_arg'],
                        'card_location' => $card['location'],
                        'card_location_arg' => $card['location_arg'],
                    ];
                }
            }
            ksort($result);
            return $result;
        }

        if (preg_match("/^SELECT \\* FROM decree WHERE card_location = 'board' AND card_location_arg >= (\\d+)0 AND card_location_arg <= (\\d+)9 ORDER BY card_location_arg$/", $sql, $match)
            && $match[1] === $match[2]
        ) {
            $minimum = (int) ($match[1] . '0');
            $maximum = (int) ($match[2] . '9');
            $result = [];
            foreach (self::deck('decree') as $card) {
                if ($card['location'] === 'board' && $card['location_arg'] >= $minimum && $card['location_arg'] <= $maximum) {
                    $result[$card['id']] = [
                        'card_id' => $card['id'],
                        'card_type' => $card['type'],
                        'card_type_arg' => $card['type_arg'],
                        'card_location' => $card['location'],
                        'card_location_arg' => $card['location_arg'],
                    ];
                }
            }
            uasort($result, fn(array $left, array $right) => $left['card_location_arg'] <=> $right['card_location_arg']);
            return $result;
        }

        if (!preg_match("/^SELECT (.+) FROM player(?: WHERE player_id='?(\\d+)'?)?$/i", $sql, $match)) {
            throw new RuntimeException("Unsupported local SELECT: $sql");
        }

        $rows = isset($match[2]) ? [self::$data['players'][(int) $match[2]] ?? []] : array_values(self::$data['players']);
        $fields = array_map('trim', explode(',', $match[1]));
        $result = [];
        foreach ($rows as $row) {
            if ($row === []) {
                continue;
            }
            $projected = [];
            foreach ($fields as $field) {
                $parts = preg_split('/\s+(?:AS\s+)?/i', trim($field, " `"));
                $column = trim($parts[0], '`');
                $alias = trim($parts[1] ?? $column, '`');
                $projected[$alias] = $row[$column] ?? null;
            }
            $result[array_values($projected)[0]] = $projected;
        }
        return $result;
    }

    public static function unique(string $sql): mixed
    {
        $sql = trim(preg_replace('/\s+/', ' ', $sql));
        if (preg_match("/^SELECT `?([a-z_]+)`? FROM player WHERE player_id='?(\\d+)'?$/i", $sql, $match)) {
            return self::$data['players'][(int) $match[2]][$match[1]] ?? null;
        }
        if (preg_match("/^SELECT `global_value` FROM `global_varchar` WHERE global_id = '?(\\d+)'?$/i", $sql, $match)) {
            return self::$data['globalVarchars'][(int) $match[1]] ?? null;
        }
        throw new RuntimeException("Unsupported local scalar SELECT: $sql");
    }

    private static function newPlayer(int $id, int $number, string $color, string $canal, string $name, string $avatar): array
    {
        return [
            'player_id' => $id,
            'player_no' => $number,
            'player_color' => $color,
            'player_canal' => $canal,
            'player_name' => $name,
            'player_avatar' => $avatar,
            'player_score' => 0,
            'player_score_aux' => 0,
            'player_coins' => 7,
            'player_score_total' => 0,
            'player_score_blue' => 0,
            'player_score_green' => 0,
            'player_score_yellow' => 0,
            'player_score_purple' => 0,
            'player_score_divinities' => 0,
            'player_score_wonders' => 0,
            'player_score_progresstokens' => 0,
            'player_score_coins' => 0,
            'player_score_military' => 0,
            'player_score_senate' => 0,
        ];
    }
}
