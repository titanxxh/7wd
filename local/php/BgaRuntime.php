<?php

require_once __DIR__ . '/BgaFramework.php';

chdir(dirname(__DIR__, 2));
require_once 'sevenwondersduel.game.php';
require_once 'sevenwondersduel.action.php';
require_once __DIR__ . '/LocalView.php';

final class LocalSevenWondersDuel extends SevenWondersDuel
{
    public function localSetup(array $players): void
    {
        $this->setGameStateValue(self::OPTION_PANTHEON, 1);
        $this->setGameStateValue(self::OPTION_PANTHEON_WONDERS, 0);
        $this->setGameStateValue(self::OPTION_PANTHEON_PROGRESS_TOKENS, 0);
        $this->setGameStateValue(self::OPTION_AGORA, 1);
        $this->setGameStateValue(self::OPTION_AGORA_WONDERS, 0);
        $this->setGameStateValue(self::OPTION_AGORA_PROGRESS_TOKENS, 0);
        $this->setupNewGame($players, [105 => 1, 110 => 1]);
    }

    public function localGamedatas(): array
    {
        return $this->getAllDatas();
    }

    public function localRefereeState(): array
    {
        $result = [];
        foreach ([1, 2] as $playerId) {
            $player = \SWD\Player::get($playerId);
            $result[] = [
                'produced_resources' => array_map(
                    fn ($resource) => $player->resourceCount($resource),
                    [CLAY, WOOD, STONE, GLASS, PAPYRUS],
                ),
                'science_symbols' => $player->getScientificSymbolCount(),
                'score_categories' => array_map(
                    fn ($category) => (int) $player->getValue("player_score_$category"),
                    ['blue', 'green', 'yellow', 'purple', 'divinities', 'wonders', 'progresstokens', 'coins', 'military', 'senate'],
                ),
                'score_total' => (int) $player->getScore(),
            ];
        }
        return $result;
    }

    public function localPaymentOptions(string $action, array $data): array
    {
        $player = \SWD\Player::getActive();
        APP_GameAction::setRequestData($data);
        if ($action === 'actionConstructBuilding') {
            $item = \SWD\Building::get(APP_GameAction::getArg('buildingId', AT_posint, true));
        } elseif ($action === 'actionConstructWonder') {
            $item = \SWD\Wonder::get(APP_GameAction::getArg('wonderId', AT_posint, true));
        } else {
            throw new InvalidArgumentException('Payment options require a construction action');
        }
        if ($action === 'actionConstructBuilding'
            && $this->gamestate->state()['name'] === self::STATE_CONSTRUCT_LAST_ROW_BUILDING_NAME
        ) {
            return [];
        }
        $candidates = [];
        foreach ([COINS, CLAY, WOOD, STONE, GLASS, PAPYRUS] as $symbol) {
            try {
                \SWD\PaymentPlan::forceDecreeIgnoredResource($symbol, $item, $player->id);
                $payment = $player->getPaymentPlan($item);
                $totalCost = $payment->totalCost();
                if ($totalCost > $player->getCoins(true)) {
                    continue;
                }
                $tradeCost = 0;
                foreach ($payment->steps as $step) {
                    if (!in_array($step->resource, [COINS, LINKED_BUILDING], true)) {
                        $tradeCost += $step->cost;
                    }
                }
                $candidates[] = [
                    'symbol' => $symbol,
                    'totalCost' => $totalCost,
                    'tradeCost' => $tradeCost,
                ];
            } catch (BgaUserException) {
            } finally {
                \SWD\PaymentPlan::forceDecreeIgnoredResource(null);
            }
        }
        if (count($candidates) < 2 || !$player->getOpponent()->hasProgressToken(3)) {
            return [];
        }
        $minimum = min(array_column($candidates, 'totalCost'));
        $tradeCosts = [];
        $result = [];
        foreach ($candidates as $candidate) {
            if ($candidate['totalCost'] === $minimum && !in_array($candidate['tradeCost'], $tradeCosts, true)) {
                $tradeCosts[] = $candidate['tradeCost'];
                $result[] = $candidate;
            }
        }
        return count($result) > 1 ? $result : [];
    }
}

final class BgaRuntime
{
    public static function handle(array $request): array
    {
        \SWD\Player::$instances = [];
        \SWD\PaymentPlan::forceDecreeIgnoredResource(null);
        APP_GameAction::setRequestData([]);
        $type = $request['type'] ?? 'bootstrap';
        if ($type === 'action') {
            return self::action($request);
        }
        if ($type === 'canonical_action') {
            return self::canonicalAction($request);
        }
        if ($type === 'view') {
            return self::view($request);
        }
        if ($type === 'validate_actions') {
            return self::validateActions($request);
        }
        if ($type === 'payment_options') {
            return self::paymentOptions($request);
        }
        if ($type === 'replay') {
            return self::replay($request);
        }
        if ($type === 'replay_frames') {
            return self::replayFrames($request);
        }
        if ($type !== 'bootstrap') {
            throw new InvalidArgumentException('Unknown runtime request type');
        }

        $chance = $request['chance'] ?? ['mode' => 'random'];
        if (!is_array($chance) || array_diff(array_keys($chance), ['mode', 'tape']) !== []) {
            throw new InvalidArgumentException('Invalid chance configuration');
        }
        LocalStore::reset(
            (int) ($request['seed'] ?? 1),
            $chance['mode'] ?? 'random',
            $chance['tape'] ?? [],
        );
        $chanceCursor = 0;
        $game = new LocalSevenWondersDuel();
        $game->localSetup([
            1 => ['player_canal' => '', 'player_name' => 'Player 1', 'player_avatar' => ''],
            2 => ['player_canal' => '', 'player_name' => 'Player 2', 'player_avatar' => ''],
        ]);

        $game->gamestate->nextState();
        LocalStore::setCurrentPlayerId(LocalStore::activePlayerId());

        $gamedatas = $game->localGamedatas();
        $gamedatas['gamestate'] = $game->gamestate->state();

        return [
            'ok' => true,
            'snapshot' => LocalStore::export(),
            'gamedatas' => $gamedatas,
            'refereeState' => $game->localRefereeState(),
            'viewHtml' => self::viewHtml($request, $game),
            'notifications' => $game->localNotifications(),
        ] + self::chanceData($chanceCursor);
    }

    /**
     * Replays a recorded local match once and returns, for every committed
     * step, the fixed viewer's table and notifications. Only an explicit
     * omniscient replay of a completed game includes hidden decks.
     */
    private static function replayFrames(array $request): array
    {
        try {
            $rootSeed = $request['rootSeed'] ?? null;
            $history = $request['canonicalHistory'] ?? null;
            $viewerId = $request['viewerId'] ?? null;
            if (!is_int($rootSeed) || $rootSeed < 1 || $rootSeed > 2147483646
                || !is_array($history) || !array_is_list($history) || count($history) > 512
                || array_filter($history, fn ($action) => !is_string($action) || $action === '') !== []
                || !is_int($viewerId) || !in_array($viewerId, [1, 2], true)
            ) {
                throw new InvalidArgumentException('Invalid replay request');
            }
            $result = self::handle([
                'type' => 'bootstrap',
                'seed' => $rootSeed,
                'chance' => ['mode' => 'record'],
                'rulesOnly' => true,
            ]);
            $stepsOnly = ($request['stepsOnly'] ?? false) === true;
            $omniscient = ($request['omniscient'] ?? false) === true;
            $frame = function (array $snapshot, ?int $actorId, array $actions, array $notifications) use ($viewerId, $stepsOnly, $omniscient): array {
                if ($stepsOnly) {
                    return ['actorId' => $actorId, 'actionCount' => count($actions)];
                }
                $view = self::handle([
                    'type' => 'view',
                    'snapshot' => $snapshot,
                    'viewerId' => $viewerId,
                    'rulesOnly' => true,
                ]);
                if (!($view['ok'] ?? false)) {
                    throw new RuntimeException($view['error'] ?? 'PHP replay view failed');
                }
                $visible = $omniscient ? $notifications : array_values(array_filter(
                    $notifications,
                    fn ($notification) => !array_key_exists('player_id', $notification)
                        || (int) $notification['player_id'] === $viewerId,
                ));
                $result = [
                    'actorId' => $actorId,
                    'actionCount' => count($actions),
                    'humanActions' => $actorId === $viewerId ? $actions : null,
                    'activePlayerId' => $snapshot['activePlayerId'],
                    'gamedatas' => $view['gamedatas'],
                    'notifications' => $visible,
                ];
                if ($omniscient) {
                    $decks = $snapshot['decks'];
                    unset($decks['influence_cube']);
                    $result['hiddenDecks'] = $decks;
                    // Keep the board oriented to the selected seat, even
                    // while showing the other player's pending choices.
                    if ($snapshot['activePlayerId'] !== $viewerId) {
                        LocalStore::setCurrentPlayerId($snapshot['activePlayerId']);
                        $choices = SevenWondersDuel::get()->gamestate->state()['args']['_private'] ?? [];
                        LocalStore::setCurrentPlayerId($viewerId);
                        unset($choices['myConspiracies']);
                        if ($choices) {
                            $args = &$result['gamedatas']['gamestate']['args'];
                            $args['_private'] = $choices + ($args['_private'] ?? []);
                        }
                    }
                }
                return $result;
            };
            $frames = [$frame($result['snapshot'], null, [], [])];
            for ($index = 0; $index < count($history); $index++) {
                $canonicalAction = $history[$index];
                if (str_starts_with($canonicalAction, 'choose_payment_symbol(')) {
                    throw new InvalidArgumentException('Payment selection must follow a construction action');
                }
                $actions = [$canonicalAction];
                $actionId = array_search($canonicalAction, self::actionRegistry(), true);
                if ($actionId === false) {
                    throw new InvalidArgumentException('Replay action is not in the registry');
                }
                $actorId = $result['snapshot']['activePlayerId'];
                $actionRequest = [
                    'type' => 'canonical_action',
                    'snapshot' => $result['snapshot'],
                    'viewerId' => $actorId,
                    'actionId' => $actionId,
                    'canonicalAction' => $canonicalAction,
                    'rulesOnly' => true,
                ];
                if (isset($history[$index + 1])
                    && preg_match('/^choose_payment_symbol\((coin|clay|wood|stone|glass|papyrus)\)$/D', $history[$index + 1]) === 1
                ) {
                    $index++;
                    $actions[] = $history[$index];
                    $actionRequest['paymentActionId'] = array_search($history[$index], self::actionRegistry(), true);
                    $actionRequest['paymentCanonicalAction'] = $history[$index];
                }
                $result = self::handle($actionRequest);
                if (!($result['ok'] ?? false)) {
                    throw new RuntimeException($result['error'] ?? 'PHP replay failed');
                }
                $frames[] = $frame($result['snapshot'], $actorId, $actions, $result['notifications'] ?? []);
            }
            $last = self::handle([
                'type' => 'view',
                'snapshot' => $result['snapshot'],
                'viewerId' => $viewerId,
                'rulesOnly' => $stepsOnly,
            ]);
            if (!($last['ok'] ?? false)) {
                throw new RuntimeException($last['error'] ?? 'PHP replay view failed');
            }
            if ($omniscient && $last['gamedatas']['gamestate']['name'] !== SevenWondersDuel::STATE_GAME_END_NAME) {
                throw new InvalidArgumentException('Omniscient replay requires a finished match');
            }
            return [
                'ok' => true,
                'viewerId' => $viewerId,
                'viewHtml' => $last['viewHtml'],
                'frames' => $frames,
                'finalSnapshotSha256' => hash('sha256', json_encode($result['snapshot'], JSON_UNESCAPED_SLASHES)),
            ];
        } catch (Throwable $error) {
            return [
                'ok' => false,
                'error' => $error->getMessage(),
                'errorCategory' => self::errorCategory($error),
            ];
        }
    }

    private static function replay(array $request): array
    {
        try {
            $rootSeed = $request['rootSeed'] ?? null;
            $history = $request['canonicalHistory'] ?? null;
            $viewerId = $request['viewerId'] ?? null;
            if (!is_int($rootSeed) || $rootSeed < 1 || $rootSeed > 2147483646
                || !is_array($history) || !array_is_list($history) || count($history) > 512
                || array_filter($history, fn ($action) => !is_string($action) || $action === '') !== []
                || !is_int($viewerId) || !in_array($viewerId, [1, 2], true)
            ) {
                throw new InvalidArgumentException('Invalid replay request');
            }

            $result = self::handle([
                'type' => 'bootstrap',
                'seed' => $rootSeed,
                'chance' => ['mode' => 'record'],
                'rulesOnly' => true,
            ]);
            for ($index = 0; $index < count($history); $index++) {
                $canonicalAction = $history[$index];
                if (str_starts_with($canonicalAction, 'choose_payment_symbol(')) {
                    throw new InvalidArgumentException('Payment selection must follow a construction action');
                }
                $paymentSymbol = null;
                if (isset($history[$index + 1])
                    && preg_match('/^choose_payment_symbol\((coin|clay|wood|stone|glass|papyrus)\)$/D', $history[$index + 1], $payment) === 1
                ) {
                    $paymentSymbol = $payment[1];
                    $index++;
                }
                $actionId = array_search($canonicalAction, self::actionRegistry(), true);
                if ($actionId === false) {
                    throw new InvalidArgumentException('Replay action is not in the registry');
                }
                $actionRequest = [
                    'type' => 'canonical_action',
                    'snapshot' => $result['snapshot'],
                    'viewerId' => $result['snapshot']['activePlayerId'],
                    'actionId' => $actionId,
                    'canonicalAction' => $canonicalAction,
                    'rulesOnly' => true,
                ];
                if (!is_null($paymentSymbol)) {
                    $actionRequest['paymentActionId'] = array_search($history[$index], self::actionRegistry(), true);
                    $actionRequest['paymentCanonicalAction'] = $history[$index];
                }
                $result = self::handle($actionRequest);
                if (!($result['ok'] ?? false)) {
                    throw new RuntimeException($result['error'] ?? 'PHP replay failed');
                }
            }

            return self::handle([
                'type' => 'view',
                'snapshot' => $result['snapshot'],
                'viewerId' => $viewerId,
                'rulesOnly' => ($request['rulesOnly'] ?? false) === true,
            ]);
        } catch (Throwable $error) {
            return [
                'ok' => false,
                'notifications' => [],
                'error' => $error->getMessage(),
                'errorCategory' => self::errorCategory($error),
            ];
        }
    }

    private static function action(array $request): array
    {
        $originalSnapshot = $request['snapshot'] ?? null;
        try {
            if (!is_array($originalSnapshot)) {
                throw new InvalidArgumentException('Action snapshot must be an object');
            }
            if (!isset($request['action']) || !is_string($request['action']) || $request['action'] === '') {
                throw new InvalidArgumentException('Action name must be a non-empty string');
            }
            if (!array_key_exists('data', $request) || !is_array($request['data'])) {
                throw new InvalidArgumentException('Action data must be an object');
            }
            $request['data'] = self::sentArguments($request['data']);

            LocalStore::load($originalSnapshot);
            $chanceCursor = LocalStore::chanceCursor();
            $game = new LocalSevenWondersDuel();
            $viewerId = $request['viewerId'] ?? LocalStore::activePlayerId();
            if (!is_int($viewerId) || !array_key_exists($viewerId, LocalStore::players())) {
                throw new InvalidArgumentException('Viewer must be a current player');
            }
            if ($viewerId !== LocalStore::activePlayerId()) {
                throw new BgaUserException('Only the active player may submit this action');
            }
            LocalStore::setCurrentPlayerId($viewerId);

            $action = $request['action'];
            $game->gamestate->checkPossibleAction($action);
            $controller = new action_sevenwondersduel();
            if (!method_exists($controller, $action)) {
                throw new BgaUserException("Unknown action: $action");
            }
            APP_GameAction::setRequestData($request['data']);
            $paymentSymbol = $request['paymentSymbol'] ?? null;
            $options = in_array($action, ['actionConstructBuilding', 'actionConstructWonder'], true)
                ? $game->localPaymentOptions($action, $request['data'])
                : [];
            if (is_null($paymentSymbol) && $options !== []) {
                throw new BgaUserException('A Decree payment symbol must be selected');
            }
            if (!is_null($paymentSymbol)) {
                if (!in_array($paymentSymbol, array_column($options, 'symbol'), true)) {
                    throw new BgaUserException('The selected payment symbol is not available');
                }
            }
            try {
                $paymentItem = null;
                if (!is_null($paymentSymbol)) {
                    $paymentItem = $action === 'actionConstructBuilding'
                        ? \SWD\Building::get($request['data']['buildingId'])
                        : \SWD\Wonder::get($request['data']['wonderId']);
                }
                \SWD\PaymentPlan::forceDecreeIgnoredResource(
                    $paymentSymbol,
                    $paymentItem,
                    is_null($paymentSymbol) ? null : \SWD\Player::getActive()->id,
                );
                $controller->$action();
            } finally {
                \SWD\PaymentPlan::forceDecreeIgnoredResource(null);
            }

            LocalStore::setCurrentPlayerId($viewerId);
            $gamedatas = $game->localGamedatas();
            $gamedatas['gamestate'] = $game->gamestate->state();

            $canonicalAction = self::canonicalFromAction($action, $request['data']);
            $canonicalActions = is_null($canonicalAction) ? null : [$canonicalAction];
            if (!is_null($canonicalActions) && !is_null($paymentSymbol)) {
                $canonicalActions[] = "choose_payment_symbol($paymentSymbol)";
            }
            return [
                'ok' => true,
                'snapshot' => LocalStore::export(),
                'gamedatas' => $gamedatas,
                'refereeState' => $game->localRefereeState(),
                'viewHtml' => self::viewHtml($request, $game),
                'notifications' => $game->localNotifications(),
            ] + self::chanceData($chanceCursor) + array_filter([
                'canonicalAction' => $canonicalAction,
                'canonicalActions' => $canonicalActions,
            ], fn ($value) => !is_null($value));
        } catch (Throwable $error) {
            $chance = is_array($originalSnapshot['chance'] ?? null)
                ? $originalSnapshot['chance']
                : ['tape' => [], 'cursor' => 0];
            return [
                'ok' => false,
                'snapshot' => $originalSnapshot,
                'notifications' => [],
                'error' => $error->getMessage(),
                'errorCategory' => self::errorCategory($error),
                'chanceScopeRegistryHash' => LocalStore::CHANCE_SCOPE_REGISTRY_HASH,
                'chanceCursor' => $chance['cursor'] ?? 0,
                'chanceTape' => $chance['tape'] ?? [],
                'consumedChanceEvents' => [],
            ];
        }
    }

    private static function canonicalAction(array $request): array
    {
        $snapshot = $request['snapshot'] ?? null;
        try {
            if (!isset($request['actionId'])
                || !is_int($request['actionId'])
                || $request['actionId'] < 0
                || $request['actionId'] >= 4512
                || !isset($request['canonicalAction'])
                || !is_string($request['canonicalAction'])
            ) {
                throw new InvalidArgumentException('Invalid canonical action request');
            }
            if (self::actionRegistry()[$request['actionId']] !== $request['canonicalAction']) {
                throw new InvalidArgumentException('Action ID does not match canonical action');
            }
            if (array_key_exists('paymentSymbol', $request)) {
                throw new InvalidArgumentException('Canonical payment must use its action contract');
            }
            $hasPaymentActionId = array_key_exists('paymentActionId', $request);
            $hasPaymentCanonicalAction = array_key_exists('paymentCanonicalAction', $request);
            if ($hasPaymentActionId !== $hasPaymentCanonicalAction) {
                throw new InvalidArgumentException('Incomplete canonical payment action');
            }
            $expectedActions = [$request['canonicalAction']];
            if ($hasPaymentActionId) {
                if (!is_int($request['paymentActionId'])
                    || $request['paymentActionId'] < 4506
                    || $request['paymentActionId'] >= 4512
                    || !is_string($request['paymentCanonicalAction'])
                    || self::actionRegistry()[$request['paymentActionId']] !== $request['paymentCanonicalAction']
                    || preg_match('/^choose_payment_symbol\((coin|clay|wood|stone|glass|papyrus)\)$/D', $request['paymentCanonicalAction'], $payment) !== 1
                ) {
                    throw new InvalidArgumentException('Invalid canonical payment action');
                }
                $request['paymentSymbol'] = $payment[1];
                $expectedActions[] = $request['paymentCanonicalAction'];
            }
            [$action, $data] = self::decodeCanonicalAction($request['canonicalAction']);
            $response = self::action(array_merge($request, [
                'type' => 'action',
                'action' => $action,
                'data' => $data,
            ]));
            if (($response['ok'] ?? false) && ($response['canonicalAction'] ?? null) !== $request['canonicalAction']) {
                throw new InvalidArgumentException('Canonical action does not match its controller data');
            }
            if (($response['ok'] ?? false) && ($response['canonicalActions'] ?? null) !== $expectedActions) {
                throw new InvalidArgumentException('Canonical payment does not match its controller data');
            }
            return $response;
        } catch (Throwable $error) {
            $chance = is_array($snapshot['chance'] ?? null)
                ? $snapshot['chance']
                : ['tape' => [], 'cursor' => 0];
            return [
                'ok' => false,
                'snapshot' => $snapshot,
                'notifications' => [],
                'error' => $error->getMessage(),
                'errorCategory' => self::errorCategory($error),
                'chanceScopeRegistryHash' => LocalStore::CHANCE_SCOPE_REGISTRY_HASH,
                'chanceCursor' => $chance['cursor'] ?? 0,
                'chanceTape' => $chance['tape'] ?? [],
                'consumedChanceEvents' => [],
            ];
        }
    }

    private static function actionSchema(): array
    {
        static $schema = null;
        if (is_null($schema)) {
            $contents = file_get_contents('tools/ai/action_schema.json');
            if ($contents === false) {
                throw new RuntimeException('Action schema is unavailable');
            }
            $schema = json_decode($contents, true, flags: JSON_THROW_ON_ERROR);
        }
        return $schema;
    }

    private static function actionRegistry(): array
    {
        static $actions = null;
        if (is_null($actions)) {
            $contents = file_get_contents('cpp/generated/action_registry.cc');
            if ($contents === false
                || preg_match('/kActionStrings\{\{\R(.*?)\R\}\};/s', $contents, $registry) !== 1
                || preg_match_all('/^\s*("(?:[^"\\\\]|\\\\.)*"),\s*$/m', $registry[1], $encoded) !== 4506
            ) {
                throw new RuntimeException('Action registry is unavailable');
            }
            $actions = array_map(
                fn ($value) => json_decode($value, true, flags: JSON_THROW_ON_ERROR),
                $encoded[1],
            );
            array_push(
                $actions,
                'choose_payment_symbol(coin)',
                'choose_payment_symbol(clay)',
                'choose_payment_symbol(wood)',
                'choose_payment_symbol(stone)',
                'choose_payment_symbol(glass)',
                'choose_payment_symbol(papyrus)',
            );
        }
        return $actions;
    }

    private static function family(string $field, string $value): ?array
    {
        foreach (self::actionSchema()['families'] as $family) {
            if (($family[$field] ?? null) === $value) {
                return $family;
            }
        }
        return null;
    }

    // The BGA client passes null for optional arguments it does not send (for
    // example divinityIdToTop when no Divinity returns on top), so a null
    // argument counts as absent.
    private static function sentArguments(array $data): array
    {
        return array_filter($data, fn ($value) => $value !== null);
    }

    private static function canonicalFromAction(string $action, array $data): ?string
    {
        $family = self::family('controller', $action);
        if (is_null($family)) {
            return null;
        }
        $fields = [];
        foreach ($family['arguments'] as $argument) {
            $name = $argument['name'];
            if (!array_key_exists($name, $data)) {
                if (($argument['optional'] ?? false) === true) {
                    $fields[] = "$name=_";
                    continue;
                }
                throw new InvalidArgumentException("Missing canonical action field: $name");
            }
            $value = $data[$name];
            if ($name === 'offeringTokenIds') {
                if (is_string($value)) {
                    $value = $value === '' ? [] : explode(',', $value);
                }
                if (!is_array($value) || array_filter($value, fn ($item) => filter_var($item, FILTER_VALIDATE_INT) === false) !== []) {
                    throw new InvalidArgumentException('Invalid offering token IDs');
                }
                $encoded = '[' . implode(',', array_map('intval', $value)) . ']';
            } else {
                if (is_bool($value)) {
                    $value = (int) $value;
                }
                if (is_string($value) && preg_match('/^-?[0-9]+$/D', $value)) {
                    $value = (int) $value;
                }
                if (!is_int($value)) {
                    throw new InvalidArgumentException("Invalid canonical action field: $name");
                }
                if ($family['kind'] === 'select_start_player' && $name === 'playerId') {
                    $value -= 1;
                }
                $encoded = (string) $value;
            }
            $fields[] = "$name=$encoded";
        }
        return $family['kind'] . '(' . implode(',', $fields) . ')';
    }

    private static function decodeCanonicalAction(string $canonical): array
    {
        if (!preg_match('/^([a-z][a-z0-9_]*)\((.*)\)$/D', $canonical, $match)) {
            throw new InvalidArgumentException('Invalid canonical action');
        }
        $family = self::family('kind', $match[1]);
        if (is_null($family)) {
            throw new InvalidArgumentException('Unknown canonical action');
        }
        $encodedFields = [];
        $start = 0;
        $depth = 0;
        for ($index = 0; $index < strlen($match[2]); $index++) {
            if ($match[2][$index] === '[') {
                $depth++;
            } elseif ($match[2][$index] === ']') {
                $depth--;
            } elseif ($match[2][$index] === ',' && $depth === 0) {
                $encodedFields[] = substr($match[2], $start, $index - $start);
                $start = $index + 1;
            }
        }
        if ($match[2] !== '') {
            $encodedFields[] = substr($match[2], $start);
        }
        if ($depth !== 0 || count($encodedFields) !== count($family['arguments'])) {
            throw new InvalidArgumentException('Invalid canonical action fields');
        }
        $data = [];
        foreach ($family['arguments'] as $index => $argument) {
            $prefix = $argument['name'] . '=';
            $encoded = $encodedFields[$index];
            if (!str_starts_with($encoded, $prefix)) {
                throw new InvalidArgumentException('Invalid canonical action field order');
            }
            $value = substr($encoded, strlen($prefix));
            if ($value === '_' && ($argument['optional'] ?? false) === true) {
                continue;
            }
            if ($argument['name'] === 'offeringTokenIds') {
                if (!preg_match('/^\[(?:[0-9]+(?:,[0-9]+)*)?\]$/D', $value)) {
                    throw new InvalidArgumentException('Invalid offering token IDs');
                }
                $data[$argument['name']] = substr($value, 1, -1);
                continue;
            }
            if (!preg_match('/^-?[0-9]+$/D', $value)) {
                throw new InvalidArgumentException('Invalid canonical action value');
            }
            $data[$argument['name']] = (int) $value;
        }
        if ($family['kind'] === 'select_start_player') {
            $data['playerId'] += 1;
        }
        return [$family['controller'], $data];
    }

    private static function view(array $request): array
    {
        $snapshot = $request['snapshot'] ?? null;
        try {
            if (!is_array($snapshot)) {
                throw new InvalidArgumentException('View snapshot must be an object');
            }
            LocalStore::load($snapshot);
            $chanceCursor = LocalStore::chanceCursor();
            $game = new LocalSevenWondersDuel();
            $viewerId = $request['viewerId'] ?? null;
            if (!is_int($viewerId) || !array_key_exists($viewerId, LocalStore::players())) {
                throw new InvalidArgumentException('Viewer must be a current player');
            }
            LocalStore::setCurrentPlayerId($viewerId);

            $gamedatas = $game->localGamedatas();
            $gamedatas['gamestate'] = $game->gamestate->state();

            return [
                'ok' => true,
                'snapshot' => $snapshot,
                'gamedatas' => $gamedatas,
                'refereeState' => $game->localRefereeState(),
                'viewHtml' => self::viewHtml($request, $game),
                'notifications' => [],
            ] + self::chanceData($chanceCursor);
        } catch (Throwable $error) {
            return [
                'ok' => false,
                'snapshot' => $snapshot,
                'notifications' => [],
                'error' => $error->getMessage(),
            ];
        }
    }

    private static function validateActions(array $request): array
    {
        $snapshot = $request['snapshot'] ?? null;
        $candidates = $request['candidates'] ?? null;
        $viewerId = $request['viewerId'] ?? null;
        if (!is_array($snapshot)) {
            throw new InvalidArgumentException('Invalid action validation request');
        }
        if (is_null($candidates)) {
            LocalStore::load($snapshot);
            // The acting player's private arguments name their conspiracies.
            LocalStore::setCurrentPlayerId(LocalStore::activePlayerId());
            $state = (new LocalSevenWondersDuel())->gamestate->state();
            $possibleActions = $state['possibleactions'] ?? [];
            if (!is_array($possibleActions)) {
                throw new InvalidArgumentException('Invalid action validation request');
            }
            $candidates = [];
            foreach (array_slice(self::actionRegistry(), 0, 4506) as $canonical) {
                [$action, $data] = self::decodeCanonicalAction($canonical);
                $family = self::family('controller', $action);
                if (in_array($action, $possibleActions, true)
                    && self::candidateMatchesArgs($family['kind'], $data, $state, $snapshot)
                ) {
                    $candidates[] = ['key' => $canonical, 'action' => $action, 'data' => $data];
                }
            }
        }
        if (!is_array($candidates) || count($candidates) > 5000) {
            throw new InvalidArgumentException('Invalid action validation request');
        }
        $validationSnapshot = $snapshot;
        $validationSnapshot['chance'] = [
            'mode' => 'random',
            'tape' => [],
            'cursor' => 0,
            'invocations' => $snapshot['chance']['invocations'] ?? [],
        ];

        $legal = [];
        foreach ($candidates as $candidate) {
            if (!is_array($candidate)
                || !isset($candidate['key'], $candidate['action'], $candidate['data'])
                || !is_string($candidate['key'])
                || !is_string($candidate['action'])
                || !is_array($candidate['data'])
            ) {
                throw new InvalidArgumentException('Invalid action validation candidate');
            }
            try {
                LocalStore::load($validationSnapshot);
                \SWD\Player::$instances = [];
                \SWD\PaymentPlan::forceDecreeIgnoredResource(null);
                if (!is_int($viewerId) || $viewerId !== LocalStore::activePlayerId()) {
                    throw new BgaUserException('Only the active player may submit this action');
                }
                LocalStore::setCurrentPlayerId($viewerId);
                $game = new LocalSevenWondersDuel();
                $game->gamestate->checkPossibleAction($candidate['action']);
                $controller = new action_sevenwondersduel();
                if (!method_exists($controller, $candidate['action'])) {
                    throw new BgaUserException("Unknown action: {$candidate['action']}");
                }
                APP_GameAction::setRequestData($candidate['data']);
                $controller->{$candidate['action']}();
                $legal[] = $candidate['key'];
            } catch (Throwable) {
            }
        }

        LocalStore::load($snapshot);
        \SWD\Player::$instances = [];
        return [
            'ok' => true,
            'snapshot' => $snapshot,
            'legal' => $legal,
        ] + self::chanceData(LocalStore::chanceCursor());
    }

    private static function candidateMatchesArgs(string $kind, array $data, array $state, array $snapshot): bool
    {
        $args = $state['args'] ?? [];
        if ($kind === 'choose_divinity_from_deck') {
            return array_key_exists('divinityIdToTop', $data) === (count($args['divinities'] ?? []) > 2);
        }
        if (($state['name'] ?? null) !== 'playerTurn') {
            return true;
        }
        $available = [];
        foreach ($args['draftpool']['cards'] ?? [] as $card) {
            if (($card['available'] ?? false) && array_key_exists('building', $card)) {
                $available[] = $card['building'];
            }
        }
        if (in_array($kind, ['construct_building', 'discard_building'], true)) {
            return in_array($data['buildingId'], $available, true);
        }
        if ($kind === 'construct_wonder') {
            $wonders = [];
            foreach ($args['wondersSituation'][$snapshot['activePlayerId']] ?? [] as $wonder) {
                if (!$wonder['constructed']) {
                    $wonders[] = $wonder['wonder'];
                }
            }
            return in_array($data['buildingId'], $available, true)
                && in_array($data['wonderId'], $wonders, true);
        }
        if ($kind === 'prepare_conspiracy') {
            $conspiracies = [];
            foreach ($args['_private']['myConspiracies'] ?? [] as $card) {
                $conspiracies[] = $card['id'];
            }
            return in_array($data['buildingId'], $available, true)
                && in_array($data['conspiracyId'], $conspiracies, true);
        }
        return true;
    }

    private static function paymentOptions(array $request): array
    {
        $snapshot = $request['snapshot'] ?? null;
        try {
            if (!is_array($snapshot)
                || !isset($request['action'])
                || !is_string($request['action'])
                || !isset($request['data'])
                || !is_array($request['data'])
            ) {
                throw new InvalidArgumentException('Invalid payment options request');
            }
            $request['data'] = self::sentArguments($request['data']);
            LocalStore::load($snapshot);
            $chanceCursor = LocalStore::chanceCursor();
            $viewerId = $request['viewerId'] ?? null;
            if (!is_int($viewerId) || $viewerId !== LocalStore::activePlayerId()) {
                throw new BgaUserException('Only the active player may request payment options');
            }
            LocalStore::setCurrentPlayerId($viewerId);
            $game = new LocalSevenWondersDuel();
            $game->gamestate->checkPossibleAction($request['action']);
            $options = $game->localPaymentOptions($request['action'], $request['data']);
            return [
                'ok' => true,
                'snapshot' => $snapshot,
                'options' => $options,
            ] + self::chanceData($chanceCursor);
        } catch (Throwable $error) {
            return [
                'ok' => false,
                'snapshot' => $snapshot,
                'options' => [],
                'error' => $error->getMessage(),
            ];
        } finally {
            \SWD\PaymentPlan::forceDecreeIgnoredResource(null);
        }
    }

    private static function chanceData(int $cursor): array
    {
        return [
            'chanceScopeRegistryHash' => LocalStore::CHANCE_SCOPE_REGISTRY_HASH,
            'chanceCursor' => LocalStore::chanceCursor(),
            'chanceTape' => LocalStore::chanceTape(),
            'consumedChanceEvents' => LocalStore::chanceEventsSince($cursor),
        ];
    }

    private static function viewHtml(array $request, LocalSevenWondersDuel $game): string
    {
        return ($request['rulesOnly'] ?? false) === true ? '' : LocalView::render($game);
    }

    private static function errorCategory(Throwable $error): string
    {
        if ($error instanceof BgaUserException) {
            return 'illegal_action';
        }
        if ($error instanceof InvalidArgumentException || $error instanceof TypeError) {
            return 'invalid_request';
        }
        return 'runtime_error';
    }
}

if (PHP_SAPI === 'cli' && realpath($_SERVER['SCRIPT_FILENAME'] ?? '') === __FILE__) {
    if (($argv[1] ?? null) === '--jsonl') {
        while (($input = fgets(STDIN)) !== false) {
            try {
                $request = json_decode(trim($input), true, flags: JSON_THROW_ON_ERROR);
                $response = BgaRuntime::handle($request);
            } catch (Throwable $error) {
                $response = [
                    'ok' => false,
                    'error' => $error->getMessage(),
                    'errorCategory' => 'invalid_request',
                ];
            }
            echo json_encode($response, JSON_UNESCAPED_SLASHES | JSON_THROW_ON_ERROR) . PHP_EOL;
            flush();
        }
        exit(0);
    }
    try {
        $input = stream_get_contents(STDIN);
        $request = json_decode($input === '' ? '{}' : $input, true, flags: JSON_THROW_ON_ERROR);
        echo json_encode(BgaRuntime::handle($request), JSON_UNESCAPED_SLASHES | JSON_THROW_ON_ERROR);
    } catch (Throwable $error) {
        fwrite(STDERR, $error->getMessage() . PHP_EOL);
        exit(1);
    }
}
