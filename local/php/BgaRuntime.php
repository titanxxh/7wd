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
        if ($action === 'actionConstructBuilding' && isset($data['buildingId']) && is_int($data['buildingId'])) {
            $item = \SWD\Building::get($data['buildingId']);
        } elseif ($action === 'actionConstructWonder' && isset($data['wonderId']) && is_int($data['wonderId'])) {
            $item = \SWD\Wonder::get($data['wonderId']);
        } else {
            throw new InvalidArgumentException('Payment options require a construction action');
        }
        $candidates = [];
        foreach ([COINS, CLAY, WOOD, STONE, GLASS, PAPYRUS] as $symbol) {
            try {
                \SWD\PaymentPlan::forceDecreeIgnoredResource($symbol, $item, $player->id);
                $payment = $player->getPaymentPlan($item);
                $tradeCost = 0;
                foreach ($payment->steps as $step) {
                    if (!in_array($step->resource, [COINS, LINKED_BUILDING], true)) {
                        $tradeCost += $step->cost;
                    }
                }
                $candidates[] = [
                    'symbol' => $symbol,
                    'totalCost' => $payment->totalCost(),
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
        if ($type === 'view') {
            return self::view($request);
        }
        if ($type === 'validate_actions') {
            return self::validateActions($request);
        }
        if ($type === 'payment_options') {
            return self::paymentOptions($request);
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
            if (!is_null($paymentSymbol)) {
                $options = $game->localPaymentOptions($action, $request['data']);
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

            return [
                'ok' => true,
                'snapshot' => LocalStore::export(),
                'gamedatas' => $gamedatas,
                'refereeState' => $game->localRefereeState(),
                'viewHtml' => self::viewHtml($request, $game),
                'notifications' => $game->localNotifications(),
            ] + self::chanceData($chanceCursor);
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
        if (!is_array($snapshot) || !is_array($candidates) || count($candidates) > 5000) {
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
