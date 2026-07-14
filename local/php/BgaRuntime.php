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
}

final class BgaRuntime
{
    public static function handle(array $request): array
    {
        $type = $request['type'] ?? 'bootstrap';
        if ($type === 'action') {
            return self::action($request);
        }
        if ($type === 'view') {
            return self::view($request);
        }
        if ($type !== 'bootstrap') {
            throw new InvalidArgumentException('Unknown runtime request type');
        }

        LocalStore::reset((int) ($request['seed'] ?? 1));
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
            'viewHtml' => LocalView::render($game),
            'notifications' => $game->localNotifications(),
        ];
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
            $controller->$action();

            LocalStore::setCurrentPlayerId($viewerId);
            $gamedatas = $game->localGamedatas();
            $gamedatas['gamestate'] = $game->gamestate->state();

            return [
                'ok' => true,
                'snapshot' => LocalStore::export(),
                'gamedatas' => $gamedatas,
                'viewHtml' => LocalView::render($game),
                'notifications' => $game->localNotifications(),
            ];
        } catch (Throwable $error) {
            return [
                'ok' => false,
                'snapshot' => $originalSnapshot,
                'notifications' => [],
                'error' => $error->getMessage(),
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
                'viewHtml' => LocalView::render($game),
                'notifications' => [],
            ];
        } catch (Throwable $error) {
            return [
                'ok' => false,
                'snapshot' => $snapshot,
                'notifications' => [],
                'error' => $error->getMessage(),
            ];
        }
    }
}

if (PHP_SAPI === 'cli' && realpath($_SERVER['SCRIPT_FILENAME'] ?? '') === __FILE__) {
    try {
        $input = stream_get_contents(STDIN);
        $request = json_decode($input === '' ? '{}' : $input, true, flags: JSON_THROW_ON_ERROR);
        echo json_encode(BgaRuntime::handle($request), JSON_UNESCAPED_SLASHES | JSON_THROW_ON_ERROR);
    } catch (Throwable $error) {
        fwrite(STDERR, $error->getMessage() . PHP_EOL);
        exit(1);
    }
}
