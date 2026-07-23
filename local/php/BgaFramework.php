<?php

namespace {
    require_once __DIR__ . '/LocalStore.php';

    function clienttranslate(string $text): string
    {
        return $text;
    }

    function totranslate(string $text): string
    {
        return $text;
    }

    if (!function_exists('_')) {
        function _(string $text): string
        {
            return $text;
        }
    }

    class BgaUserException extends RuntimeException
    {
    }

    class BgaSystemException extends RuntimeException
    {
    }

    class BgaVisibleSystemException extends RuntimeException
    {
    }

    class APP_DbObject
    {
        public static function DbQuery(string $sql): bool
        {
            return LocalStore::query($sql);
        }

        public static function getCollectionFromDB(string $sql): array
        {
            return LocalStore::collection($sql);
        }

        public static function getUniqueValueFromDB(string $sql): mixed
        {
            return LocalStore::unique($sql);
        }

        public static function escapeStringForDB(mixed $value): string
        {
            return addslashes((string) $value);
        }
    }

    class APP_GameAction
    {
        public const AT_posint = 1;
        public const AT_int = 2;
        public const AT_numberlist = 3;
        public const AT_alphanum = 4;

        private static array $requestData = [];

        public static function setRequestData(array $data): void
        {
            self::$requestData = $data;
        }

        public static function getArg(string $name, int $type, bool $required = false): mixed
        {
            if (!array_key_exists($name, self::$requestData)) {
                if ($required) {
                    throw new BgaUserException("Missing argument: $name");
                }
                return null;
            }

            $value = self::$requestData[$name];
            if ($type === self::AT_posint && (is_int($value) || is_string($value) && preg_match('/^\d+$/D', $value)) && (int) $value >= 0) {
                return (int) $value;
            }
            if ($type === self::AT_int && (is_int($value) || is_string($value) && preg_match('/^-?\d+$/D', $value))) {
                return (int) $value;
            }
            if ($type === self::AT_numberlist && is_string($value) && preg_match('/^\d*(?:,\d+)*$/D', $value)) {
                return $value;
            }
            if ($type === self::AT_alphanum && is_string($value) && preg_match('/^[A-Za-z0-9_]+$/D', $value)) {
                return $value;
            }
            throw new BgaUserException("Invalid argument: $name");
        }

        public static function isArg(string $name): bool
        {
            return array_key_exists($name, self::$requestData);
        }

        public static function setAjaxMode(): void
        {
        }

        public static function ajaxResponse(): void
        {
        }

        public static function trace(string $message): void
        {
        }
    }

    define('AT_posint', APP_GameAction::AT_posint);
    define('AT_int', APP_GameAction::AT_int);
    define('AT_numberlist', APP_GameAction::AT_numberlist);
    define('AT_alphanum', APP_GameAction::AT_alphanum);

    final class LocalDeckFactory
    {
        public function createDeck(string $name): \Bga\GameFramework\Components\Deck
        {
            return new \Bga\GameFramework\Components\Deck($name);
        }
    }

    final class LocalGamestate
    {
        private ?array $states = null;

        public function state_id(): int
        {
            return LocalStore::stateId();
        }

        public function state(): array
        {
            $state = $this->definition();
            $args = $state['args'] ?? null;
            $stateArgs = is_string($args) && method_exists(SevenWondersDuel::get(), $args)
                ? SevenWondersDuel::get()->$args()
                : [];
            if (isset($stateArgs['_private']) && is_array($stateArgs['_private'])) {
                $stateArgs['_private'] = $stateArgs['_private'][LocalStore::currentPlayerId()] ?? [];
            }
            $state['args'] = $stateArgs;
            return $state;
        }

        public function definition(): array
        {
            $states = $this->getStatesAsArray();
            return $states[$this->state_id()] ?? [];
        }

        public function jumpToState(int $stateId): void
        {
            LocalStore::setStateId($stateId);
        }

        public function nextState(string $transition = ''): void
        {
            $transitions = $this->definition()['transitions'] ?? [];
            if (array_key_exists($transition, $transitions)) {
                $this->jumpToState((int) $transitions[$transition]);
            } elseif ($transition === '' && count($transitions) === 1) {
                $this->jumpToState((int) reset($transitions));
            } else {
                throw new BgaVisibleSystemException("Unknown local transition: $transition");
            }

            $entryAction = $this->definition()['action'] ?? null;
            $game = SevenWondersDuel::get();
            if (is_string($entryAction) && method_exists($game, $entryAction)) {
                $game->$entryAction();
            }
        }

        public function changeActivePlayer(int $playerId): void
        {
            LocalStore::setActivePlayerId($playerId);
        }

        public function checkPossibleAction(string $action): void
        {
            if (!in_array($action, $this->definition()['possibleactions'] ?? [], true)) {
                throw new BgaUserException("Action $action is not possible in the current state");
            }
        }

        public function getStatesAsArray(): array
        {
            if ($this->states === null) {
                $machinestates = [];
                require dirname(__DIR__, 2) . '/states.inc.php';
                $machinestates[SevenWondersDuel::STATE_GAME_END_ID] = [
                    'name' => SevenWondersDuel::STATE_GAME_END_NAME,
                    'type' => 'manager',
                ];
                $this->states = $machinestates;
            }
            return $this->states;
        }
    }
}

namespace Bga\GameFramework {
    class NotificationMessage
    {
        public function __construct(public string $message)
        {
        }

        public function __toString(): string
        {
            return $this->message;
        }
    }

    class UserException extends \RuntimeException
    {
        public function __construct(string|NotificationMessage $message = '', array $args = [])
        {
            parent::__construct((string) $message);
        }
    }

    class VisibleSystemException extends \RuntimeException
    {
    }

    class Table extends \APP_DbObject
    {
        public \LocalDeckFactory $deckFactory;
        public \LocalGamestate $gamestate;
        private array $notifications = [];

        public function __construct()
        {
            require_once dirname(__DIR__, 2) . '/material.inc.php';
            $this->deckFactory = new \LocalDeckFactory();
            $this->gamestate = new \LocalGamestate();
        }

        public static function initGameStateLabels(array $labels): void
        {
        }

        public static function getGameinfos(): array
        {
            $gameinfos = [];
            require dirname(__DIR__, 2) . '/gameinfos.inc.php';
            return $gameinfos;
        }

        public static function setGameStateInitialValue(string $name, mixed $value): void
        {
            \LocalStore::setGlobal($name, $value, true);
        }

        public static function setGameStateValue(string $name, mixed $value): void
        {
            \LocalStore::setGlobal($name, $value);
        }

        public static function getGameStateValue(string $name): mixed
        {
            return \LocalStore::getGlobal($name);
        }

        public static function incGameStateValue(string $name, int $increase): int
        {
            $value = (int) \LocalStore::getGlobal($name) + $increase;
            \LocalStore::setGlobal($name, $value);
            return $value;
        }

        public static function initStat(string $type, string $name, int $value): void
        {
            \LocalStore::initStat($type, $name, $value);
        }

        public static function incStat(int $increase, string $name, ?int $playerId = null): void
        {
            \LocalStore::incStat($increase, $name, $playerId);
        }

        public static function setStat(int $value, string $name, ?int $playerId = null): void
        {
            \LocalStore::setStat($value, $name, $playerId);
        }

        public static function reattributeColorsBasedOnPreferences(array $players, array $colors): void
        {
        }

        public static function reloadPlayersBasicInfos(): void
        {
        }

        public static function loadPlayersBasicInfos(): array
        {
            return \LocalStore::players();
        }

        public static function getCurrentPlayerId(bool $allowNull = false): ?int
        {
            return \LocalStore::currentPlayerId();
        }

        public static function getActivePlayerId(): ?int
        {
            return \LocalStore::activePlayerId();
        }

        public static function getActivePlayerName(): string
        {
            $playerId = self::getActivePlayerId();
            return (string) (\LocalStore::players()[$playerId]['player_name'] ?? '');
        }

        public static function activeNextPlayer(): int
        {
            $ids = array_keys(\LocalStore::players());
            $current = \LocalStore::activePlayerId();
            $index = $current === null ? -1 : array_search($current, $ids, true);
            $next = $ids[((int) $index + 1) % count($ids)];
            \LocalStore::setActivePlayerId($next);
            \LocalStore::setCurrentPlayerId($next);
            return $next;
        }

        public static function giveExtraTime(int $playerId): void
        {
        }

        public static function checkAction(string $action): void
        {
            \SevenWondersDuel::get()->gamestate->checkPossibleAction($action);
        }

        public function notifyAllPlayers(string $type, string $message, array $args): void
        {
            $this->notifications[] = ['type' => $type, 'message' => $message, 'args' => $args];
        }

        public function notifyPlayer(int $playerId, string $type, string $message, array $args): void
        {
            $this->notifications[] = ['type' => $type, 'player_id' => $playerId, 'message' => $message, 'args' => $args];
        }

        public function localNotifications(): array
        {
            return $this->notifications;
        }
    }
}

namespace Bga\GameFramework\Components {
    class Deck
    {
        public function __construct(private string $name)
        {
            \LocalStore::registerDeck($name);
        }

        public function createCards(array $definitions, string|int $location = 'deck', int $locationArg = 0): array
        {
            $deck =& \LocalStore::deck($this->name);
            $ids = [];
            foreach ($definitions as $definition) {
                for ($i = 0; $i < (int) ($definition['nbr'] ?? 1); $i++) {
                    $id = \LocalStore::nextDeckId($this->name);
                    $deck[] = [
                        'id' => $id,
                        'type' => $definition['type'],
                        'type_arg' => (int) ($definition['type_arg'] ?? 0),
                        'location' => $location,
                        'location_arg' => $locationArg,
                    ];
                    $ids[] = $id;
                }
            }
            return $ids;
        }

        public function shuffle(string|int $location): void
        {
            $deck =& \LocalStore::deck($this->name);
            $indexes = [];
            foreach ($deck as $index => $card) {
                if ($card['location'] == $location) {
                    $indexes[] = $index;
                }
            }
            if (\LocalStore::chanceMode() === 'random') {
                for ($i = count($indexes) - 1; $i > 0; $i--) {
                    $j = \LocalStore::randomIndex($i + 1);
                    [$indexes[$i], $indexes[$j]] = [$indexes[$j], $indexes[$i]];
                }
            } else {
                $indexes = \LocalStore::chanceShuffle($this->name, $location, $deck, $indexes);
            }
            foreach ($indexes as $position => $index) {
                $deck[$index]['location_arg'] = $position;
            }
        }

        public function moveCard(int $id, string|int $location, int $locationArg = 0): void
        {
            $deck =& \LocalStore::deck($this->name);
            foreach ($deck as &$card) {
                if ((int) $card['id'] === $id) {
                    $card['location'] = $location;
                    $card['location_arg'] = $locationArg;
                    unset($card);
                    return;
                }
            }
            unset($card);
            throw new \RuntimeException("Unknown {$this->name} card $id");
        }

        public function moveCards(array $ids, string|int $location, int $locationArg = 0): void
        {
            foreach ($ids as $id) {
                $this->moveCard((int) $id, $location, $locationArg);
            }
        }

        public function moveAllCardsInLocation(string|int $from, string|int $to): void
        {
            foreach (array_keys($this->getCardsInLocation($from)) as $id) {
                $this->moveCard((int) $id, $to);
            }
        }

        public function getCard(int $id): ?array
        {
            foreach (\LocalStore::deck($this->name) as $card) {
                if ((int) $card['id'] === $id) {
                    return $card;
                }
            }
            return null;
        }

        public function getCardOnTop(string|int $location): ?array
        {
            $cards = $this->getCardsInLocation($location);
            if ($cards === []) {
                return null;
            }
            usort($cards, fn(array $a, array $b) => $b['location_arg'] <=> $a['location_arg']);
            return $cards[0];
        }

        public function getCardsInLocation(string|int $location, string|int|null $locationArg = null, ?string $orderBy = null): array
        {
            $cards = [];
            foreach (\LocalStore::deck($this->name) as $card) {
                if ($card['location'] == $location && ($locationArg === null || $card['location_arg'] == $locationArg)) {
                    $cards[$card['id']] = $card;
                }
            }
            if ($orderBy === 'card_location_arg') {
                uasort($cards, fn(array $a, array $b) => $a['location_arg'] <=> $b['location_arg']);
            }
            return $cards;
        }

        public function getCardsOfTypeInLocation(
            string|int $type,
            int|string|null $typeArg,
            string|int $location,
            int|string|null $locationArg = null,
        ): array {
            return array_filter(
                $this->getCardsInLocation($location, $locationArg),
                fn(array $card) => $card['type'] == $type
                    && ($typeArg === null || $card['type_arg'] == $typeArg),
            );
        }

        public function getCardsOfType(string|int $type, int|string|null $typeArg = null): array
        {
            $cards = [];
            foreach (\LocalStore::deck($this->name) as $card) {
                if ($card['type'] == $type && ($typeArg === null || $card['type_arg'] == $typeArg)) {
                    $cards[$card['id']] = $card;
                }
            }
            return $cards;
        }

        public function pickCardForLocation(string|int $from, string|int $to, int $locationArg = 0): ?array
        {
            $card = $this->getCardOnTop($from);
            if ($card === null) {
                return null;
            }
            $this->moveCard((int) $card['id'], $to, $locationArg);
            return $this->getCard((int) $card['id']);
        }

        public function pickCardsForLocation(int $count, string|int $from, string|int $to, ?int $locationArg = null): array
        {
            $cards = [];
            for ($i = 0; $i < $count; $i++) {
                $card = $this->pickCardForLocation($from, $to, $locationArg === null ? 0 : $locationArg + $i);
                if ($card === null) {
                    break;
                }
                $cards[$card['id']] = $card;
            }
            return $cards;
        }

        public function insertCardOnExtremePosition(int $id, string|int $location, bool $top): void
        {
            $position = $this->getExtremePosition($top, $location) + ($top ? 1 : -1);
            $this->moveCard($id, $location, $position);
        }

        public function getExtremePosition(bool $getMax, string|int $location): int
        {
            $positions = array_column($this->getCardsInLocation($location), 'location_arg');
            if ($positions === []) {
                return 0;
            }
            return $getMax ? max($positions) : min($positions);
        }

        public function countCardInLocation(string|int $location, string|int|null $locationArg = null): int
        {
            return count($this->getCardsInLocation($location, $locationArg));
        }
    }
}
