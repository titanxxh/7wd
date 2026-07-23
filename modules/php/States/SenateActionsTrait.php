<?php

namespace SWD\States;

use SWD\Divinities;
use SWD\Draftpool;
use SWD\MilitaryTrack;
use SWD\Player;
use SWD\Players;
use SWD\ProgressToken;
use SWD\Senate;
use SWD\Wonders;

trait SenateActionsTrait {

    /**
     * Which data to pass with the state change to onEnteringState() in JavaScript.
     * Warning: this "arg" method can be called before the "enterState" method so don't expect data modifications by the "enterState" method to be available in the "arg" method!
     * @return array
     */
    public function argSenateActions() {
        $data = [
            'senateActionsLeft' => $this->getGameStateValue(self::VALUE_SENATE_ACTIONS_LEFT),
            'senateActionsSection' => $this->getGameStateValue(self::VALUE_SENATE_ACTIONS_SECTION),
            'senateSituation' => Senate::getSituation(),
            // TODO: not sure what is needed below, I can image the cost of age/wonder cards can change with certain Decrees
            'draftpool' => Draftpool::get(),
            'wondersSituation' => Wonders::getSituation(),
            'playersSituation' => Players::getSituation(),
        ];
        if ($this->getGameStateValue(self::OPTION_PANTHEON)) {
            $data['divinitiesSituation'] = Divinities::getSituation();
        }
        $this->addConspiraciesSituation($data); // When refreshing the page in this state, the private information should be passed.
        return $data;
    }

    public function enterStateSenateActions() {
        $this->giveExtraTime($this->getActivePlayerId());
    }

    public function actionPlaceInfluence($chamber) {
        $this->checkAction("actionPlaceInfluence");
        if ($this->gamestate->state()['name'] == self::STATE_SENATE_ACTIONS_NAME
            && (int)ceil($chamber / 2) != $this->getGameStateValue(self::VALUE_SENATE_ACTIONS_SECTION)
        ) {
            throw new \BgaUserException(clienttranslate('The selected Senate chamber is outside this Politician section.'));
        }
        $this->setGameStateValue(self::VALUE_OPTIONAL_PLACE_INFLUENCE, 0);

        $payment = Senate::placeInfluence($chamber);

        $this->senateActionNextState($payment ? $payment->militarySenateActions : []);
    }

    public function actionMoveInfluence($chamberFrom, $chamberTo) {
        $this->checkAction("actionMoveInfluence");

        $payment = Senate::moveInfluence($chamberFrom, $chamberTo);

        $this->senateActionNextState($payment ? $payment->militarySenateActions : []);
    }

    public function actionSkipMoveInfluence() {
        $this->checkAction("actionSkipMoveInfluence");

        $stateName = $this->gamestate->state()['name'];
        if ($stateName == self::STATE_PLACE_INFLUENCE_NAME
            && !$this->getGameStateValue(self::VALUE_OPTIONAL_PLACE_INFLUENCE)
        ) {
            throw new \BgaUserException(clienttranslate('This Influence placement cannot be skipped.'));
        }
        if ($stateName == self::STATE_PLACE_INFLUENCE_NAME) {
            $this->setGameStateValue(self::VALUE_OPTIONAL_PLACE_INFLUENCE, 0);
        }
        if ($stateName == self::STATE_SENATE_ACTIONS_NAME) {
            $this->notifyAllPlayers(
                'message',
                clienttranslate('${player_name} skips the remaining ${actionLeft} Senate Action(s)'),
                [
                    'actionLeft' => $this->getGameStateValue(self::VALUE_SENATE_ACTIONS_LEFT),
                    'player_name' => Player::getActive()->name,
                ]
            );
            $this->setGameStateValue(self::VALUE_SENATE_ACTIONS_LEFT, 0);
        }
        else {
            $this->notifyAllPlayers(
                'message',
                $stateName == self::STATE_PLACE_INFLUENCE_NAME
                    ? clienttranslate('${player_name} chose not to place an Influence cube')
                    : clienttranslate('${player_name} chose not to move an Influence cube'),
                [
                    'player_name' => Player::getActive()->name,
                ]
            );
        }

        $this->senateActionNextState();
    }

    public function actionRemoveInfluence($chamber) {
        $this->checkAction("actionRemoveInfluence");

        $payment = Senate::removeInfluence($chamber);

        $this->senateActionNextState($payment ? $payment->militarySenateActions : []);
    }

    public function senateActionNextState($militarySenateActions=[]) {
        if ($this->gamestate->state()['name'] == self::STATE_SENATE_ACTIONS_NAME) {
            if ((int)($this->incGameStateValue(self::VALUE_SENATE_ACTIONS_LEFT, -1)) > 0) {
                if ($this->checkImmediateVictory()) {
                    $this->gamestate->nextState( self::STATE_GAME_END_DEBUG_NAME );
                }
                else {
                    if (count($militarySenateActions) > 0) {
                        $this->prependStateStack([self::STATE_SENATE_ACTIONS_NAME]); // Continue with senate actions after..
                        $this->prependStateStackAndContinue($militarySenateActions); // First handle military token senate action(s)
                    }
                    else {
                        $this->gamestate->nextState( self::STATE_SENATE_ACTIONS_NAME);
                    }
                }
            }
            else {
                $this->prependStateStackAndContinue($militarySenateActions);
            }
        }
        else {
            $this->prependStateStackAndContinue($militarySenateActions);
        }
    }

    public function stateStackNextState($stateIfEmpty = self::STATE_NEXT_PLAYER_TURN_NAME) {
        if ($this->checkImmediateVictory()) {
            $this->gamestate->nextState( self::STATE_GAME_END_DEBUG_NAME );
        }
        else {
            $stack = $this->getStateStack();

            while (count($stack) > 0) {
                $nextState = array_shift($stack);
                if (is_string($nextState) && strpos($nextState, self::INTERNAL_STATE_RESUME_MILITARY_NAME . ':') === 0) {
                    $this->setGlobalVarcharValue(self::GLOBAL_VARCHAR_STATE_STACK, json_encode($stack));
                    $stack = array_merge($this->resumeMilitaryMovement($nextState), $stack);
                    $this->setGlobalVarcharValue(self::GLOBAL_VARCHAR_STATE_STACK, json_encode($stack));
                    if ($this->checkImmediateVictory()) {
                        $this->gamestate->nextState(self::STATE_GAME_END_DEBUG_NAME);
                        return;
                    }
                    continue;
                }
                if ($nextState == self::INTERNAL_STATE_PLACE_INFLUENCE_FORCED_NAME) {
                    $this->setGameStateValue(self::VALUE_OPTIONAL_PLACE_INFLUENCE, 0);
                    $this->setGlobalVarcharValue(self::GLOBAL_VARCHAR_STATE_STACK, json_encode($stack));
                    $this->gamestate->nextState(self::STATE_PLACE_INFLUENCE_NAME);
                    return;
                }
                $shouldSkipMethod = "shouldSkip" . ucfirst($nextState);
                if (method_exists($this, $shouldSkipMethod) &&
                    $this->{$shouldSkipMethod}()
                ) {
                    // We now have skipped this state, save the state stack and continue the while loop.
                    $this->setGlobalVarcharValue(self::GLOBAL_VARCHAR_STATE_STACK, json_encode($stack));
                }
                else {
                    //Call the preEnterState function for this state if it exists.
                    $preEnterStateMethod = "preEnterState" . ucfirst($nextState);
                    if (method_exists($this, $preEnterStateMethod) && !$this->{$preEnterStateMethod}()) {
                        // If the preEnter method returns false, it is interrupting the state stack itself.
                        return;
                    }
                    else {
                        if ($nextState == self::STATE_PLACE_INFLUENCE_NAME) {
                            $this->setGameStateValue(self::VALUE_OPTIONAL_PLACE_INFLUENCE, 1);
                        }
                        // Save the state stack first.
                        $this->setGlobalVarcharValue(self::GLOBAL_VARCHAR_STATE_STACK, json_encode($stack));
                        // Skip method does not exist or result is false, we can go into this state.
                        $this->gamestate->nextState( $nextState );
                        return;
                    }
                }
            }

            // Stack is empty. We used to do a $this->gamestate->nextState( $stateIfEmpty ) here, but it's possible the preEnter function for this stateIfEmpty state has something to interupt first (divinity selection when a Mythology token is collected).
            $this->prependStateStackAndContinue([$stateIfEmpty]);
        }
    }

    public function prependStateStackAndContinue(Array $states) {
        $this->prependStateStack($states);
        $this->stateStackNextState();
    }

    public function prependStateStack(Array $states) {
        $stack = $this->getStateStack();
        $stack = array_merge($states, $stack);
        $this->setGlobalVarcharValue(self::GLOBAL_VARCHAR_STATE_STACK, json_encode($stack));
    }

    public function getStateStack() {
        $stack = json_decode($this->getGlobalVarcharValue(self::GLOBAL_VARCHAR_STATE_STACK));
        if (!is_array($stack)) $stack = []; // Needed during launch of Agora expansion when running games don't have the state stack value yet.
        return $stack;
    }

    public function setStateStack($stack) {
        $this->setGlobalVarcharValue(self::GLOBAL_VARCHAR_STATE_STACK, json_encode($stack));
    }

    private function resumeMilitaryMovement($state) {
        $parts = explode(':', $state);
        if (count($parts) != 3 || (int)$parts[2] < 1) {
            throw new \BgaSystemException('Invalid military movement continuation.');
        }

        $player = Player::get((int)$parts[1]);
        $payment = MilitaryTrack::resumePawn($player, (int)$parts[2]);
        $this->notifyAllPlayers(
            'militaryMovement',
            clienttranslate('${player_name} resumes the Conflict pawn movement'),
            [
                'player_name' => $player->name,
                'playerId' => $player->id,
                'payment' => $payment,
            ]
        );

        $states = [];
        if ($player !== Player::getActive() && count($payment->militaryTokens) > 0) {
            $states[] = self::STATE_PLAYER_SWITCH_NAME;
        }
        foreach ($payment->militaryTokens as $token) {
            if ($token['value'] == 2) {
                $states[] = self::INTERNAL_STATE_PLACE_INFLUENCE_FORCED_NAME;
                $this->notifyAllPlayers(
                    'message',
                    clienttranslate('A small military token is removed, ${player_name} must place an Influence cube'),
                    ['player_name' => $player->name]
                );
            }
            if ($token['value'] == 5) {
                $states[] = self::STATE_REMOVE_INFLUENCE_NAME;
                $states[] = self::STATE_MOVE_INFLUENCE_NAME;
                $this->notifyAllPlayers(
                    'message',
                    clienttranslate('A large military token is removed, ${player_name} must remove an Influence cube and may move an Influence cube'),
                    ['player_name' => $player->name]
                );
            }
        }
        if (count($payment->militaryPoliorceticsPositions) > 0) {
            $this->notifyAllPlayers(
                'message',
                clienttranslate('${opponentName} discarded ${coins} coin(s) for ${player_name}\'s Conflict pawn movement (Progress Token “${progressTokenName}”)'),
                [
                    'i18n' => ['progressTokenName'],
                    'player_name' => $player->name,
                    'opponentName' => $player->getOpponent()->name,
                    'progressTokenName' => \SWD\ProgressToken::get(14)->name,
                    'coins' => count($payment->militaryPoliorceticsPositions),
                ]
            );
        }
        if ($payment->militaryRemoveMinerva) {
            $this->notifyAllPlayers(
                'message',
                clienttranslate('The Conflict pawn movement ended because the Minerva pawn blocked it, the Minerva pawn was then discarded.'),
                []
            );
        }
        if ($player !== Player::getActive() && count($payment->militaryTokens) > 0) {
            $states[] = self::STATE_PLAYER_SWITCH_NAME;
        }
        if ($payment->militaryRemainingSteps > 0) {
            $states[] = MilitaryTrack::getResumeState($player, $payment->militaryRemainingSteps);
        }
        return $states;
    }
}
