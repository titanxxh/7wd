<?php

namespace SWD;

use SevenWondersDuel;

class ProgressToken extends Item
{

    /**
     * @param $id
     * @return ProgressToken
     */
    public static function get($id) {
        return Material::get()->progressTokens[$id];
    }

    /**
     * @param Player $player
     * @param $cardId
     * @return PaymentPlan
     */
    public function construct(Player $player, $building = null, $discardedBuilding = false, $offeringTokens = null) {
        $payment = parent::construct($player, $building, $discardedBuilding);

        SevenWondersDuel::get()->progressTokenDeck->insertCardOnExtremePosition($this->id, $player->id, true);

        SevenWondersDuel::get()->incStat(1, SevenWondersDuel::STAT_PROGRESS_TOKENS, $player->id);

        $source = 'board';
        if (SevenWondersDuel::get()->gamestate->state()['name'] == SevenWondersDuel::STATE_CHOOSE_PROGRESS_TOKEN_FROM_BOX_NAME) {
            if (SevenWondersDuel::get()->progressTokenDeck->countCardInLocation('selection') == 2) {
                $source = 'wonder';
            }
            else {
                $source = 'conspiracy';
            }
        }
        elseif (SevenWondersDuel::get()->gamestate->state()['name'] == SevenWondersDuel::STATE_CHOOSE_ENKI_PROGRESS_TOKEN_NAME) {
            $source = 'divinity';
        }

        if ($this->id == 4 && $player->hasDivinity(2) && $this->gatheredSciencePairNotification($player)) {
            $payment->selectProgressToken = true;
        }

        $delayedNotifications = $this->constructEffects($player, $payment);

        // We want to send this notification first, before the detailed "effects" notifications.
        // So constructEffects updates the payment object and will return delayedNotifications.
        // then we send delayedNotifications after this one.
        SevenWondersDuel::get()->notifyAllPlayers(
            'progressTokenChosen',
            clienttranslate('${player_name} chose Progress token “${progressTokenName}”'),
            [
                'i18n' => ['progressTokenName'],
                'progressTokenName' => $this->name,
                'player_name' => $player->name,
                'playerId' => $player->id,
                'progressTokenId' => $this->id,
                'progressTokenPosition' => count($player->getProgressTokenIds()),
                'payment' => $payment,
                'source' => $source,
            ]
        );

        foreach ($delayedNotifications as $delayedNotification) {
            SevenWondersDuel::get()->notifyAllPlayers(
                $delayedNotification->type,
                $delayedNotification->log,
                $delayedNotification->args,
            );
        }

        return $payment;
    }

    protected function getScoreCategory() {
        return SevenWondersDuel::SCORE_PROGRESSTOKENS;
    }

}