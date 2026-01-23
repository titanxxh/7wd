<?php

namespace SWD;

class DelayedNotification
{
    public function __construct(public string $type = 'message', public string $log = '', public array $args = []) {
    }
}